"""Exact interleavings of open-interval component functors with a marked boundary.

Two natural component maps must preserve the boundary and compose to both
double-thickening inclusions. Endpoint strata make these conditions finite.
This reference solver is intended for small trees; the assignment search is
exhaustive and uses breakpoints induced by the input vertex heights.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from ._disk_constraints import solve_implications
from .band_connectivity import OpenInterval
from .disk_pcot import DiskPCOT
from .disk_sections import disk_section
from .orbit_tree import Scalar, exact_height

Cell = tuple[int, int]
ImageTable = tuple[tuple[int, ...], tuple[int, ...]]


class _Grid:
    """Rank 2i+1 is a singleton, rank 2i is the gap just below it."""

    def __init__(self, heights, epsilon, depth):
        self.levels = sorted({h + k * epsilon for h in heights for k in range(-depth, depth + 1)})
        self.lower = [self.levels[0] - 2]
        self.upper = [self.levels[0] - 1]
        for i, h in enumerate(self.levels):
            self.lower.append(h)
            self.upper.append(h)
            if i + 1 < len(self.levels):
                width = (self.levels[i + 1] - h) / 3
                self.lower.append(h + width)
                self.upper.append(h + 2 * width)
        self.lower.append(self.levels[-1] + 1)
        self.upper.append(self.levels[-1] + 2)

    def rank(self, value):
        i = bisect_left(self.levels, value)
        return 2 * i + int(i < len(self.levels) and self.levels[i] == value)

    def cells(self):
        for i in range(len(self.lower)):
            # Inside one open gap there are nonempty intervals. A singleton
            # paired with itself would instead give an empty open interval.
            for j in range(i + i % 2, len(self.upper)):
                yield i, j


class _Inventory:
    def __init__(self, section):
        self.groups = section.components
        self.mark = section.boundary_component
        self.group_of = {edge: i for i, group in enumerate(self.groups) for edge in group}

    def inclusion(self, target):
        return tuple(target.group_of[group[0]] for group in self.groups)


class _Sections:
    def __init__(self, tree):
        self.tree = tree
        self.heights = sorted(set(tree.heights))
        self.cache = {}

    def at(self, interval):
        # These two comparisons determine all active edge segments, joins
        # at interior vertices, and the physical boundary mark.
        key = (bisect_right(self.heights, interval.lower), bisect_left(self.heights, interval.upper))
        if key not in self.cache:
            self.cache[key] = _Inventory(disk_section(self.tree, interval))
        return self.cache[key]


@dataclass(frozen=True)
class _MapAtCell:
    source: _Inventory
    target: _Inventory
    variables: range


class _Problem:
    def __init__(self, left, right, epsilon):
        self.epsilon = epsilon
        self.heights = set(left.heights) | set(right.heights)
        self.grid = _Grid(self.heights, epsilon, 1)
        self.domains = []
        self.maps = {}
        sources = (_Sections(left), _Sections(right))
        for i, j in self.grid.cells():
            interval = OpenInterval(self.grid.lower[i], self.grid.upper[j])
            expanded = interval.expanded(epsilon)
            maps = []
            for source, target in (sources, sources[::-1]):
                a, b = source.at(interval), target.at(expanded)
                start = len(self.domains)
                self.domains.extend([(1 << len(b.groups)) - 1] * len(a.groups))
                if a.mark is not None:
                    self.domains[start + a.mark] = 0 if b.mark is None else 1 << b.mark
                maps.append(_MapAtCell(a, b, range(start, len(self.domains))))
            self.maps[i, j] = tuple(maps)

    def _naturality(self):
        # Covers generate every interval inclusion in the finite cell poset.
        for (i, j), small in self.maps.items():
            for next_cell in ((i - 1, j), (i, j + 1)):
                if next_cell not in self.maps:
                    continue
                for a, b in zip(small, self.maps[next_cell]):
                    src = a.source.inclusion(b.source)
                    dst = a.target.inclusion(b.target)
                    for x, variable in enumerate(a.variables):
                        for y, image in enumerate(dst):
                            yield variable, y, b.variables[src[x]], image

    def _round_trips(self):
        # Along a refined cell, the coarse cells of I and I^epsilon stay fixed.
        grid = _Grid(self.heights, self.epsilon, 2)
        base = [self.grid.rank(x) for x in grid.lower]
        low = [self.grid.rank(x - self.epsilon) for x in grid.lower]
        high = [self.grid.rank(x + self.epsilon) for x in grid.upper]
        visited = set()
        for i, j in grid.cells():
            pair = ((base[i], base[j]), (low[i], high[j]))
            if pair in visited:
                continue
            visited.add(pair)
            first, second = self.maps[pair[0]], self.maps[pair[1]]
            for a, b in zip(first, reversed(second)):
                inclusion = a.source.inclusion(b.target)
                for x, variable in enumerate(a.variables):
                    for y, return_variable in enumerate(b.variables):
                        yield variable, y, return_variable, inclusion[x]

    def rules(self):
        yield from self._naturality()
        yield from self._round_trips()

    def solve(self):
        domains = self.domains.copy()
        if 0 in domains:
            return None
        rules = set()
        for x, a, y, b in self.rules():
            va, vb = 1 << a, 1 << b
            if not domains[x] & va or domains[y] == vb:
                continue
            if not domains[y] & vb:
                domains[x] &= ~va
            elif domains[x] == va:
                domains[y] = vb
            else:
                rules.add((x, a, y, b))
            if not domains[x] or not domains[y]:
                return None
        return solve_implications(domains, rules)


@dataclass(frozen=True)
class InterleavingWitness:
    """Component indices follow disk_section() on I and on the shifted target."""

    left: DiskPCOT
    right: DiskPCOT
    epsilon: Fraction
    _grid: _Grid
    _tables: Mapping[Cell, ImageTable]

    def images(self, direction: str, interval: OpenInterval) -> tuple[int, ...]:
        """Read a certificate map at any finite nonempty real open interval."""
        if direction not in ("forward", "backward"):
            raise ValueError("direction must be forward or backward")
        if not isinstance(interval, OpenInterval):
            raise TypeError("interval must be an OpenInterval")
        key = (self._grid.rank(interval.lower), self._grid.rank(interval.upper))
        return self._tables[key][int(direction == "backward")]

    def verify(self) -> bool:
        """Recheck marks, every generating inclusion and both round trips."""
        if (not isinstance(self.left, DiskPCOT) or not isinstance(self.right, DiskPCOT)
                or self.left.orientation != self.right.orientation
                or type(self.epsilon) not in (int, Fraction) or self.epsilon < 0):
            return False
        problem = _Problem(self.left, self.right, self.epsilon)
        if self._grid.levels != problem.grid.levels or self._tables.keys() != problem.maps.keys():
            return False
        values = []
        for cell, maps in problem.maps.items():
            tables = self._tables[cell]
            if len(tables) != 2:
                return False
            for table, m in zip(tables, maps):
                if len(table) != len(m.variables):
                    return False
                for choice, variable in zip(table, m.variables):
                    if (type(choice) is not int or not 0 <= choice < len(m.target.groups)
                            or not (problem.domains[variable] & (1 << choice))):
                        return False
                    values.append(choice)
        return all(values[x] != a or values[y] == b for x, a, y, b in problem.rules())


def _check_pair(left, right):
    if not isinstance(left, DiskPCOT) or not isinstance(right, DiskPCOT):
        raise TypeError("expected two DiskPCOT trees")
    if left.orientation != right.orientation:
        raise ValueError("interleavings compare disks with the same orientation convention")


def _lower_bound(left, right):
    return max(abs(min(left.heights) - min(right.heights)),
               abs(max(left.heights) - max(right.heights)),
               abs(left.heights[left.boundary] - right.heights[right.boundary]))


def decide_interleaving(left: DiskPCOT, right: DiskPCOT, epsilon: Scalar) -> InterleavingWitness | None:
    """Exact marked feasibility, including at epsilon itself."""
    _check_pair(left, right)
    radius = exact_height(epsilon)
    if radius < 0:
        raise ValueError("epsilon must be nonnegative")
    if radius < _lower_bound(left, right):
        return None
    problem = _Problem(left, right, radius)
    solution = problem.solve()
    if solution is None:
        return None
    tables = {cell: tuple(tuple(solution[v] for v in m.variables) for m in maps)
              for cell, maps in problem.maps.items()}
    return InterleavingWitness(left, right, radius, problem.grid, MappingProxyType(tables))


def _root_type(tree, types):
    """Intern unordered subtrees after suppressing monotone degree-two vertices."""
    boundary = tree.boundary
    order = [(boundary, -1)]
    for v, parent in order:
        order.extend((other, v) for other, _ in tree.neighbors[v] if other != parent)
    labels = {}
    for v, parent in reversed(order):
        kids = [labels.pop(other) for other, _ in tree.neighbors[v] if other != parent]
        if v != boundary and len(kids) == 1:
            labels[v] = kids[0]
        else:
            key = (tree.heights[v] - tree.heights[boundary], tuple(sorted(kids)))
            labels[v] = types.setdefault(key, len(types))
    return labels[boundary]


def marked_distance(left: DiskPCOT, right: DiskPCOT) -> Fraction:
    """Return the infimum of feasible radii in the same physical energy units."""
    _check_pair(left, right)
    lower = _lower_bound(left, right)
    types = {}
    if _root_type(left, types) == _root_type(right, types):
        # Height-preserving up to a translation and regular subdivision.
        # A matched-band homeomorphism gives the boundary-height lower bound.
        return lower
    heights = sorted(set(left.heights) | set(right.heights))
    upper = heights[-1] - heights[0]
    if (len(left.heights) == len(right.heights) and left.boundary == right.boundary
            and {frozenset(e) for e in left.edges} == {frozenset(e) for e in right.edges}):
        # On matched vertices, extend the identity along each band using a
        # linear energy coordinate. The height error is maximal at an endpoint.
        upper = max(abs(a - b) for a, b in zip(left.heights, right.heights))
    if lower == upper or decide_interleaving(left, right, lower) is not None:
        return lower
    candidates = {lower, upper}
    for i, h in enumerate(heights):
        for g in heights[i + 1:]:
            for k in range(1, 5):
                event = (g - h) / k
                if lower < event < upper:
                    candidates.add(event)
    events = sorted(candidates)
    lo, hi = 0, len(events) - 1  # lower is infeasible, upper is certified feasible.
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if decide_interleaving(left, right, events[mid]) is None:
            lo = mid
        else:
            hi = mid
    # The cell problem is constant between consecutive events. Check this
    # open chamber separately; no endpoint-attainment assumption is needed.
    midpoint = (events[lo] + events[hi]) / 2
    return events[hi] if decide_interleaving(left, right, midpoint) is None else events[lo]


def reference_distances(tree: DiskPCOT, references: Iterable[DiskPCOT]) -> tuple[Fraction, ...]:
    """Fixed-length feature in anchor order; its infinity norm is 1-Lipschitz."""
    return tuple(marked_distance(tree, reference) for reference in references)
