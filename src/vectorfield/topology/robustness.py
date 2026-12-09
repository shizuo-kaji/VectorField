"""A finite-graph reference oracle for one stable connectivity feature.

For fixed, distinct vertices ``a``, ``b``, and ``r``, let A contain scalar
fields h for which a and b are connected in the induced subgraph on
``{v: h[v] <= h[r]}``.  The feature computed here is

    rho_A(h) = dist_infinity(h, A's complement).

It is zero when the predicate is false.  This is NOT the two-sided distance
to a change of truth, a complete COT invariant, or a COT extraction algorithm.
The graph and the three distinguished vertices stay fixed under perturbation.

Every distance-to-set function is 1-Lipschitz.  A is invariant under adding
a constant, so the stronger bound also holds with the quotient input metric
``inf_c ||h - g - c||_infinity``.  A finite collection of these features with
the infinity norm consequently defines a stable pseudometric, not necessarily
a metric separating different fields or COTs.

The fast algorithm assigns the reference vertex weight minus infinity and
computes the minimax path height

    B(h) = min_{paths P from a to b} max_{v in P, v != r} h[v].

Both anchors differ from r, so every path's maximum is over a nonempty set.
The predicate holds exactly when B(h) <= h[r].  The feature is therefore
``max(0, (h[r] - B(h)) / 2)``, or zero when the graph has no a-to-b path.
To prove this, B changes by at most delta under a delta perturbation of the
nonreference values.  A perturbation smaller than (h[r] - B(h))/2 thus cannot
destroy connectivity.  Raising all nonreference values by delta and lowering
h[r] by delta destroys connectivity for every larger delta.  Equality may
retain connectivity under the closed convention, which does not alter the
infimum.  Minimax Dijkstra computes B in O((V + E) log V) time.

An independent reference oracle enumerates generic vertex-order chambers,
with an explicit eight-vertex limit.  If p is a permutation, the distance to the closed chamber
``g[p[0]] <= ... <= g[p[n-1]]`` is

    max(0, max_{i < j}(h[p[i]] - h[p[j]])) / 2.

Necessity follows from h[p[i]] - delta <= g[p[i]] <= g[p[j]]
<= h[p[j]] + delta.  For sufficiency, take
``g[p[j]] = max_{i <= j}(h[p[i]] - delta)``.  These values are nondecreasing
and lie in every corresponding interval [h[p[j]] - delta, h[p[j]] + delta].

Ties use the closed ``<=`` predicate, and are supported.  A is closed: it is
the finite union, over simple a-to-b paths, of the closed inequalities
``h[v] <= h[r]`` along each path.  Its complement is open, and its generic
points are dense.  The complement's distance therefore equals the minimum
distance to closures of the generic chambers where the predicate is false.
A chamber's closure may contain points where the predicate is true; the
reported witness order certifies an infimum, not necessarily an attained
opposite-truth perturbation.  Numerical values use ordinary floating-point
arithmetic; "exact" describes the exhaustive optimization, not exact arithmetic.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import permutations
from math import isfinite

MAX_ORACLE_VERTICES = 8


@dataclass(frozen=True)
class RobustnessResult:
    """Result of the finite exhaustive optimization.

    ``permutations_considered`` counts all inspected orders, including those
    where the predicate is true.  ``witness_order`` orders vertices from low
    to high in a false chamber whose closure attains the minimum distance.
    When the input predicate is false, the result is zero without enumeration
    and ``witness_order`` is None.
    """

    value: float
    permutations_considered: int
    witness_order: tuple[int, ...] | None
    holds: bool


def _finite_values(values: Sequence[float]) -> tuple[float, ...]:
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("values must be finite real numbers") from exc
    if not result or not all(isfinite(value) for value in result):
        raise ValueError("values must be a nonempty sequence of finite real numbers")
    return result


def _vertex(vertex: int, size: int) -> bool:
    return isinstance(vertex, int) and not isinstance(vertex, bool) and 0 <= vertex < size


def _prepare_graph(
    values: Sequence[float],
    edges: Iterable[tuple[int, int]],
    anchor_a: int,
    anchor_b: int,
    reference: int,
) -> tuple[tuple[float, ...], tuple[frozenset[int], ...]]:
    heights = _finite_values(values)
    size = len(heights)
    marked = (anchor_a, anchor_b, reference)
    if not all(_vertex(vertex, size) for vertex in marked) or len(set(marked)) != 3:
        raise ValueError("anchors and reference must be three distinct vertex indices")
    neighbors: list[set[int]] = [set() for _ in heights]
    for edge in edges:
        try:
            left, right = edge
        except (TypeError, ValueError) as exc:
            raise ValueError("each edge must contain two vertex indices") from exc
        if not _vertex(left, size) or not _vertex(right, size):
            raise ValueError("edge endpoints must be valid integer vertex indices")
        if left == right:
            raise ValueError("self-loops are not supported")
        neighbors[left].add(right)
        neighbors[right].add(left)
    return heights, tuple(frozenset(adjacent) for adjacent in neighbors)


def _connected(
    neighbors: tuple[frozenset[int], ...],
    allowed: set[int],
    anchor_a: int,
    anchor_b: int,
) -> bool:
    if anchor_a not in allowed or anchor_b not in allowed:
        return False
    seen = {anchor_a}
    pending = [anchor_a]
    while pending:
        current = pending.pop()
        for neighbor in neighbors[current]:
            if neighbor in allowed and neighbor not in seen:
                if neighbor == anchor_b:
                    return True
                seen.add(neighbor)
                pending.append(neighbor)
    return False


def anchored_sublevel_connected(
    values: Sequence[float],
    edges: Iterable[tuple[int, int]],
    anchor_a: int,
    anchor_b: int,
    reference: int,
) -> bool:
    """Test connectivity at the reference vertex's value, including all ties.

    Vertices are indexed 0 through len(values)-1.  Edges are undirected;
    duplicates are accepted, self-loops are rejected.  Both anchors must be
    included in the sublevel set.  This inexpensive predicate has no size cap.
    """
    heights, neighbors = _prepare_graph(values, edges, anchor_a, anchor_b, reference)
    allowed = {vertex for vertex, height in enumerate(heights) if height <= heights[reference]}
    return _connected(neighbors, allowed, anchor_a, anchor_b)


def _anchored_minimax_height(
    heights: tuple[float, ...],
    neighbors: tuple[frozenset[int], ...],
    anchor_a: int,
    anchor_b: int,
    reference: int,
) -> float:
    """Return the minimum path maximum, excluding the reference's own value.

    Replacing path addition by maximum in Dijkstra's algorithm works because
    extending a path cannot decrease its cost.  No path is represented by
    positive infinity; the reference vertex has weight negative infinity.
    """
    best = [float("inf")] * len(heights)
    best[anchor_a] = heights[anchor_a]
    pending = [(heights[anchor_a], anchor_a)]
    while pending:
        cost, vertex = heappop(pending)
        if cost != best[vertex]:
            continue
        if vertex == anchor_b:
            return cost
        for neighbor in neighbors[vertex]:
            weight = float("-inf") if neighbor == reference else heights[neighbor]
            candidate = max(cost, weight)
            if candidate < best[neighbor]:
                best[neighbor] = candidate
                heappush(pending, (candidate, neighbor))
    return float("inf")


def anchored_connectivity_radius(
    values: Sequence[float],
    edges: Iterable[tuple[int, int]],
    anchor_a: int,
    anchor_b: int,
    reference: int,
) -> float:
    """Compute the one-sided robustness radius by a minimax path algorithm.

    This has the same scalar result as ``anchored_connectivity_robustness``
    without enumeration or a vertex-count limit.  It returns zero for false
    predicates, disconnected graphs, and true predicates on the boundary.
    All vertex values, including the reference value, may be perturbed.

    Runtime is O((V + E) log V); memory is O(V + E) with a lazy heap.  The
    mathematical formula is exact, while its evaluation uses floating point.
    This fixed-graph anchored feature is not a complete COT representation.
    """
    heights, neighbors = _prepare_graph(values, edges, anchor_a, anchor_b, reference)
    barrier = _anchored_minimax_height(heights, neighbors, anchor_a, anchor_b, reference)
    if barrier >= heights[reference]:
        return 0.0
    difference = heights[reference] - barrier
    return difference / 2 if isfinite(difference) else heights[reference] / 2 - barrier / 2


def _chamber_distance(heights: tuple[float, ...], order: tuple[int, ...]) -> float:
    highest = heights[order[0]]
    distance = 0.0
    for vertex in order[1:]:
        height = heights[vertex]
        if highest > height:
            difference = highest - height
            # Avoid overflow when the input values have opposite large signs.
            half_gap = difference / 2 if isfinite(difference) else highest / 2 - height / 2
            distance = max(distance, half_gap)
        highest = max(highest, height)
    return distance


def order_chamber_distance(values: Sequence[float], order: Sequence[int]) -> float:
    """Return the L-infinity distance to one weakly ordered chamber.

    ``order`` must be a permutation of all vertex indices, from low to high.
    This formula has no factorial computation and therefore no size cap.
    See the module documentation for its necessity and sufficiency proof.
    """
    heights = _finite_values(values)
    ordered = tuple(order)
    if (
        len(ordered) != len(heights)
        or not all(_vertex(vertex, len(heights)) for vertex in ordered)
        or len(set(ordered)) != len(heights)
    ):
        raise ValueError("order must be a permutation of all vertex indices")
    return _chamber_distance(heights, ordered)


def anchored_connectivity_robustness(
    values: Sequence[float],
    edges: Iterable[tuple[int, int]],
    anchor_a: int,
    anchor_b: int,
    reference: int,
) -> RobustnessResult:
    """Exhaustively compute dist(h, complement of anchored connectivity).

    At most eight vertices are accepted, including for false inputs.  For a
    true input all n! orders are inspected; time is O(n! * (n + |edges|)) and
    auxiliary storage is O(n + |edges|).  The reference level is perturbed
    along with all other vertex values, rather than held fixed numerically.
    """
    heights, neighbors = _prepare_graph(values, edges, anchor_a, anchor_b, reference)
    size = len(heights)
    if size > MAX_ORACLE_VERTICES:
        raise ValueError(f"exhaustive oracle supports at most {MAX_ORACLE_VERTICES} vertices")
    allowed = {vertex for vertex, height in enumerate(heights) if height <= heights[reference]}
    holds = _connected(neighbors, allowed, anchor_a, anchor_b)
    if not holds:
        return RobustnessResult(0.0, 0, None, False)

    best = float("inf")
    witness: tuple[int, ...] | None = None
    considered = 0
    for order in permutations(range(size)):
        considered += 1
        allowed = set(order[: order.index(reference) + 1])
        if not _connected(neighbors, allowed, anchor_a, anchor_b):
            distance = _chamber_distance(heights, order)
            if distance < best:
                best = distance
                witness = order
    # A false chamber always exists: put either distinct anchor above reference.
    assert witness is not None
    return RobustnessResult(best, considered, witness, True)
