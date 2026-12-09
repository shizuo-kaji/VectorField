"""Necessary height checks for proposed event blocks, never a simplifier.

No class is deleted, no new saddle height is chosen, and no PCOT metric or
stability theorem is asserted. These audits expose the failure of collapsing
chains of individually short edges at a fixed perturbation tolerance.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from .reeb_order import FiniteReebPoset


def _exact(value: float | Fraction) -> Fraction:
    if type(value) not in (int, float, Fraction):
        raise TypeError("int, finite float, or Fraction required")
    if type(value) is float and not isfinite(value):
        raise ValueError("finite value required")
    # Fraction(float) records the supplied binary value exactly, without rounding.
    return Fraction(value)


@dataclass(frozen=True)
class EventBlockAudit:
    class_ids: tuple[int, ...]
    epsilon: Fraction
    observed_min: Fraction
    observed_max: Fraction
    minimum_flattening_radius: Fraction
    feasible_height_window: tuple[Fraction, Fraction] | None
    connected: bool
    order_convex: bool
    missing_order_intermediates: tuple[int, ...]
    internal_cycle_rank: int
    external_ports: tuple[tuple[int, int], ...]

    @property
    def height_compatible(self) -> bool:
        """Only common-height feasibility, not admissibility of a PCOT quotient."""
        return self.feasible_height_window is not None


def audit_event_block(poset: FiniteReebPoset, class_ids: Iterable[int],
                      epsilon: float | Fraction) -> EventBlockAudit:
    """Check a proposed block without mutating the poset or selecting a height.

    For observed heights h_i and budget epsilon, a common height is possible
    iff intersection_i [h_i-epsilon,h_i+epsilon] is nonempty. Its minimum
    required budget is (max h_i-min h_i)/2. Graph connectedness, internal cycles,
    and exterior attachment ports are recorded separately, not erased.
    """
    ids = tuple(class_ids)
    if not ids or any(type(v) is not int for v in ids):
        raise ValueError("a nonempty collection of integer class IDs is required")
    if len(set(ids)) != len(ids) or any(v < 0 or v >= len(poset.classes) for v in ids):
        raise ValueError("class IDs must be distinct and in range")
    ids = tuple(sorted(ids))
    budget = _exact(epsilon)
    if budget < 0:
        raise ValueError("epsilon must be nonnegative")
    heights = tuple(_exact(poset.heights[v]) for v in ids)
    low, high = min(heights), max(heights)
    lo, hi = high-budget, low+budget
    window = (lo, hi) if lo <= hi else None
    chosen = set(ids)
    order = set(poset.order_pairs)
    missing = tuple(y for y in range(len(poset.classes)) if y not in chosen
                    and any((a, y) in order for a in ids)
                    and any((y, b) in order for b in ids))
    neighbors = {v: set() for v in ids}
    internal_edges = 0
    ports = []
    for a, b in poset.cover_relations:
        if a in chosen and b in chosen:
            neighbors[a].add(b)
            neighbors[b].add(a)
            internal_edges += 1
        elif (a in chosen) != (b in chosen):
            ports.append((a, b))
    unseen = set(ids)
    components = 0
    while unseen:
        components += 1
        pending = [min(unseen)]
        while pending:
            vertex = pending.pop()
            if vertex not in unseen:
                continue
            unseen.remove(vertex)
            pending.extend(neighbors[vertex] & unseen)
    return EventBlockAudit(
        ids, budget, low, high, (high-low)/2, window,
        components == 1, not missing, missing,
        internal_edges-len(ids)+components, tuple(ports),
    )
