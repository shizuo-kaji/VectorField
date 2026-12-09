"""Distances for input arrays and the H0 baseline; not a COT distance."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class GaugeDistance:
    value: float
    shift: float


def scalar_distance_mod_constant(h: Sequence[float], g: Sequence[float]) -> GaugeDistance:
    """Return inf_c max_i |h_i-g_i-c| and its minimizing shift c.

    For fields linear on the SAME simplicial complex this is also the exact
    continuous sup distance modulo constants. Vertex correspondence is required.
    """
    if not h or len(h) != len(g):
        raise ValueError("nonempty arrays with identical vertex correspondence required")
    differences = [float(a) - float(b) for a, b in zip(h, g)]
    if not all(isfinite(v) for v in differences):
        raise ValueError("finite values and representable differences required")
    lo, hi = min(differences), max(differences)
    return GaugeDistance(hi / 2 - lo / 2, hi / 2 + lo / 2)


def bottleneck_distance(diagram_a: Iterable[tuple[float, float]],
                        diagram_b: Iterable[tuple[float, float]]) -> float:
    """Exact matching algorithm for finite ordinary persistence diagrams.

    Essential classes are deliberately excluded. The result is a pseudometric
    on fields and does not compare COT structure. Complexity is intended for
    small baseline diagrams, not large general-purpose persistence workloads.
    """
    def validate(diagram):
        result = tuple((float(b), float(d)) for b, d in diagram)
        if any(not isfinite(b) or not isfinite(d) or b > d for b, d in result):
            raise ValueError("finite birth <= death pairs required")
        return result

    a, b = validate(diagram_a), validate(diagram_b)
    n, m = len(a), len(b)
    size = n + m
    if not size:
        return 0.0
    diagonal_a = [(d / 2 - birth / 2) for birth, d in a]
    diagonal_b = [(d / 2 - birth / 2) for birth, d in b]
    if not n:
        return max(diagonal_b)
    if not m:
        return max(diagonal_a)
    costs = [[0.0] * size for _ in range(size)]
    for i in range(n):
        for j in range(m):
            costs[i][j] = max(abs(a[i][0] - b[j][0]), abs(a[i][1] - b[j][1]))
        for j in range(m, size):
            costs[i][j] = diagonal_a[i]
    for i in range(n, size):
        for j in range(m):
            costs[i][j] = diagonal_b[j]
    candidates = sorted({v for row in costs for v in row})
    if not all(isfinite(v) for v in candidates):
        raise ValueError("diagram differences exceed floating-point range")

    def feasible(threshold: float) -> bool:
        matching = [-1] * size

        def augment(left: int, seen: set[int]) -> bool:
            for right, cost in enumerate(costs[left]):
                if cost <= threshold and right not in seen:
                    seen.add(right)
                    if matching[right] == -1 or augment(matching[right], seen):
                        matching[right] = left
                        return True
            return False

        return all(augment(left, set()) for left in range(size))

    lo, hi = 0, len(candidates) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(candidates[mid]):
            hi = mid
        else:
            lo = mid + 1
    return candidates[lo]
