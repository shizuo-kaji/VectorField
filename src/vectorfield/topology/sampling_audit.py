"""Detect local diagonal sensitivity using observed corner values only.

This audit introduces no interior samples or interpolation. Its statement is
about possible connectivity differences between the two PL diagonal choices,
not about reconstruction of an unknown continuous function from samples.
An empty report does not certify continuous topology or global correctness.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

Scalar = int | float | Fraction


@dataclass(frozen=True)
class DiagonalAmbiguity:
    cell_index: int
    vertices: tuple[int, int, int, int]
    low_vertices: tuple[int, int]
    threshold_start: Scalar
    threshold_stop: Scalar


def diagonal_ambiguities(values: Sequence[Scalar],
                         cells: Iterable[tuple[int, int, int, int]]) -> tuple[DiagonalAmbiguity, ...]:
    """Report alternating low/high corners over [start, stop) thresholds.

    Cells must list four distinct vertex indices in cyclic order. We retain
    native int/Fraction values, compare float samples as supplied, and never
    insert a jitter or use an epsilon to collapse close unequal observations.
    Outside-cell paths can remove any global connectivity difference.
    """
    heights = tuple(values)
    for value in heights:
        if type(value) not in (int, float, Fraction):
            raise TypeError("values must be int, finite float, or Fraction; bool is not accepted")
        if type(value) is float and not isfinite(value):
            raise ValueError("values must be finite")
    findings = []
    for index, cell in enumerate(cells):
        vertices = tuple(cell)
        if len(vertices) != 4 or any(type(v) is not int for v in vertices):
            raise ValueError("each cell must contain four integer vertex indices")
        if len(set(vertices)) != 4 or any(v < 0 or v >= len(heights) for v in vertices):
            raise ValueError("cell indices must be distinct and in range")
        a, b, c, d = vertices
        for low, high in (((a, c), (b, d)), ((b, d), (a, c))):
            start = max(heights[v] for v in low)
            stop = min(heights[v] for v in high)
            if start < stop:
                findings.append(DiagonalAmbiguity(index, vertices, low, start, stop))
    return tuple(findings)
