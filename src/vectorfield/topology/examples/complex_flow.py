"""An explicitly defined many-well Hamiltonian with an exact orbit tree.

H(q,p)=V(q)+p**2 is C2, with C1 Hamiltonian vector field (2p,-V'(q)).
The polynomial pieces DEFINE V; they do not interpolate sampled measurements.
Critical positions, values, curvatures, and the merge tree follow from this
definition. Floating point is used only when evaluating display coordinates.

This family exercises many vortices and many attachment scales. It is still
a disk multiwell merge-tree family, not a model of all finite-type flows.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from math import floor, isfinite, sqrt
from random import Random

from ..orbit_tree import OrbitTree

Number = int | Fraction | float


def _coordinate(q: Number) -> Fraction | float:
    if type(q) in (int, Fraction):
        return Fraction(q)
    if type(q) is float and isfinite(q):
        return q
    raise ValueError("coordinate must be a finite int, Fraction, or float")


def _path_tree(values: tuple[Fraction, ...], cap: Fraction) -> OrbitTree:
    """Merge neighboring wells in exact saddle-height order.

    Since V is strictly monotone between its listed extrema, a sublevel
    component of V is an interval. Each odd vertex joins its two adjacent
    intervals; H=V+p² has the same sublevel connectivity. No sampled field
    or interpolation is used here.
    """
    n = (len(values) + 1) // 2
    parent = list(range(n))
    top = [2 * i for i in range(n)]
    edges: list[tuple[int, int]] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for saddle in sorted(range(1, len(values), 2), key=values.__getitem__):
        left, right = find(saddle // 2), find(saddle // 2 + 1)
        if left == right:
            raise ValueError("path saddle unexpectedly joins the same component")
        edges.extend(((top[left], saddle), (top[right], saddle)))
        parent[right] = left
        top[left] = saddle
    boundary = len(values)
    edges.append((top[find(0)], boundary))
    return OrbitTree(values + (cap,), tuple(edges), boundary)


@dataclass(frozen=True)
class ComplexFlow:
    """Explicit potential coefficients and its exact, letter-free orbit tree.

    Vertex q in tree is the critical point at (q,0). The final vertex is
    the regular physical boundary H=cap. All minima rotate clockwise under
    X_H=(H_p,-H_q) in the standard oriented (q,p) plane.
    """

    critical_heights: tuple[Fraction, ...]
    cap: Fraction
    kappa: Fraction
    tree: OrbitTree
    seed: int

    def __post_init__(self) -> None:
        values = self.critical_heights
        if not values or len(values) % 2 != 1:
            raise ValueError("an odd nonempty sequence of alternating extrema is required")
        if any(type(value) is not Fraction for value in (*values, self.cap, self.kappa)):
            raise ValueError("definition values must be exact Fractions")
        if self.kappa <= 0 or self.cap <= max(values):
            raise ValueError("positive curvature and cap above every critical value required")
        if len(set(values)) != len(values):
            raise ValueError("this fixture requires distinct critical values")
        for i, (a, b) in enumerate(itertools.pairwise(values)):
            delta = b - a if i % 2 == 0 else a - b
            if delta < self.kappa / 6:
                raise ValueError("alternating monotone pieces require gap >= kappa/6")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.tree != _path_tree(values, self.cap):
            raise ValueError("orbit tree does not match the explicitly defined potential")

    @property
    def n_wells(self) -> int:
        return (len(self.critical_heights) + 1) // 2

    def _piece(self, q: Number) -> tuple[Fraction | float, int, Fraction | float]:
        x = _coordinate(q)
        index = floor(x)
        return x, index, x - index

    def potential(self, q: Number) -> Fraction | float:
        x, i, t = self._piece(q)
        last = len(self.critical_heights) - 1
        floating = type(x) is float
        k = float(self.kappa) if floating else self.kappa
        if x <= 0:
            value = float(self.critical_heights[0]) if floating else self.critical_heights[0]
            return value + k * x * x / 2
        if x >= last:
            value = float(self.critical_heights[-1]) if floating else self.critical_heights[-1]
            return value + k * (x - last) ** 2 / 2
        a, b = self.critical_heights[i:i + 2]
        if floating:
            a, b = float(a), float(b)
        sign = 1 if i % 2 == 0 else -1
        amplitude = 30 * abs(b - a) - 5 * k
        return a + sign * (k * (t**2 / 2 - t**3 / 3)
                           + amplitude * (t**3 / 3 - t**4 / 2 + t**5 / 5))

    def derivative(self, q: Number) -> Fraction | float:
        x, i, t = self._piece(q)
        last = len(self.critical_heights) - 1
        k = float(self.kappa) if type(x) is float else self.kappa
        if x <= 0:
            return k * x
        if x >= last:
            return k * (x - last)
        delta = abs(self.critical_heights[i + 1] - self.critical_heights[i])
        if type(x) is float:
            delta = float(delta)
        sign = 1 if i % 2 == 0 else -1
        u = t * (1 - t)
        return sign * u * (k + (30 * delta - 5 * k) * u)

    def second_derivative(self, q: Number) -> Fraction | float:
        x, i, t = self._piece(q)
        last = len(self.critical_heights) - 1
        k = float(self.kappa) if type(x) is float else self.kappa
        if x <= 0 or x >= last:
            return k
        delta = abs(self.critical_heights[i + 1] - self.critical_heights[i])
        if type(x) is float:
            delta = float(delta)
        sign = 1 if i % 2 == 0 else -1
        return sign * (1 - 2 * t) * (k + 2 * (30 * delta - 5 * k) * t * (1 - t))

    def hamiltonian(self, q: Number, p: Number) -> Fraction | float:
        p = _coordinate(p)
        return self.potential(q) + p * p

    def vector_field(self, q: Number, p: Number) -> tuple[Fraction | float, Fraction | float]:
        return 2 * _coordinate(p), -self.derivative(q)

    def canonical_bounds(self) -> tuple[float, float]:
        """Floating display endpoints of the disk, where V(q)=cap and p=0."""
        return (-sqrt(float(2 * (self.cap - self.critical_heights[0]) / self.kappa)),
                len(self.critical_heights) - 1
                + sqrt(float(2 * (self.cap - self.critical_heights[-1]) / self.kappa)))

    def to_dict(self) -> dict:
        return {
            "schema": "explicit-manywell-flow-v1",
            "hamiltonian": "H(q,p)=V(q)+p^2",
            "regularity": "H is C2; X_H is C1; pieces define V, not sampled interpolation",
            "critical_positions": list(range(len(self.critical_heights))),
            "critical_heights": [str(value) for value in self.critical_heights],
            "kappa": str(self.kappa), "cap": str(self.cap), "seed": self.seed,
            "segment_derivative": "s*t*(1-t)*(kappa+(30*abs(v1-v0)-5*kappa)*t*(1-t))",
            "tails": "endpoint minimum + kappa * distance^2 / 2",
            "master_tree": self.tree.to_dict(),
        }


def make_complex_flow(n_wells: int = 128, seed: int = 20261203) -> ComplexFlow:
    """Create rational heights with nested barriers and short/long-lived wells.

    The 2-adic order of each separating barrier gives a multiscale hierarchy;
    seeded integer jitter and rational tags separate every critical value.
    No output randomness, observed samples, or hidden COT words define the tree.
    """
    if type(n_wells) is not int or n_wells < 1:
        raise ValueError("n_wells must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rng = Random(seed)
    kappa, cap = Fraction(1, 10), Fraction(6, 5)
    resolution = 1_000_000
    tag_base = 2 * n_wells + 1

    def tagged(base: int, critical_id: int) -> Fraction:
        return Fraction(base * tag_base + critical_id, resolution * tag_base)

    def two_order(value: int) -> int:
        return (value & -value).bit_length() - 1

    levels = [two_order(i + 1) for i in range(n_wells - 1)]
    max_level = max(levels, default=0)
    barriers = [tagged(250_000 + 650_000 * level // (max_level + 1)
                       + rng.randrange(10_000, 70_000), 2 * i + 1)
                for i, level in enumerate(levels)]
    minima = []
    for i in range(n_wells):
        if i == 0:
            minima.append(Fraction(0))
            continue
        neighbors = barriers[max(0, i - 1):min(i + 1, len(barriers))]
        ceiling = min(neighbors) if neighbors else Fraction(1, 4)
        ceiling_units = (ceiling.numerator * resolution) // ceiling.denominator
        if i % 7 == 0:
            units = ceiling_units - rng.randrange(25_000, 60_000)
        elif i % 5 == 0:
            units = rng.randrange(2_000, 55_000)
        else:
            units = rng.randrange(10_000, max(10_001, ceiling_units - 80_000))
        minima.append(tagged(units, 2 * i))
    values = tuple(value for i, minimum in enumerate(minima)
                   for value in ((minimum, barriers[i]) if i < len(barriers) else (minimum,)))
    return ComplexFlow(values, cap, kappa, _path_tree(values, cap), seed)
