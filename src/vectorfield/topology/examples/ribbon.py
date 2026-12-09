"""Analytic critical-fiber fixtures for ribbon-enhanced orbit trees.

These examples are constructed from known polynomial Hamiltonians.  They do not
extract a topology from samples or interpolate an observed vector field.  The
sampled separatrices are drawing geometry only; the exact incidence and rational
critical heights are specified independently of the number of drawing points.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import cos, pi, sin, sqrt

from ..orbit_tree import OrbitTree
from ..ribbon_graph import RibbonGraph
from ..ribbon_orbit import BandAttachment, CriticalRibbonFiber, RibbonOrbitTree


def _count(n: int) -> None:
    if type(n) is not int or n < 3:
        raise ValueError("at least three drawing samples are required")


def _boundary(value: int | Fraction, saddle: Fraction) -> Fraction:
    if type(value) not in (int, Fraction):
        raise ValueError("boundary height must be an exact int or Fraction")
    value = Fraction(value)
    if value <= saddle:
        raise ValueError("boundary height must lie above every saddle")
    return value


@dataclass(frozen=True)
class DoubleWellRibbonExample:
    """Duffing doublewell on the disk H <= boundary_height.

    At the saddle (0, 0), the counterclockwise dart order is
    0=NW, 1=SW, 2=SE, 3=NE.  In orientation +1, darts 1 and 3
    point away from the saddle and darts 0 and 2 point towards it.
    Alpha pairs the left homoclinic loop (0,1) and right loop (2,3).
    """

    orbit: RibbonOrbitTree

    @property
    def tree(self) -> OrbitTree:
        return self.orbit.tree

    @property
    def ribbon(self) -> RibbonGraph:
        return self.orbit.fibers[0].ribbon

    @staticmethod
    def hamiltonian(x, y):
        return (x * x - 1) ** 2 / 4 + y * y / 2

    def vector_field(self, x, y):
        orientation = self.tree.orientation
        return orientation * y, -orientation * x * (x * x - 1)

    def separatrix(self, side: int, n: int = 401) -> tuple[tuple[float, float], ...]:
        """One closed homoclinic curve, sampled in the flow direction.

        theta is a geometric parameter, not physical time.  The endpoints
        represent asymptotic approach to the saddle as time tends to infinity.
        """
        _count(n)
        if type(side) is not int or side not in (-1, 1):
            raise ValueError("side must be -1 (left) or +1 (right)")
        points = []
        for i in range(n):
            theta = 2 * pi * i / (n - 1)
            points.append((side * sqrt(2) * sin(theta / 2),
                           side * sin(theta) / sqrt(2)))
        points[0] = points[-1] = (0.0, 0.0)
        if self.tree.orientation == -1:
            points.reverse()
        return tuple(points)

    def separatrices(self, n: int = 401) -> dict[str, tuple[tuple[float, float], ...]]:
        return {"left_loop": self.separatrix(-1, n),
                "right_loop": self.separatrix(1, n)}

    def to_dict(self) -> dict:
        return {
            "schema": "analytic-ribbon-example-v1",
            "id": "duffing_doublewell",
            "hamiltonian": "H(x,y)=(x^2-1)^2/4+y^2/2",
            "construction": "analytic critical-fiber fixture, not sampled extraction",
            "domain": "H <= the marked boundary height",
            "orbit": self.orbit.to_dict(),
            "critical_points": [
                {"xy": [-1, 0], "height": "0", "tree_vertex": 0},
                {"xy": [1, 0], "height": "0", "tree_vertex": 1},
                {"xy": [0, 0], "height": "1/4", "tree_vertex": 2},
            ],
            "dart_compass": ["NW", "SW", "SE", "NE"],
            "outgoing_darts": [1, 3] if self.tree.orientation == 1 else [0, 2],
            "boundary_attachment_meanings": {
                "1": "left lower band", "3": "right lower band", "0,2": "upper band",
            },
        }


def doublewell_example(
    boundary_height: int | Fraction = Fraction(1), *, orientation: int = 1,
) -> DoubleWellRibbonExample:
    """Return an exact-height two-center example and its separatrix ribbon."""
    boundary_height = _boundary(boundary_height, Fraction(1, 4))
    tree = OrbitTree((0, 0, Fraction(1, 4), boundary_height),
                     ((0, 2), (1, 2), (2, 3)), boundary=3, orientation=orientation)
    ribbon = RibbonGraph(alpha=(1, 0, 3, 2), sigma=(1, 2, 3, 0))
    fiber = CriticalRibbonFiber(
        vertex=2, ribbon=ribbon,
        attachments=(BandAttachment(0, 1), BandAttachment(1, 3), BandAttachment(2, 0)),
    )
    return DoubleWellRibbonExample(RibbonOrbitTree(tree, (fiber,)))


@dataclass(frozen=True)
class TripleWellRibbonExample:
    """Three centers and two equal-height saddles in one critical fiber.

    H=(x^3-3x)^2/8+y^2/2.  Each saddle's darts are NW, SW, SE, NE
    in counterclockwise order: 0..3 at x=-1 and 4..7 at x=+1.
    The two saddle points are joined by upper and lower heteroclinic edges.
    The critical fiber has four boundary components and genus zero.
    """

    orbit: RibbonOrbitTree

    @property
    def tree(self) -> OrbitTree:
        return self.orbit.tree

    @property
    def ribbon(self) -> RibbonGraph:
        return self.orbit.fibers[0].ribbon

    @staticmethod
    def hamiltonian(x, y):
        return (x ** 3 - 3 * x) ** 2 / 8 + y * y / 2

    def vector_field(self, x, y):
        orientation = self.tree.orientation
        derivative = (x ** 3 - 3 * x) * (3 * x * x - 3) / 4
        return orientation * y, -orientation * derivative

    def separatrices(self, n: int = 401) -> dict[str, tuple[tuple[float, float], ...]]:
        """Sample the four known edges in their flow direction; no topology fit."""
        _count(n)

        def altitude(x):
            return sqrt(max(0.0, 1 - (x ** 3 - 3 * x) ** 2 / 4))

        curves = {}
        for side, name in ((-1, "left_loop"), (1, "right_loop")):
            points = []
            for i in range(n):
                theta = 2 * pi * i / (n - 1)
                x = side * (1 + sin(theta / 2))
                sign = 1 if cos(theta / 2) >= 0 else -1
                points.append((x, side * sign * altitude(x)))
            points[0] = points[-1] = (float(side), 0.0)
            curves[name] = tuple(points)
        upper = tuple((-1 + 2 * i / (n - 1), altitude(-1 + 2 * i / (n - 1)))
                      for i in range(n))
        lower = tuple((x, -y) for x, y in reversed(upper))
        curves["upper_connection"] = upper
        curves["lower_connection"] = lower
        if self.tree.orientation == -1:
            curves = {name: tuple(reversed(points)) for name, points in curves.items()}
        return curves

    def to_dict(self) -> dict:
        return {
            "schema": "analytic-ribbon-example-v1",
            "id": "equal_saddle_triplewell",
            "hamiltonian": "H(x,y)=(x^3-3x)^2/8+y^2/2",
            "construction": "analytic critical-fiber fixture, not sampled extraction",
            "domain": "H <= the marked boundary height",
            "orbit": self.orbit.to_dict(),
            "centers_x": ["-sqrt(3)", "0", "sqrt(3)"],
            "saddles": [
                {"xy": [-1, 0], "height": "1/2", "tree_vertex": 3, "darts": [0, 1, 2, 3]},
                {"xy": [1, 0], "height": "1/2", "tree_vertex": 3, "darts": [4, 5, 6, 7]},
            ],
            "dart_compass": ["NW", "SW", "SE", "NE"] * 2,
            "outgoing_darts": [1, 3, 5, 7] if self.tree.orientation == 1 else [0, 2, 4, 6],
            "boundary_attachment_meanings": {
                "1": "left lower band", "3,5": "middle lower band",
                "7": "right lower band", "0,2,6,4": "upper band",
            },
            "stable_binary_COT_decode": "unsupported: two saddles joined by heteroclinic edges",
        }


def triplewell_example(
    boundary_height: int | Fraction = Fraction(1), *, orientation: int = 1,
) -> TripleWellRibbonExample:
    """Construct the simultaneous-saddle critical fiber without splitting its height."""
    boundary_height = _boundary(boundary_height, Fraction(1, 2))
    tree = OrbitTree((0, 0, 0, Fraction(1, 2), boundary_height),
                     ((0, 3), (1, 3), (2, 3), (3, 4)), boundary=4, orientation=orientation)
    ribbon = RibbonGraph(alpha=(1, 0, 5, 4, 3, 2, 7, 6), sigma=(1, 2, 3, 0, 5, 6, 7, 4))
    fiber = CriticalRibbonFiber(
        vertex=3, ribbon=ribbon,
        attachments=(BandAttachment(0, 1), BandAttachment(1, 3),
                     BandAttachment(2, 7), BandAttachment(3, 0)),
    )
    return TripleWellRibbonExample(RibbonOrbitTree(tree, (fiber,)))


def interleaved_bouquet() -> RibbonGraph:
    """A combinatorial contrast only: genus-one, one-boundary thickening.

    It shares the doublewell's abstract one-vertex/two-loop graph, but its
    rotation is 0,2,1,3.  It is NOT a realizable isolated Morse-saddle critical
    fiber of a real-valued Hamiltonian: its single boundary cannot be both
    the above- and below-critical sides.  Do not attach it to the doublewell.
    """
    return RibbonGraph(alpha=(1, 0, 3, 2), sigma=(2, 3, 1, 0))
