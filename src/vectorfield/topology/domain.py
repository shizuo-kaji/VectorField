"""Rectilinear samples with explicit adjacency and PL interpolation choices.

``axial_edges`` and ``eight_neighbor_edges`` are distinct discrete graph models
for raw samples. Neither recovers a continuous field's topology without further
assumptions; graph cycles must not be interpreted as the homology of a filled
surface. ``pl_edges(diagonal)`` and ``pl_triangles(diagonal)`` instead describe
a chosen triangulated PL model. Legacy ``edges`` and ``triangles`` retain the
main-diagonal PL baseline; they are not raw grid adjacency.

Triangles crossing a periodic seam live in local charts of the quotient domain;
their stored vertex coordinates must not be used as one planar triangle there.
Only scalar PL topology is implemented here, not velocity reconstruction.
"""

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from math import isfinite


@dataclass(frozen=True)
class RectilinearMesh:
    """A rectangular grid, optionally periodic in either coordinate.

    Cells use cyclic corners (a,b,c,d): lower left, lower right, upper right,
    upper left in a local chart. ``main`` chooses a-c, ``anti`` chooses b-d.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]
    periodic: tuple[bool, bool] = (False, False)
    periods: tuple[float | None, float | None] = (None, None)
    boundary_semantics: str = "cropped"

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", tuple(float(v) for v in self.x))
        object.__setattr__(self, "y", tuple(float(v) for v in self.y))
        object.__setattr__(self, "periodic", tuple(self.periodic))
        object.__setattr__(self, "periods", tuple(self.periods))
        if len(self.periodic) != 2 or len(self.periods) != 2:
            raise ValueError("periodic and periods must have two entries")
        if any(type(p) is not bool for p in self.periodic):
            raise ValueError("periodic entries must be bool")
        for axis, periodic, period in zip((self.x, self.y), self.periodic, self.periods):
            if len(axis) < (3 if periodic else 2):
                raise ValueError("need at least 3 samples on a periodic axis, otherwise 2")
            if not all(isfinite(v) for v in axis):
                raise ValueError("coordinates must be finite")
            if any(a >= b for a, b in itertools.pairwise(axis)):
                raise ValueError("coordinates must be strictly increasing")
            if periodic:
                if period is None or not isfinite(period) or period <= axis[-1] - axis[0]:
                    raise ValueError("period must exceed coordinate span; omit repeated endpoint")
            elif period is not None:
                raise ValueError("a nonperiodic axis cannot have a period")
        if self.boundary_semantics not in {"cropped", "no_flux", "none"}:
            raise ValueError("boundary_semantics must be cropped, no_flux, or none")
        if all(self.periodic) != (self.boundary_semantics == "none"):
            raise ValueError("use boundary_semantics='none' exactly for a doubly periodic domain")

    @property
    def shape(self) -> tuple[int, int]:
        """Array shape in (ny, nx) order; vertices are indexed j * nx + i."""
        return len(self.y), len(self.x)

    @cached_property
    def vertices(self) -> tuple[tuple[float, float], ...]:
        return tuple((x, y) for y in self.y for x in self.x)

    @cached_property
    def cells(self) -> tuple[tuple[int, int, int, int], ...]:
        """Grid cells with counterclockwise corners, including periodic seams."""
        nx, ny = len(self.x), len(self.y)
        cells = []
        for j in range(ny if self.periodic[1] else ny - 1):
            for i in range(nx if self.periodic[0] else nx - 1):
                a = j * nx + i
                b = j * nx + (i + 1) % nx
                c = ((j + 1) % ny) * nx + (i + 1) % nx
                d = ((j + 1) % ny) * nx + i
                cells.append((a, b, c, d))
        return tuple(cells)

    @cached_property
    def axial_edges(self) -> tuple[tuple[int, int], ...]:
        """Four-neighbor sample graph, with no interpolating diagonals."""
        return tuple(self.iter_edges("axial"))

    def iter_edges(self, adjacency: str):
        """Emit each undirected edge once, in vertex order, without storing an edge list."""
        offsets = {"axial": (), "eight": (-1, 1), "pl-main": (1,), "pl-anti": (-1,)}
        if adjacency not in offsets:
            raise ValueError("choose adjacency from axial, eight, pl-main or pl-anti")
        diagonal_offsets = offsets[adjacency]
        ny, nx = self.shape
        wrap_x, wrap_y = self.periodic
        for j in range(ny):
            # The seam from the last row is traversed in reverse at row zero.
            rows_above = []
            if j + 1 < ny:
                rows_above.append(((j + 1) * nx, 1))
            if j == 0 and wrap_y:
                rows_above.append(((ny - 1) * nx, -1))
            for i in range(nx):
                vertex = j * nx + i
                if i + 1 < nx:
                    yield vertex, vertex + 1
                if i == 0 and wrap_x:
                    yield vertex, vertex + nx - 1
                for row, direction in rows_above:
                    if not diagonal_offsets:
                        yield vertex, row + i
                        continue
                    columns = [i]
                    for offset in diagonal_offsets:
                        column = i + direction * offset
                        if wrap_x:
                            column %= nx
                        if 0 <= column < nx:
                            columns.append(column)
                    for column in sorted(columns):
                        yield vertex, row + column

    @cached_property
    def eight_neighbor_edges(self) -> tuple[tuple[int, int], ...]:
        """Eight-neighbor sample graph, adding both diagonals to each cell.

        This is a graph-model choice, not interpolation-independent recovery
        and not a triangulation: crossing diagonals do not create a vertex.
        """
        return tuple(self.iter_edges("eight"))

    def pl_triangles(self, diagonal: str) -> tuple[tuple[int, int, int], ...]:
        """Oriented triangles for the explicitly selected ``main`` or ``anti`` PL model."""
        if diagonal not in ("main", "anti"):
            raise ValueError("diagonal must be 'main' or 'anti'")
        if diagonal == "main":
            return tuple(face for a, b, c, d in self.cells
                         for face in ((a, b, c), (a, c, d)))
        return tuple(face for a, b, c, d in self.cells
                     for face in ((a, b, d), (b, c, d)))

    def pl_edges(self, diagonal: str) -> tuple[tuple[int, int], ...]:
        """The 1-skeleton of the selected PL triangulation, including its diagonals."""
        if diagonal not in ("main", "anti"):
            raise ValueError("diagonal must be 'main' or 'anti'")
        return tuple(self.iter_edges(f"pl-{diagonal}"))

    @cached_property
    def triangles(self) -> tuple[tuple[int, int, int], ...]:
        """Legacy main-diagonal PL triangles; use ``pl_triangles`` to choose explicitly."""
        return self.pl_triangles("main")

    @cached_property
    def edges(self) -> tuple[tuple[int, int], ...]:
        """Legacy main-diagonal PL edges, not raw axial or eight-neighbor adjacency."""
        return self.pl_edges("main")

    @cached_property
    def boundary_components(self) -> tuple[tuple[int, ...], ...]:
        counts: dict[tuple[int, int], int] = {}
        for a, b, c in self.triangles:
            for edge in ((a, b), (b, c), (c, a)):
                key = tuple(sorted(edge))
                counts[key] = counts.get(key, 0) + 1
        neighbors: dict[int, set[int]] = {}
        for (a, b), count in counts.items():
            if count == 1:
                neighbors.setdefault(a, set()).add(b)
                neighbors.setdefault(b, set()).add(a)
        remaining = set(neighbors)
        components = []
        while remaining:
            stack = [min(remaining)]
            component = set()
            while stack:
                v = stack.pop()
                if v in component:
                    continue
                component.add(v)
                stack.extend(neighbors[v] - component)
            remaining.difference_update(component)
            components.append(tuple(sorted(component)))
        return tuple(components)


@dataclass(frozen=True)
class ScalarField:
    mesh: RectilinearMesh
    values: tuple[float, ...]
    name: str = "unnamed"

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", tuple(float(v) for v in self.values))
        if len(self.values) != len(self.mesh.vertices):
            raise ValueError("one scalar value is required per vertex")
        if not all(isfinite(v) for v in self.values):
            raise ValueError("field values must be finite")
        if self.mesh.boundary_semantics == "no_flux":
            for component in self.mesh.boundary_components:
                if len({self.values[v] for v in component}) != 1:
                    raise ValueError("no_flux requires constant H on each boundary component")

    @classmethod
    def sample(cls, mesh: RectilinearMesh, function: Callable[[float, float], float],
               name: str = "unnamed") -> "ScalarField":
        return cls(mesh, tuple(function(x, y) for x, y in mesh.vertices), name)


def linspace(start: float, stop: float, count: int, *, endpoint: bool = True) -> tuple[float, ...]:
    if type(count) is not int or count < 2:
        raise ValueError("count must be an integer >= 2")
    if not isfinite(start) or not isfinite(stop) or start >= stop:
        raise ValueError("finite start < stop required")
    denominator = count - 1 if endpoint else count
    return tuple(start + (stop - start) * i / denominator for i in range(count))
