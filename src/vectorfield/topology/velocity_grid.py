"""Bilinear planar velocity samples, isolated equilibria and separatrix rays.

All cell tests use the supplied rectilinear coordinates, including the local
chart across a periodic seam. Equilibrium elimination uses exact rational
coefficients of the supplied floats. Irrational roots and launch directions
are evaluated numerically.
"""

from __future__ import annotations

import itertools
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cached_property
from math import atan2, copysign, hypot, inf, isfinite, isqrt, nextafter, sqrt
from sys import float_info

import numpy as np

from .domain import RectilinearMesh

Point = tuple[float, float]
_EPS = 256 * float_info.epsilon


@dataclass(frozen=True)
class Equilibrium:
    """A zero and the outward tangents of its stable and unstable branches.

    At no-flux walls a boundary saddle has only the rays in the domain.
    Cropped boundary zeros have kind 'boundary'. 'center' requires elliptic
    rotation with a consistent sign and solenoidal incident cells to
    roundoff. 'other' and 'degenerate' do not supply launch directions.
    """

    position: Point
    kind: str
    sign: str | None = None
    unstable: tuple[Point, ...] = ()
    stable: tuple[Point, ...] = ()


def _coefficients(corners):
    # Lower-left, lower-right, upper-right, upper-left; coordinates in [0,1]^2.
    a, b, c, d = corners
    return a, b - a, d - a, (c - d) - (b - a)


def _resultant(p, q):
    a, b, c, d = p
    e, f, g, h = q
    return a*g - c*e, a*h + b*g - c*f - d*e, b*h - d*f


def _real_roots(constant, linear, quadratic):
    if not quadratic:
        return (-constant / linear,) if linear else ()
    disc = linear*linear - 4*quadratic*constant
    if disc < 0:
        return ()
    if disc == 0:
        return (-linear / (2*quadratic),)
    top, bottom = isqrt(disc.numerator), isqrt(disc.denominator)
    if top*top == disc.numerator and bottom*bottom == disc.denominator:
        root = Fraction(top, bottom)
    else:
        with localcontext() as ctx:
            ctx.prec = 50
            root = Fraction((Decimal(disc.numerator) / Decimal(disc.denominator)).sqrt())
    # Use the product of roots for the smaller root to avoid cancellation.
    k = -(linear + (root if linear >= 0 else -root)) / 2
    return k / quadratic, constant / k


def _zeros(u, v):
    """Return isolated local coordinates, or reject a line/area of zeros."""
    p, q = _coefficients(u), _coefficients(v)
    polynomial = _resultant(p, q)
    transposed = not any(polynomial)
    if transposed:
        p = (p[0], p[2], p[1], p[3])
        q = (q[0], q[2], q[1], q[3])
        polynomial = _resultant(p, q)
    if not any(polynomial):
        # Both rank-one eliminations vanished. The two scalar bilinear
        # polynomials are proportional (including one identically zero).
        # A strict sign change gives a zero curve. A one-signed polynomial
        # can vanish only at corners or along an entire edge.
        values = u if any(u) else v
        if min(values) < 0 < max(values) or any(
                values[i] == values[(i+1) % 4] == 0 for i in range(4)):
            raise ValueError("nonisolated velocity zeros")
        corners = ((0, 0), (1, 0), (1, 1), (0, 1))
        return [point for i, point in enumerate(corners) if u[i] == v[i] == 0]

    roots = []
    for r in _real_roots(*polynomial):
        if not 0 <= r <= 1:
            continue
        first, second = p[0] + r*p[1], q[0] + r*q[1]
        dp, dq = p[2] + r*p[3], q[2] + r*q[3]
        if not (dp or dq):
            if first == second == 0:
                raise ValueError("nonisolated velocity zeros")
            continue
        s = -first / dp if abs(dp) >= abs(dq) else -second / dq
        if 0 <= s <= 1:
            roots.append((s, r) if transposed else (r, s))
    return roots


def _gradient(corners, r, s, dx, dy):
    a, b, c, d = corners
    return (((1-s)*(b-a) + s*(c-d)) / dx,
            ((1-r)*(d-a) + r*(c-b)) / dy)


def _divergence(u, v, dx, dy):
    """Extrema and arithmetic error scale of the cell's affine divergence."""
    ux = ((u[1]-u[0])/dx, (u[2]-u[3])/dx)
    vy = ((v[3]-v[0])/dy, (v[2]-v[1])/dy)
    scale = max(abs(value) for value in (*ux, *vy))
    return min(ux) + min(vy), max(ux) + max(vy), _EPS * scale


def _solenoidal(bounds):
    lower, upper, error = bounds
    return isfinite(error) and max(abs(lower), abs(upper)) <= error


def _sector(matrix, r, s, conservative):
    """Classify a one-sided linearization and retain its admissible rays."""
    scale = max(map(abs, matrix))
    if not scale or not isfinite(scale):
        return "degenerate", None, [], []
    a, b, c, d = (entry / scale for entry in matrix)
    det = a*d - b*c
    trace = a+d
    if abs(det) <= _EPS:
        return "degenerate", None, [], []
    if det > 0:
        if conservative and trace*trace < 4*det:
            return "center", "+" if c > b else "-", [], []
        return "other", None, [], []

    if b == 0 or c == 0:
        # Preserve exactly tangential eigenvectors at an invariant grid
        # line. A rounded eigenvalue could launch a wall ray outside.
        eigenvalues = a, d
    else:
        large = (trace + copysign(sqrt(trace*trace - 4*det), trace)) / 2
        eigenvalues = large, det / large
    stable, unstable = [], []
    for eigenvalue in eigenvalues:
        # Use the longer of two parallel columns of J - lambda_other I.
        first, second = (b, eigenvalue-a), (eigenvalue-d, c)
        x, y = max((first, second), key=lambda pair: hypot(*pair))
        length = hypot(x, y)
        for direction in (1, -1):
            vx, vy = direction*x/length, direction*y/length
            if ((r == 0 and vx < -_EPS) or (r == 1 and vx > _EPS)
                    or (s == 0 and vy < -_EPS) or (s == 1 and vy > _EPS)):
                continue
            (unstable if eigenvalue > 0 else stable).append((vx, vy))
    return "saddle", None, unstable, stable


def _rays(sectors, index):
    rays = []
    for sector in sectors:
        for x, y in sector[index]:
            if all(hypot(x-a, y-b) > 8*_EPS for a, b in rays):
                rays.append((x, y))
    return tuple(sorted(rays, key=lambda pair: atan2(pair[1], pair[0])))


def _classify(position, sectors, n_walls, no_flux):
    if n_walls and not no_flux:
        return Equilibrium(position, "boundary")
    kinds = {(sector[0], sector[1]) for sector in sectors}
    if len(kinds) != 1:
        return Equilibrium(position, "degenerate")
    (kind, sign), = kinds
    if kind != "saddle":
        return Equilibrium(position, kind if not n_walls else "boundary", sign)
    unstable, stable = _rays(sectors, 2), _rays(sectors, 3)
    if (len(unstable) + len(stable) != 4 - n_walls
            or not 1 <= len(unstable) <= 2 or not 1 <= len(stable) <= 2):
        return Equilibrium(position, "degenerate")
    return Equilibrium(position, "boundary_saddle" if n_walls else "saddle", None, unstable, stable)


@dataclass(frozen=True, eq=False)
class VelocityGrid:
    """Immutable float64 component buffers in mesh vertex order, j*nx+i."""

    mesh: RectilinearMesh
    u: np.ndarray
    v: np.ndarray

    def __post_init__(self):
        if not isinstance(self.mesh, RectilinearMesh):
            raise ValueError("expected a rectilinear mesh")  # noqa: TRY004
        ny, nx = self.mesh.shape
        for name in ("u", "v"):
            values = getattr(self, name)
            try:
                # Iterators have no array protocol. Arrays, including strided
                # component views of a snapshot, stay in compiled code.
                if isinstance(values, Iterator):
                    values = np.fromiter(values, dtype=np.float64)
                samples = np.asarray(values)
                if samples.ndim != 1 or np.iscomplexobj(samples):
                    raise ValueError("expected one real component per vertex")
                converted = samples.astype(np.float64, copy=False)
            except (OverflowError, ValueError, TypeError) as exc:
                raise ValueError("velocity samples must be finite numbers") from exc
            if len(converted) != nx*ny or not np.isfinite(converted).all():
                raise ValueError("one finite velocity component per grid vertex is required")
            # A bytes owner keeps cached analyses valid after callers edit the
            # original array or attempt to re-enable writes on our public view.
            object.__setattr__(self, name, np.frombuffer(converted.tobytes(), dtype=np.float64))
        for axis in self._axes:
            if any(not isfinite(b-a) or b <= a for a,b in itertools.pairwise(axis)):
                raise ValueError("grid cells must have finite positive width")
        if self.mesh.boundary_semantics == "no_flux":
            if not self.mesh.periodic[0] and self.u.reshape(ny, nx)[:, [0, -1]].any():
                raise ValueError("no_flux requires zero normal velocity on each x wall")
            if not self.mesh.periodic[1] and self.v.reshape(ny, nx)[[0, -1], :].any():
                raise ValueError("no_flux requires zero normal velocity on each y wall")

    @cached_property
    def _components(self):
        # Native Python floats on scalar traces and in exact rational tests.
        return memoryview(self.u), memoryview(self.v)

    @cached_property
    def _axes(self):
        return tuple(axis + (axis[0] + period,) if period is not None else axis
                     for axis, period in zip((self.mesh.x, self.mesh.y), self.mesh.periods))

    @cached_property
    def min_spacing(self):
        return min(b-a for axis in self._axes for a,b in itertools.pairwise(axis))

    def wrap(self, x, y):
        point = []
        for value, axis, period in zip((x, y), self._axes, self.mesh.periods):
            if not isfinite(value):
                raise ValueError("velocity lookup requires finite coordinates")
            if period is not None and not axis[0] <= value < axis[-1]:
                value = axis[0] + (value-axis[0]) % period
            point.append(value)
        return tuple(point)

    def delta(self, start, end):
        """Shortest signed displacement from start to end on the domain."""
        displacement = []
        for a, b, period in zip(start, end, self.mesh.periods):
            d = b-a
            if period is not None:
                d -= round(d/period)*period
            displacement.append(d)
        return tuple(displacement)

    def _indices(self, i, j):
        ny, nx = self.mesh.shape
        row, top = j*nx, ((j+1) % ny)*nx
        right = (i+1) % nx
        return row+i, row+right, top+right, top+i

    def velocity(self, x, y):
        x, y = self.wrap(x, y)
        xx, yy = self._axes
        if not xx[0] <= x <= xx[-1] or not yy[0] <= y <= yy[-1]:
            raise ValueError("outside nonperiodic velocity grid")
        i = min(bisect_right(xx, x)-1, len(xx)-2)
        j = min(bisect_right(yy, y)-1, len(yy)-2)
        r, s = (x-xx[i])/(xx[i+1]-xx[i]), (y-yy[j])/(yy[j+1]-yy[j])
        a, b, c, d = self._indices(i, j)
        return tuple((1-s)*((1-r)*field[a]+r*field[b]) + s*((1-r)*field[d]+r*field[c])
                     for field in self._components)

    def _sample_block(self, component, first, stop):
        """Corner samples for cell rows [first, stop), including seam neighbors."""
        ny, nx = self.mesh.shape
        samples = component.reshape(ny, nx)[first:stop + 1]
        if stop == ny:
            samples = np.concatenate((samples, component[:nx][None, :]), axis=0)
        if self.mesh.periodic[0]:
            samples = np.concatenate((samples, samples[:, :1]), axis=1)
        return samples

    def _cell_blocks(self):
        ny, nx = self.mesh.shape
        rows = ny if self.mesh.periodic[1] else ny - 1
        # Limit dense scratch arrays even when the input contains millions of cells.
        block_rows = max(1, 65_536 // nx)
        for first in range(0, rows, block_rows):
            stop = min(first + block_rows, rows)
            yield first, self._sample_block(self.u, first, stop), self._sample_block(self.v, first, stop)

    def _candidate_cells(self):
        """Cells where both bilinear corner ranges contain zero, in row-major order."""
        def all_corners(mask):
            horizontal = mask[:, :-1] & mask[:, 1:]
            return horizontal[:-1] & horizontal[1:]

        for first, u, v in self._cell_blocks():
            excluded = all_corners(u > 0) | all_corners(u < 0)
            excluded |= all_corners(v > 0) | all_corners(v < 0)
            rows, columns = np.nonzero(~excluded)
            for j, i in zip(rows.tolist(), columns.tolist()):
                yield i, first + j

    @cached_property
    def _divergence_summary(self):
        lower, upper, solenoidal = inf, -inf, True
        xx, yy = self._axes
        dx, dy = np.diff(xx), np.diff(yy)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for first, u, v in self._cell_blocks():
                rows = v.shape[0] - 1
                ux = np.diff(u, axis=1) / dx
                vy = np.diff(v, axis=0) / dy[first:first + rows, None]
                lo = np.minimum(ux[:-1], ux[1:]) + np.minimum(vy[:, :-1], vy[:, 1:])
                hi = np.maximum(ux[:-1], ux[1:]) + np.maximum(vy[:, :-1], vy[:, 1:])
                ux_scale = np.maximum(abs(ux[:-1]), abs(ux[1:]))
                vy_scale = np.maximum(abs(vy[:, :-1]), abs(vy[:, 1:]))
                error = _EPS * np.maximum(ux_scale, vy_scale)
                if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.isfinite(error).all()):
                    return (-inf, inf), False
                lower = min(lower, nextafter(float(np.min(lo - error)), -inf))
                upper = max(upper, nextafter(float(np.max(hi + error)), inf))
                solenoidal &= bool(np.all(np.maximum(abs(lo), abs(hi)) <= error))
        return (lower, upper), solenoidal

    @property
    def divergence_bounds(self) -> tuple[float, float]:
        """Full-domain range of bilinear divergence with a roundoff envelope."""
        return self._divergence_summary[0]

    @property
    def incompressible(self) -> bool:
        """Whether each interpolated cell is divergence-free to roundoff."""
        return self._divergence_summary[1]

    @cached_property
    def _equilibria(self):
        xx, yy = self._axes
        sectors = {}
        for i, j in self._candidate_cells():
            idx = self._indices(i, j)
            u, v = (tuple(component[k] for k in idx) for component in self._components)
            dx, dy = xx[i+1]-xx[i], yy[j+1]-yy[j]
            try:
                zeros = _zeros(tuple(map(Fraction, u)), tuple(map(Fraction, v)))
            except ValueError as exc:
                raise ValueError(f"{exc} in cell ({i}, {j})") from exc
            for r, s in zeros:
                # Exact mesh-index coordinates identify an edge zero even
                # when it is shared by different one-sided Jacobians.
                a, b = i+r, j+s
                if self.mesh.periodic[0]:
                    a %= len(xx)-1
                if self.mesh.periodic[1]:
                    b %= len(yy)-1
                matrix = (_gradient(u, float(r), float(s), dx, dy)
                          + _gradient(v, float(r), float(s), dx, dy))
                conservative = _solenoidal(_divergence(u, v, dx, dy))
                sectors.setdefault((a, b), []).append(_sector(matrix, r, s, conservative))
        results = []
        positions = set()
        for (a, b), incident in sorted(sectors.items(), key=lambda item: item[0][::-1]):
            i, j = int(a), int(b)
            x = xx[i] if a == i else xx[i] + float(a-i)*(xx[i+1]-xx[i])
            y = yy[j] if b == j else yy[j] + float(b-j)*(yy[j+1]-yy[j])
            if (x, y) in positions:
                raise ValueError("velocity zeros cannot be resolved at floating-point coordinate precision")
            positions.add((x,y))
            walls = sum(not periodic and k in (0,len(axis)-1)
                        for periodic, k, axis in zip(self.mesh.periodic, (a,b), self._axes))
            results.append(_classify((x,y), incident, walls, self.mesh.boundary_semantics == "no_flux"))
        return tuple(results)

    def equilibria(self) -> tuple[Equilibrium, ...]:
        """Enumerate equilibria in y/x order. Their indices identify trace endpoints."""
        return self._equilibria
