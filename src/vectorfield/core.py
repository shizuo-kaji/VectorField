"""Rectilinear geometry and sampled planar velocities in physical coordinates.

Public points are (x, y). A snapshot stores (u, v) at values[j, i] for
(x[i], y[j]). Axis samples are strictly increasing. Periodic axes omit the
repeated endpoint and record the full physical period.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

import numpy as np
import numpy.typing as npt

Array2D = npt.NDArray[np.float64]
Array3D = npt.NDArray[np.float64]
Spacing = tuple[float, float]


def _real_array(values: npt.ArrayLike, name: str, *, copy: bool = False) -> np.ndarray:
    """Convert to binary64 while preserving the meaning of masked and complex input."""
    # ma.asarray also preserves masks when callers supply a list of masked rows.
    raw = values if isinstance(values, np.ndarray) else np.ma.asarray(values)
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} contains masked values.")
    source = np.asarray(raw)
    if np.iscomplexobj(source):
        raise ValueError(f"{name} must be real-valued.")
    if source.dtype.kind == "O":
        # An object array can hide NumPy scalars which would cast to float
        # with only a warning; Fraction and other real inputs remain usable.
        for item in source.flat:
            if np.ma.is_masked(item):
                raise ValueError(f"{name} contains masked values.")
            if np.iscomplexobj(item):
                raise ValueError(f"{name} must be real-valued.")
    return source.astype(float, order="C" if copy else "K", copy=copy)


def _real_scalar(value, name: str) -> float:
    scalar = _real_array(value, name)
    if scalar.ndim != 0:
        raise ValueError(f"{name} must be a real scalar.")
    return float(scalar)


def _axis(values: npt.ArrayLike, name: str, minimum: int = 2) -> np.ndarray:
    axis = _real_array(values, name, copy=True)
    if axis.ndim != 1 or axis.size < minimum or not np.isfinite(axis).all():
        raise ValueError(f"{name} must be a finite 1D axis with at least {minimum} samples.")
    widths = np.diff(axis)
    if not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError(f"{name} must be strictly increasing with finite cell widths.")
    axis.setflags(write=False)
    return axis


@dataclass(frozen=True, slots=True, eq=False)
class Grid2D:
    """Physical x/y axes, periods in (x, y) order and wall semantics.

    'cropped' marks the limits of observation. 'no_flux' requires zero normal
    velocities at physical walls. A doubly periodic domain has boundary 'none'.
    """

    x: np.ndarray
    y: np.ndarray
    _: KW_ONLY
    periods: tuple[float | None, float | None] = (None, None)
    boundary: str | None = None

    def __post_init__(self) -> None:
        if len(self.periods) != 2:
            raise ValueError("periods must contain an x period and a y period.")
        periods = tuple(None if p is None else _real_scalar(p, "period") for p in self.periods)
        object.__setattr__(self, "periods", periods)
        for name, period in zip(("x", "y"), periods):
            axis = _axis(getattr(self, name), name, minimum=2 if period is None else 3)
            if period is not None:
                end = axis[0] + period
                if not np.isfinite(end) or end <= axis[-1] or period <= axis[-1] - axis[0]:
                    raise ValueError(f"{name} period must exceed the span; omit repeated endpoint.")
            object.__setattr__(self, name, axis)
        torus = all(p is not None for p in periods)
        boundary = self.boundary if self.boundary is not None else ("none" if torus else "cropped")
        if boundary not in {"cropped", "no_flux", "none"} or torus != (boundary == "none"):
            raise ValueError("Use boundary='none' on a torus, otherwise 'cropped' or 'no_flux'.")
        object.__setattr__(self, "boundary", boundary)

    @property
    def shape(self) -> tuple[int, int]:
        return self.y.size, self.x.size

    @property
    def spacing(self) -> Spacing:
        """Return uniform (dy, dx), raising ValueError on a nonuniform grid."""
        result = []
        for axis, period in zip((self.y, self.x), reversed(self.periods)):
            widths = np.diff(axis)
            if period is not None:
                widths = np.append(widths, axis[0] + period - axis[-1])
            step = float(widths.mean())
            if not np.allclose(widths, step, rtol=1e-9, atol=0):
                raise ValueError("This operation requires uniformly spaced grid axes.")
            result.append(step)
        return result[0], result[1]

    def _validate_vectors(self, values: np.ndarray) -> None:
        # Leading dimensions may index multiple snapshots on this grid.
        if values.shape[-3:] != (*self.shape, 2):
            raise ValueError("Velocity shape must match (ny, nx, 2) on the grid.")
        if not np.isfinite(values).all():
            raise ValueError("Velocity samples must be finite.")
        if self.boundary == "no_flux":
            if self.periods[0] is None and np.any(values[..., :, (0, -1), 0]):
                raise ValueError("no_flux requires zero normal velocity on each x wall.")
            if self.periods[1] is None and np.any(values[..., (0, -1), :, 1]):
                raise ValueError("no_flux requires zero normal velocity on each y wall.")

    def _locations(self, points: npt.ArrayLike):
        points = _xy_points(points)
        return (
            _locate(self.x, self.periods[0], points[..., 0]),
            _locate(self.y, self.periods[1], points[..., 1]),
        )


def _xy_points(values: npt.ArrayLike) -> np.ndarray:
    points = _real_array(values, "points")
    if points.shape[-1:] != (2,) or not np.isfinite(points).all():
        raise ValueError("points must contain finite (x, y) pairs with shape (..., 2).")
    return points


def _locate(axis: np.ndarray, period: float | None, coordinates: np.ndarray):
    """Locate scalar or broadcastable query coordinates on one physical axis."""
    if period is None:
        if np.any(coordinates < axis[0]) or np.any(coordinates > axis[-1]):
            raise ValueError("Query outside nonperiodic grid.")
        left = np.minimum(np.searchsorted(axis, coordinates, side="right") - 1, axis.size - 2)
        right = left + 1
        width = axis[right] - axis[left]
    else:
        end = axis[0] + period
        outside = (coordinates < axis[0]) | (coordinates >= end)
        if np.any(outside):
            coordinates = np.where(outside, axis[0] + (coordinates - axis[0]) % period, coordinates)
        left = np.searchsorted(axis, coordinates, side="right") - 1
        right = (left + 1) % axis.size
        width = np.where(right == 0, end, axis[right]) - axis[left]
    fraction = ((coordinates - axis[left]) / width)[..., None]
    return left, right, fraction


def _bilinear(values: np.ndarray, x_location, y_location) -> np.ndarray:
    left, right, fx = x_location
    bottom, top, fy = y_location
    lower = (1 - fx) * values[bottom, left] + fx * values[bottom, right]
    upper = (1 - fx) * values[top, left] + fx * values[top, right]
    return (1 - fy) * lower + fy * upper


def _grid_for(shape: tuple[int, int], grid: Grid2D | None, spacing: Spacing | None) -> Grid2D:
    if grid is not None:
        if spacing is not None:
            raise ValueError("Specify either grid or spacing.")
        if grid.shape != shape:
            raise ValueError("Grid shape must match the sampled data.")
        return grid
    dy, dx = spacing if spacing is not None else (1.0, 1.0)
    return Grid2D(np.arange(shape[1]) * dx, np.arange(shape[0]) * dy)


def _derivative_stencil(axis, period):
    """Two oriented edge differences and their weights at each axis sample.

    Edge i uses f[(i+1) % n] - f[i]. The stencil differentiates a local
    quadratic on unequal steps, evaluating at the middle node in the
    interior and at the end node on a cropped wall. Two nodes give a secant.
    """
    n = len(axis)
    widths = np.diff(axis)
    if n == 2:
        edge = np.zeros(n, dtype=np.intp)
        return edge, edge, np.full(n, 1 / widths[0]), np.zeros(n)
    right = np.arange(n)
    left = (right - 1) % n
    offset = np.zeros(n)  # Evaluation coordinate relative to the middle node.
    if period is None:
        left[[0, -1]] = 0, n - 3
        right[[0, -1]] = 1, n - 2
        offset[[0, -1]] = -widths[0], widths[-1]
    else:
        widths = np.append(widths, axis[0] + period - axis[-1])
    hl, hr = widths[left], widths[right]
    a = ((hr - 2 * offset) / (hl + hr)) / hl
    b = ((hl + 2 * offset) / (hl + hr)) / hr
    return left, right, a, b


def _derivative(values, axis, dimension, period):
    data = np.moveaxis(values, dimension, 0)
    left, right, a, b = _derivative_stencil(axis, period)
    # Subtract first so that a constant wall potential has exactly zero slope.
    delta = np.diff(data, axis=0) if period is None else np.diff(data, axis=0, append=data[:1])
    derivative = a[:, None] * delta[left] + b[:, None] * delta[right]
    return np.moveaxis(derivative, 0, dimension)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class VectorField2D:
    """A stationary snapshot with read-only velocity samples and a physical grid."""

    grid: Grid2D
    values: np.ndarray

    def __init__(
        self,
        u: npt.ArrayLike,
        v: npt.ArrayLike | None = None,
        *,
        grid: Grid2D | None = None,
        spacing: Spacing | None = None,
    ):
        if v is None:
            values = _real_array(u, "field", copy=True)
        else:
            values = np.stack((_real_array(u, "u"), _real_array(v, "v")), axis=-1)
        if values.ndim != 3 or values.shape[-1] != 2:
            raise ValueError("field must have shape (ny, nx, 2).")
        grid = _grid_for(values.shape[:2], grid, spacing)
        grid._validate_vectors(values)
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "grid", grid)

    @classmethod
    def from_array(
        cls, field: npt.ArrayLike, *, grid: Grid2D | None = None, spacing: Spacing | None = None
    ) -> VectorField2D:
        return cls(field, grid=grid, spacing=spacing)

    @classmethod
    def from_potential(
        cls,
        potential: npt.ArrayLike,
        *,
        grid: Grid2D | None = None,
        spacing: Spacing | None = None,
        kind: str = "gradient",
    ) -> VectorField2D:
        """Differentiate in physical units. Hamiltonian velocity is (H_y, -H_x)."""
        scalar = _real_array(potential, "potential")
        if scalar.ndim != 2 or not np.isfinite(scalar).all():
            raise ValueError("potential must be a finite 2D array.")
        grid = _grid_for(scalar.shape, grid, spacing)
        if kind == "hamiltonian" and grid.boundary == "no_flux":
            for walls, period in zip((scalar.T, scalar), grid.periods):
                if period is None and any(np.any(wall != wall[0]) for wall in walls[[0, -1]]):
                    raise ValueError("no_flux requires constant Hamiltonian on each wall.")
        grad_x = _derivative(scalar, grid.x, 1, grid.periods[0])
        grad_y = _derivative(scalar, grid.y, 0, grid.periods[1])
        if kind == "gradient":
            return cls(grad_x, grad_y, grid=grid)
        if kind == "hamiltonian":
            return cls(grad_y, -grad_x, grid=grid)
        raise ValueError("kind must be either 'gradient' or 'hamiltonian'.")

    @property
    def u(self) -> Array2D:
        return self.values[..., 0]

    @property
    def v(self) -> Array2D:
        return self.values[..., 1]

    # Component aliases used by earlier analysis code. Coordinates live on grid.
    x = u
    y = v

    @property
    def spacing(self) -> Spacing:
        return self.grid.spacing

    @property
    def shape(self) -> tuple[int, int]:
        return self.grid.shape

    @property
    def magnitude(self) -> Array2D:
        return np.hypot(self.u, self.v)

    def as_array(self) -> Array3D:
        return self.values

    def evaluate(self, points: npt.ArrayLike) -> np.ndarray:
        """Bilinear velocities at (..., 2) physical points, wrapping periodic axes."""
        return _bilinear(self.values, *self.grid._locations(points))

    def sample_grid(self, grid: Grid2D) -> VectorField2D:
        """Bilinearly resample on a rectilinear grid without constructing a point cloud."""
        if grid is self.grid:
            return self
        x_location = _locate(self.grid.x, self.grid.periods[0], grid.x[None, :])
        y_location = _locate(self.grid.y, self.grid.periods[1], grid.y[:, None])
        return VectorField2D.from_array(_bilinear(self.values, x_location, y_location), grid=grid)

    def divergence_curl(self) -> tuple[Array2D, Array2D]:
        grid = self.grid
        dudx = _derivative(self.u, grid.x, 1, grid.periods[0])
        dvdy = _derivative(self.v, grid.y, 0, grid.periods[1])
        dvdx = _derivative(self.v, grid.x, 1, grid.periods[0])
        dudy = _derivative(self.u, grid.y, 0, grid.periods[1])
        return dudx + dvdy, dvdx - dudy


def gradient_field(
    potential: npt.ArrayLike, *, grid: Grid2D | None = None, spacing: Spacing | None = None
) -> VectorField2D:
    return VectorField2D.from_potential(potential, grid=grid, spacing=spacing)


def hamiltonian_field(
    potential: npt.ArrayLike, *, grid: Grid2D | None = None, spacing: Spacing | None = None
) -> VectorField2D:
    return VectorField2D.from_potential(potential, grid=grid, spacing=spacing, kind="hamiltonian")


def divergence_curl(
    field: VectorField2D | npt.ArrayLike,
    *,
    grid: Grid2D | None = None,
    spacing: Spacing | None = None,
) -> tuple[Array2D, Array2D]:
    return coerce_vector_field(field, grid=grid, spacing=spacing).divergence_curl()


def coerce_vector_field(
    field: VectorField2D | npt.ArrayLike,
    *,
    grid: Grid2D | None = None,
    spacing: Spacing | None = None,
) -> VectorField2D:
    if isinstance(field, VectorField2D):
        if grid is not None or spacing is not None:
            raise ValueError("A sampled field already carries its grid.")
        return field
    return VectorField2D.from_array(field, grid=grid, spacing=spacing)


def integrate_field(
    field: VectorField2D | npt.ArrayLike,
    *,
    grid: Grid2D | None = None,
    spacing: Spacing | None = None,
) -> Array2D:
    """Line integral from the lower left, first along y then along x on each row.

    The origin has value zero. For a nonconservative field the chosen path matters.
    Uses trapezoidal integration on each physical interval.
    """
    from scipy.integrate import cumulative_trapezoid

    field = coerce_vector_field(field, grid=grid, spacing=spacing)
    vertical = cumulative_trapezoid(field.v[:, 0], field.grid.y, initial=0)
    horizontal = cumulative_trapezoid(field.u, field.grid.x, axis=1, initial=0)
    return vertical[:, None] + horizontal


def _integrate_spline(
    values: np.ndarray, axis: np.ndarray, oversampling: int, period: float | None
) -> np.ndarray:
    from scipy.integrate import cumulative_trapezoid
    from scipy.interpolate import CubicSpline

    fractions = np.arange(oversampling) / oversampling
    fine = np.concatenate(
        ((axis[:-1, None] + np.diff(axis)[:, None] * fractions).ravel(), axis[-1:])
    )
    bc_type = "not-a-knot"
    if period is not None:
        axis = np.append(axis, axis[0] + period)
        values = np.concatenate((values, values[..., :1]), axis=-1)
        bc_type = "periodic"
    spline = CubicSpline(axis, values, axis=-1, bc_type=bc_type)
    integral = cumulative_trapezoid(spline(fine), fine, axis=-1, initial=0)
    return integral[..., ::oversampling]


def integrate_interpolated(
    field: VectorField2D | npt.ArrayLike,
    *,
    oversampling: int = 2,
    grid: Grid2D | None = None,
    spacing: Spacing | None = None,
) -> Array2D:
    """Integrate the same axis-aligned paths after cubic interpolation along each path."""
    field = coerce_vector_field(field, grid=grid, spacing=spacing)
    if (
        isinstance(oversampling, bool)
        or not isinstance(oversampling, (int, np.integer))
        or oversampling < 1
    ):
        raise ValueError("oversampling must be a positive integer.")
    horizontal = _integrate_spline(field.u, field.grid.x, oversampling, field.grid.periods[0])
    vertical = _integrate_spline(field.v[:, 0], field.grid.y, oversampling, field.grid.periods[1])
    return vertical[:, None] + horizontal
