"""Line integral convolution of texture along stationary planar streamlines."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import map_coordinates

from .core import VectorField2D, _real_array, _real_scalar
from .plotting import _close_periodic_seams, _display_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class _RasterAxis:
    """Convert physical coordinates to fractional indices in a seam-closed raster."""

    def __init__(self, axis, period):
        self.axis = axis
        self.period = period
        self.indices = np.arange(len(axis), dtype=float)
        widths = np.diff(axis)
        self.min_width = widths.min()
        self.uniform = np.allclose(widths, widths[0], atol=0, rtol=1e-12)
        self.width = (axis[-1] - axis[0]) / (len(axis) - 1)
        self.lower_limit = np.nextafter(axis[0], -np.inf)
        self.upper_limit = np.nextafter(axis[-1], np.inf)

    def locate(self, x):
        lower = self.axis[0]
        if self.period is None:
            inside = (x >= self.lower_limit) & (x <= self.upper_limit)
        else:
            inside = True
            x = lower + np.remainder(x - lower, self.period)
        if self.uniform:
            return (x - lower) / self.width, inside
        return np.interp(x, self.axis, self.indices), inside


def _direction(u, v):
    with np.errstate(over="ignore"):
        speed = np.hypot(u, v)
    # Scaling recovers a direction even when its magnitude exceeds binary64.
    if np.isinf(speed).any() or np.any((speed > 0) & (speed < np.finfo(float).tiny)):
        scale = np.maximum(np.abs(u), np.abs(v))
        scale = np.where(scale > 0, scale, 1)
        u, v = u / scale, v / scale
        speed = np.hypot(u, v)
    moving = speed > 0
    divisor = np.where(moving, speed, 1)
    return u / divisor, v / divisor, moving


def line_integral_convolution(
    field: VectorField2D,
    *,
    steps: int = 12,
    step_size: float | None = None,
    noise=None,
    seed: int | None = 0,
) -> np.ndarray:
    """Average a texture in both streamline directions, returning (ny, nx) samples.

    Each pass takes at most `steps` midpoint steps of physical arc length
    `step_size` (default: the smallest grid spacing). Both the velocity
    and texture are interpolated bilinearly. Cropped rays and stationary
    rays stop accumulating samples; periodic directions wrap continuously.
    The center contributes once even at a zero. A supplied texture takes
    precedence over the seeded uniform white noise.
    """
    if not isinstance(field, VectorField2D):
        raise TypeError("field must be a VectorField2D carrying its physical grid.")
    if isinstance(steps, (bool, np.bool_)) or index(steps) < 0:
        raise ValueError("steps must be a nonnegative integer.")
    grid = field.grid
    x_axis, y_axis = (
        _RasterAxis(axis, period) for axis, period in zip(_display_axes(grid), grid.periods)
    )
    step = (
        min(x_axis.min_width, y_axis.min_width)
        if step_size is None
        else _real_scalar(step_size, "step_size")
    )
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step_size must be positive and finite.")
    if noise is None:
        texture = np.random.default_rng(seed).random(grid.shape)
    else:
        texture = _real_array(noise, "noise")
        if texture.shape != grid.shape or not np.isfinite(texture).all():
            raise ValueError("noise must contain one finite value per grid node.")

    if steps == 0:
        return texture.copy()
    # A box-weighted mean stays within the input range even for very large
    # user-supplied texture values. Scale when the intermediate sum could overflow.
    scale = np.max(np.abs(texture))
    rescale = scale > np.finfo(float).max / (2 * steps + 1)
    if rescale:
        texture = texture / scale
    result = texture.copy()
    u, v, texture = (
        np.ascontiguousarray(_close_periodic_seams(samples, grid))
        for samples in (field.u, field.v, texture)
    )

    def sample(data, coords):
        return map_coordinates(data, coords, order=1, mode="nearest", prefilter=False)

    def locate(x, y):
        i, inside_x = x_axis.locate(x)
        j, inside_y = y_axis.locate(y)
        return np.stack((j, i)), inside_x & inside_y

    # Tile the seeds, retaining the complete field for interpolation across tiles.
    ny, nx = grid.shape
    rows = max(1, 32_768 // nx)
    for first in range(0, ny, rows):
        block = slice(first, min(ny, first + rows))
        total = result[block]
        counts = np.ones(total.shape, dtype=np.int64)
        start_x, start_y = np.meshgrid(grid.x, grid.y[block])
        initial = _direction(field.u[block], field.v[block])
        for h in (-step, step):
            x, y = start_x, start_y
            dx, dy, active = initial
            for n in range(steps):
                if not np.any(active):
                    break
                middle, mid_inside = locate(x + (0.5 * h) * dx, y + (0.5 * h) * dy)
                mx, my, mid_moving = _direction(sample(u, middle), sample(v, middle))
                x, y = x + h * mx, y + h * my
                end, inside = locate(x, y)
                active = active & mid_inside & mid_moving & inside
                np.add(total, sample(texture, end), out=total, where=active)
                counts += active
                if n + 1 < steps:
                    dx, dy, moving = _direction(sample(u, end), sample(v, end))
                    active &= moving
        total /= counts
    if rescale:
        result *= scale
    return result


def plot_lic(
    field: VectorField2D,
    *,
    ax: Axes | None = None,
    steps: int = 12,
    step_size: float | None = None,
    noise=None,
    seed: int | None = 0,
    cmap: str = "gray",
    norm=None,
    title: str | None = None,
) -> Axes:
    """Draw a LIC texture in field coordinates and return the Matplotlib axes."""
    from .plotting import plot_scalar_field

    image = line_integral_convolution(
        field, steps=steps, step_size=step_size, noise=noise, seed=seed
    )
    return plot_scalar_field(
        image,
        grid=field.grid,
        ax=ax,
        levels=None,
        cmap=cmap,
        norm=norm,
        colorbar=False,
        title=title,
    )
