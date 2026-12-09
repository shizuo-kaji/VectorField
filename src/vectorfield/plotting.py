"""Matplotlib views in physical grid coordinates and scalar-height coordinates."""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise
from operator import index
from typing import TYPE_CHECKING

import numpy as np

from .core import Grid2D, VectorField2D, _real_array, coerce_vector_field

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from .topology.persistence import H0Result
    from .topology.separatrix import Extraction


def _axes(ax):
    if ax is None:
        from matplotlib import pyplot

        _, ax = pyplot.subplots()
    return ax


def _axis_coordinates(values, shape, axis):
    size = shape[1] if axis == "x" else shape[0]
    if values is None:
        return np.arange(size)
    values = _real_array(values, axis)
    if values.ndim == 2 and values.shape == shape:
        reference = values[:1, :] if axis == "x" else values[:, :1]
        if np.all(values == reference):
            return reference.ravel()
    if values.shape == (size,):
        return values
    raise ValueError(f"{axis} must be a length-{size} axis or matching rectilinear meshgrid.")


def _plot_grid(shape, grid, x, y):
    if grid is None:
        return Grid2D(_axis_coordinates(x, shape, "x"), _axis_coordinates(y, shape, "y"))
    if x is not None or y is not None:
        raise ValueError("Supply either grid or explicit x and y coordinates.")
    if grid.shape != shape:
        raise ValueError("Grid shape must match field shape.")
    return grid


def _display_axes(grid):
    return tuple(
        axis if period is None else np.append(axis, axis[0] + period)
        for axis, period in zip((grid.x, grid.y), grid.periods)
    )


def _close_periodic_seams(values, grid):
    if grid.periods[0] is not None:
        values = np.concatenate((values, values[:, :1]), axis=1)
    if grid.periods[1] is not None:
        values = np.concatenate((values, values[:1]), axis=0)
    return values


def _spatial_axes(ax, xlim, ylim, title):
    ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="x", ylabel="y")
    if title is not None:
        ax.set_title(title)


def plot_scalar_field(
    field: np.ndarray,
    *,
    grid: Grid2D | None = None,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    ax: Axes | None = None,
    levels: int | list[float] | None = 3,
    title: str | None = None,
    norm=None,
    cmap: str = "coolwarm",
    colorbar: bool = True,
) -> Axes:
    """Draw nodal samples at their physical coordinates, with optional contours.

    The first array index increases along y. Set levels=None to show only
    sampled colors. Periodic axes display one complete fundamental interval.
    """
    samples = np.ma.asarray(field)
    scalar = _real_array(samples.data, "scalar field")
    if np.ma.is_masked(samples):
        scalar = np.where(samples.mask, np.nan, scalar)
    if scalar.ndim != 2:
        raise ValueError("field must be a 2D array.")
    grid = _plot_grid(scalar.shape, grid, x, y)
    x_coords, y_coords = _display_axes(grid)
    scalar = _close_periodic_seams(scalar, grid)
    ax = _axes(ax)
    colors = ax.pcolormesh(x_coords, y_coords, scalar, shading="nearest", cmap=cmap, norm=norm)
    if levels is not None and np.any(np.isfinite(scalar)) and np.nanmax(scalar) > np.nanmin(scalar):
        ax.contour(x_coords, y_coords, scalar, levels=levels, colors="k", linewidths=0.7)
    _spatial_axes(ax, (x_coords[0], x_coords[-1]), (y_coords[0], y_coords[-1]), title)
    if colorbar:
        ax.figure.colorbar(colors, ax=ax)
    return ax


def _uniform(axis):
    steps = np.diff(axis)
    return np.allclose(steps, steps[0], rtol=1e-10, atol=0)


def plot_vector_field(
    field: VectorField2D | np.ndarray,
    *,
    grid: Grid2D | None = None,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    quiver: bool = False,
    norm=None,
    density: float | tuple[float, float] = (0.5, 1.0),
    cmap: str = "coolwarm",
    colorbar: bool = True,
    max_arrows: int = 32,
    stream_shape: tuple[int, int] | None = None,
) -> Axes:
    """Draw velocity colored by speed on the field's physical domain.

    Quivers use at most max_arrows native samples per axis. Streamlines need
    uniform display coordinates. On nonuniform axes, the bilinear velocity
    model is sampled on an equally spaced display grid. Set stream_shape to
    (ny, nx) to control its resolution. Periodic streamlines are cropped at
    the displayed domain edges.
    """
    if x is not None or y is not None:
        if isinstance(field, VectorField2D):
            if grid is not None:
                raise ValueError("A sampled field already carries its grid.")
            old = field.grid
            x = old.x if x is None else _axis_coordinates(x, old.shape, "x")
            y = old.y if y is None else _axis_coordinates(y, old.shape, "y")
            if not (np.array_equal(x, old.x) and np.array_equal(y, old.y)):
                grid = Grid2D(x, y, periods=old.periods, boundary=old.boundary)
                field = VectorField2D.from_array(field.values, grid=grid)
        else:
            shape = np.shape(field)
            if len(shape) != 3 or shape[-1] != 2:
                raise ValueError("field must have shape (ny, nx, 2).")
            field = VectorField2D.from_array(field, grid=_plot_grid(shape[:2], grid, x, y))
    else:
        field = coerce_vector_field(field, grid=grid)
    grid = field.grid
    x_coords, y_coords = _display_axes(grid)
    ax = _axes(ax)
    if quiver:
        if stream_shape is not None:
            raise ValueError("stream_shape applies to streamlines.")
        if index(max_arrows) < 2:
            raise ValueError("max_arrows must be at least 2.")
        ix = np.linspace(0, len(grid.x) - 1, min(max_arrows, len(grid.x)), dtype=int)
        iy = np.linspace(0, len(grid.y) - 1, min(max_arrows, len(grid.y)), dtype=int)
        selection = np.ix_(iy, ix)
        u, v = field.u[selection], field.v[selection]
        speed = np.hypot(u, v)
        colors = ax.quiver(
            grid.x[ix], grid.y[iy], u, v, speed,
            angles="xy", scale_units="xy", pivot="mid", cmap=cmap, norm=norm,
            scale=None if speed.any() else 1,
        )
    else:
        if stream_shape is not None or not (_uniform(x_coords) and _uniform(y_coords)):
            if stream_shape is None:
                ny, nx = len(y_coords), len(x_coords)
            else:
                ny, nx = map(index, stream_shape)
                if min(ny, nx) < 2:
                    raise ValueError("stream_shape must contain at least two samples per axis.")
            x_coords = np.linspace(x_coords[0], x_coords[-1], nx)
            y_coords = np.linspace(y_coords[0], y_coords[-1], ny)
            displayed = field.sample_grid(Grid2D(x_coords, y_coords))
            u, v = displayed.u, displayed.v
        else:
            u, v = _close_periodic_seams(field.u, grid), _close_periodic_seams(field.v, grid)
        stream = ax.streamplot(
            x_coords, y_coords, u, v, color=np.hypot(u, v),
            linewidth=1.5, cmap=cmap, norm=norm, density=density,
        )
        colors = stream.lines
    _spatial_axes(ax, (x_coords[0], x_coords[-1]), (y_coords[0], y_coords[-1]), title)
    if colorbar:
        ax.figure.colorbar(colors, ax=ax, label="Speed")
    return ax


def _wrapped_paths(path, periods, bounds):
    """Split a lifted polyline exactly where it crosses a periodic cell edge."""
    points = np.asarray(path, dtype=float)
    if len(points) < 2:
        return []
    if not any(periods):
        return [points]

    def tile_offsets(vertices):
        offsets = np.zeros_like(vertices)
        for axis, period in enumerate(periods):
            if period is not None:
                origin = bounds[axis][0]
                offsets[..., axis] = np.floor((vertices[..., axis] - origin) / period) * period
        return offsets

    offsets = tile_offsets(points)
    jumps = np.flatnonzero(np.any(offsets[1:] != offsets[:-1], axis=1))
    parts = [run for run in np.split(points - offsets, jumps + 1) if len(run) > 1]
    for i in jumps:
        start, end = points[i:i + 2]
        fractions = {0.0, 1.0}
        for axis, period in enumerate(periods):
            if period is None or offsets[i, axis] == offsets[i + 1, axis]:
                continue
            low, high = sorted((offsets[i, axis], offsets[i + 1, axis]))
            count = round((high - low) / period)
            for step in range(1, count + 1):
                seam = bounds[axis][0] + low + step * period
                t = (seam - start[axis]) / (end[axis] - start[axis])
                if 0 < t < 1:
                    fractions.add(t)
        for a, b in pairwise(sorted(fractions)):
            segment = start + np.array([[a], [b]]) * (end - start)
            parts.append(segment - tile_offsets(segment.mean(axis=0)))
    return parts


def plot_separatrices(
    extraction: Extraction,
    *,
    ax: Axes | None = None,
    show_branches: bool = True,
    legend: bool = True,
    title: str | None = None,
) -> Axes:
    """Draw a velocity extraction in physical coordinates, alone or over a field.

    Solid paths represent reciprocally matched connections. Other traced rays
    use separate stable and unstable styles. Periodic paths wrap at the seams.
    """
    from matplotlib.collections import LineCollection

    ax = _axes(ax)
    bounds = extraction.domain.get("bounds")
    periods = extraction.domain.get("periods", (None, None))
    groups = defaultdict(list)
    for edge in extraction.connections:
        groups["Connection"].extend(_wrapped_paths(edge.points, periods, bounds))
    if show_branches:
        for branch in extraction.branches:
            if branch.status != "connected":
                label = f"{branch.manifold.capitalize()} branch"
                groups[label].extend(_wrapped_paths(branch.points, periods, bounds))
    styles = {
        "Connection": ("#242526", "-", 2.2),
        "Stable branch": ("#305e9e", "--", 1.6),
        "Unstable branch": ("#ac401c", ":", 1.8),
    }
    for label, lines in groups.items():
        if lines:
            color, style, width = styles[label]
            ax.add_collection(LineCollection(
                lines, colors=color, linestyles=style, linewidths=width, label=label, zorder=3
            ))
    positions = defaultdict(list)
    for eq in extraction.equilibria:
        positions[eq.kind].append(eq.position)
    markers = {"saddle": "X", "boundary_saddle": "X", "center": "o", "degenerate": "D"}
    for kind, points in positions.items():
        xs, ys = np.asarray(points).T
        ax.scatter(
            xs, ys, marker=markers.get(kind, "s"), s=48, facecolor="white",
            edgecolor="#242526", zorder=4, label=kind.replace("_", " ").capitalize(),
        )
    if bounds is None:
        ax.autoscale_view()
        bounds = (ax.get_xlim(), ax.get_ylim())
    _spatial_axes(ax, *bounds, title)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend()
    return ax


def plot_persistence_diagram(
    result: H0Result, *, ax: Axes | None = None, title: str | None = None,
) -> Axes:
    """Plot finite H0 birth/death pairs and essential births above the frame."""
    ax = _axes(ax)
    births = [p.birth for p in result.finite_pairs]
    deaths = [p.death for p in result.finite_pairs]
    heights = [*births, *deaths, *result.essential_births]
    low, high = (min(heights), max(heights)) if heights else (0.0, 1.0)
    pad = 0.05 * (high - low) if high > low else max(0.05 * abs(low), 0.5)
    limits = (low - pad, high + pad)
    ax.plot(limits, limits, color="0.6", linewidth=1, zorder=0)
    if births:
        ax.scatter(births, deaths, color="#305e9e", label="Finite")
    if result.essential_births:
        ax.scatter(
            result.essential_births, np.full(len(result.essential_births), 1.0),
            transform=ax.get_xaxis_transform(), clip_on=False, marker="^",
            color="#ac401c", label="Essential (infinite death)",
        )
    ax.set(xlim=limits, ylim=limits, xlabel="Birth", ylabel="Death", aspect="equal")
    if title is not None:
        ax.set_title(title)
    if heights:
        ax.legend()
    return ax
