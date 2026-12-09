"""Direct integration of squared transport distance over convex Laguerre cells."""

from math import fsum

import numpy as np


def _polygon_cost(polygon, site, density):
    """Integrate on a triangle fan using its positive, degree-two midpoint rule."""
    if len(polygon) < 3:
        return 0.0
    a = polygon[1:-1] - polygon[0]
    b = polygon[2:] - polygon[0]
    mass = (0.5 * density) * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    # Subtract the target before forming edge midpoints. The integrand is a
    # squared displacement, including when the entire cell is close to the site.
    d = 0.5 * (polygon - site)

    def squared(v):
        return np.einsum("ij,ij->i", v, v)

    values = squared(d[0] + d[1:-1]) + squared(d[1:-1] + d[2:]) + squared(d[2:] + d[0])
    return mass @ (values / 3)


def _clip_axis(polygon, axis, bound, keep_above):
    """Clip a convex polygon and put intersections exactly on the grid line."""
    distance = polygon[:, axis] - bound
    inside = distance >= 0 if keep_above else distance <= 0
    if inside.all():
        return polygon
    if not inside.any():
        return polygon[:0]
    clipped = []
    for i, keep in enumerate(inside):
        j = i - 1
        if keep != inside[j]:
            # Interpolate from the closer end to resolve a cut near a vertex.
            a, b = (i, j) if abs(distance[i]) <= abs(distance[j]) else (j, i)
            t = distance[a] / (distance[a] - distance[b])
            point = polygon[a] + t * (polygon[b] - polygon[a])
            point[axis] = bound
            clipped.append(point)
        if keep:
            clipped.append(polygon[i])
    return np.asarray(clipped)


def _overlapping_bins(axis, coordinates):
    lo = max(0, np.searchsorted(axis, coordinates.min(), side="right") - 1)
    hi = min(len(axis) - 1, np.searchsorted(axis, coordinates.max(), side="left"))
    return range(lo, hi)


def _cell_costs(source, polygon, site):
    if len(polygon) < 3:
        return
    if source.uniform:
        yield _polygon_cost(polygon, site, source.rho)
        return
    for j in _overlapping_bins(source.y, polygon[:, 1]):
        band = _clip_axis(polygon, 1, source.y[j], True)
        band = _clip_axis(band, 1, source.y[j + 1], False)
        if len(band) < 3:
            continue
        bins = _overlapping_bins(source.x, band[:, 0])
        for offset in np.flatnonzero(source.rho[j, bins.start : bins.stop]):
            i = bins.start + offset
            patch = _clip_axis(band, 0, source.x[i], True)
            patch = _clip_axis(patch, 0, source.x[i + 1], False)
            yield _polygon_cost(patch, site, source.rho[j, i])


def integrated_squared_cost(source, cells, sites):
    """Mean squared transport cost in the coordinate system shared by all inputs."""
    return fsum(
        cost for polygon, site in zip(cells, sites) for cost in _cell_costs(source, polygon, site)
    )
