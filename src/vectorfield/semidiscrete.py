"""Quadratic transport from a rectangular, piecewise-constant density to sites."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError

from .core import Grid2D, _real_array, _real_scalar, _xy_points


@dataclass(frozen=True, slots=True, eq=False)
class SemidiscreteTransport:
    """Physical Laguerre cells and their transport to the corresponding target sites."""

    grid: Grid2D
    sites: np.ndarray
    weights: np.ndarray
    cells: tuple[np.ndarray, ...]
    masses: np.ndarray
    centroids: np.ndarray
    max_mass_error: float
    squared_cost: float
    iterations: int
    _slopes: np.ndarray = field(repr=False)
    _offsets: np.ndarray = field(repr=False)

    @property
    def site_to_centroid(self) -> np.ndarray:
        """Per-site barycentric displacement in the reverse (site to density) direction."""
        return self.centroids - self.sites

    def displacements(self, points) -> np.ndarray:
        """Forward displacement site - point. Equal power costs select the first site."""
        points = _xy_points(points)
        low = np.array([self.grid.x[0], self.grid.y[0]])
        high = np.array([self.grid.x[-1], self.grid.y[-1]])
        if np.any((points < low) | (points > high)):
            raise ValueError("query outside the source rectangle")
        flat = points.reshape(-1, 2)
        result = np.empty_like(flat)
        span = high - low
        origin = low + span / 2
        batch = max(1, 500_000 // len(self.sites))
        for start in range(0, len(flat), batch):
            block = flat[start : start + batch]
            query = (block - origin) / span.max()
            scores = query @ self._slopes.T + self._offsets
            result[start : start + batch] = self.sites[np.argmax(scores, axis=1)] - block
        return result.reshape(points.shape)


def _clip(polygon, signed):
    """Clip a convex CCW polygon against signed <= 0, preserving cyclic order."""
    result = []
    for i, inside in enumerate(signed <= 0):
        before = i - 1
        if inside != (signed[before] <= 0):
            t = signed[before] / (signed[before] - signed[i])
            result.append(polygon[before] + t * (polygon[i] - polygon[before]))
        if inside:
            result.append(polygon[i])
    return np.asarray(result).reshape(-1, 2)


def _power_neighbors(sites, offsets):
    """Lower lifted hull supplies active bisectors; direct clipping handles degeneracies."""
    count = len(sites)
    if count >= 16:
        try:
            hull = ConvexHull(np.column_stack((sites, -offsets)))
        except QhullError:
            pass
        else:
            neighbors = [set() for _ in sites]
            for face in hull.simplices[hull.equations[:, 2] < 0]:
                a, b, c = face
                neighbors[a].update((b, c))
                neighbors[b].update((a, c))
                neighbors[c].update((a, b))
            return [np.asarray(sorted(row), dtype=int) for row in neighbors]
    return [np.r_[:i, i + 1 : count] for i in range(count)]


def _power_cells(sites, offsets, rectangle):
    cells = []
    for i, neighbors in enumerate(_power_neighbors(sites, offsets)):
        polygon = rectangle
        if not len(neighbors) and len(sites) > 1:
            polygon = rectangle[:0]
        for j in neighbors:
            normal = sites[j] - sites[i]
            bound = (offsets[i] - offsets[j]) / 2
            signed = polygon @ normal - bound
            if (signed > 0).any():
                polygon = _clip(polygon, signed)
                if len(polygon) < 3:
                    break
        cells.append(polygon)
    return cells


class _Source:
    def __init__(self, x, y, density):
        self.x, self.y = x, y
        self.rectangle = np.array([[x[0], y[0]], [x[-1], y[0]], [x[-1], y[-1]], [x[0], y[-1]]])
        area = (x[-1] - x[0]) * (y[-1] - y[0])
        self.uniform = density is None
        if self.uniform:
            self.rho = 1 / area
            self.second = sum((a[0] ** 2 + a[0] * a[-1] + a[-1] ** 2) / 3 for a in (x, y))
            return
        rho = _real_array(density, "density")
        if rho.shape != (len(y) - 1, len(x) - 1) or not np.isfinite(rho).all():
            raise ValueError("density must be finite and supplied once per rectangular cell")
        if np.any(rho < 0) or rho.max() <= 0:
            raise ValueError("density must be nonnegative with positive integral")
        dx, dy = np.diff(x), np.diff(y)
        rho = rho / rho.max()
        self.rho = rho / np.sum(rho * dx * dy[:, None])
        strip_mass = self.rho * dx
        self.prefix = np.pad(strip_mass.cumsum(axis=1), ((0, 0), (1, 0)))
        strip_moment = strip_mass * ((x[:-1] + x[1:]) / 2)
        self.xprefix = np.pad(strip_moment.cumsum(axis=1), ((0, 0), (1, 0)))
        x2, y2 = ((a[:-1] ** 2 + a[:-1] * a[1:] + a[1:] ** 2) / 3 for a in (x, y))
        self.second = np.sum(strip_mass * dy[:, None] * (x2 + y2[:, None]))

    def moments(self, polygon):
        """Normalized mass and first moment of one convex polygon."""
        if len(polygon) < 3:
            return np.zeros(3)
        if self.uniform:
            # Fan around a polygon vertex avoids subtracting large areas for small cells.
            a, b = polygon[1:-1] - polygon[0], polygon[2:] - polygon[0]
            mass = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * (0.5 * self.rho)
            return np.r_[mass.sum(), mass @ ((a + b) / 3 + polygon[0])]
        # Green's theorem: integrate x-antiderivatives of rho, x*rho, y*rho
        # along the boundary. Split at grid lines; two-point Gauss is exact
        # on each polynomial piece, even for a cell spanning many density bins.
        moments = np.zeros(3)
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
            dx, dy = end - start
            if dy == 0:
                continue
            cuts = [0.0, 1.0]
            for axis, a, b in ((self.x, start[0], end[0]), (self.y, start[1], end[1])):
                if a != b:
                    edges = axis[
                        np.searchsorted(axis, min(a, b), side="right") : np.searchsorted(
                            axis, max(a, b)
                        )
                    ]
                    cuts.extend((edges - a) / (b - a))
            cuts = np.unique(cuts)
            half = np.diff(cuts) / 2
            mid = cuts[:-1] + half
            t = np.r_[mid - half / np.sqrt(3), mid + half / np.sqrt(3)]
            x, y = start[0] + dx * t, start[1] + dy * t
            i = np.searchsorted(self.x, x, side="right").clip(1, len(self.x) - 1) - 1
            j = np.searchsorted(self.y, y, side="right").clip(1, len(self.y) - 1) - 1
            partial = self.rho[j, i] * (x - self.x[i])
            f = self.prefix[j, i] + partial
            fx = self.xprefix[j, i] + partial * (x + self.x[i]) / 2
            moments += (dy * np.tile(half, 2)) @ np.column_stack((f, fx, y * f))
        return moments


def semidiscrete_transport(
    grid: Grid2D,
    sites,
    *,
    density=None,
    masses=None,
    tolerance=1e-7,
    max_iterations=200,
) -> SemidiscreteTransport:
    """Transport a continuous density to points under squared Euclidean cost.

    Grid axes delimit the rectangle and density bins. Supply a nonnegative
    (ny-1,nx-1) cell density or omit it for uniform density. Target site masses
    default to equal. Both measures are normalized to probability. Tolerance is
    the maximum absolute probability error per site. Nonconvergence raises.
    """
    if any(p is not None for p in grid.periods):
        raise ValueError("supply a nonperiodic source rectangle")
    sites = _xy_points(sites).copy()
    if sites.ndim != 2 or not len(sites) or len(np.unique(sites, axis=0)) != len(sites):
        raise ValueError("target sites must be a nonempty array of distinct (x, y) pairs")
    tolerance = _real_scalar(tolerance, "tolerance")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, Integral)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    target = np.ones(len(sites)) if masses is None else _real_array(masses, "masses")
    if target.shape != (len(sites),) or not np.isfinite(target).all() or np.any(target <= 0):
        raise ValueError("each site must have one finite, positive target mass")
    target = target / target.max()
    target /= target.sum()
    lower = np.array([grid.x[0], grid.y[0]])
    span = np.array([grid.x[-1], grid.y[-1]]) - lower
    scale, origin = span.max(), lower + span / 2
    source = _Source((grid.x - origin[0]) / scale, (grid.y - origin[1]) / scale, density)
    # Optimize affine intercepts instead of raw squared-distance weights.
    # A common translation of all target sites leaves the partition unchanged.
    # Removing it here also preserves discrimination when the sites are far
    # outside the source rectangle or very close to one another.
    differences = sites - sites[0]
    site_scale = np.max(np.abs(differences)) or scale
    centers = differences / site_scale

    def evaluate(offsets):
        cells = _power_cells(centers, offsets, source.rectangle)
        moments = np.array([source.moments(cell) for cell in cells])
        return cells, moments[:, 0], moments[:, 1:]

    def objective(offsets):
        _, mass, first = evaluate(offsets)
        grad = mass - target
        value = np.sum(2 * centers * first) + grad @ offsets
        return value, grad

    answer = minimize(
        objective,
        -np.sum(centers**2, axis=1),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": tolerance / 4, "ftol": 0.0, "maxiter": max_iterations, "maxls": 50},
    )
    offsets = answer.x - np.mean(answer.x)
    cells, mass, first = evaluate(offsets)
    error = float(np.max(np.abs(mass - target)))
    if not np.isfinite(error) or error > tolerance or np.any(mass <= 0):
        raise RuntimeError(
            f"transport mass error {error:.3g} after {answer.nit} iterations: {answer.message}"
        )
    local_sites = (sites - origin) / scale
    site_second = mass @ np.sum(local_sites**2, axis=1)
    cost = source.second + site_second - 2 * np.sum(local_sites * first)
    if cost <= np.sqrt(np.finfo(float).eps) * (source.second + site_second):
        from ._transport_cost import integrated_squared_cost

        cost = integrated_squared_cost(source, cells, local_sites)
    weights = np.sum(differences * (differences + 2 * (sites[0] - origin)), axis=1)
    weights += offsets * site_scale * scale
    weights -= weights.mean()
    sites.setflags(write=False)
    return SemidiscreteTransport(
        grid,
        sites,
        weights,
        tuple(origin + p * scale for p in cells),
        mass,
        origin + scale * first / mass[:, None],
        error,
        float(max(0.0, cost) * scale**2),
        answer.nit,
        2 * centers,
        offsets,
    )
