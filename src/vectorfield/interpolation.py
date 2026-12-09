"""Sparse local Gaussian RBF regression of scattered planar velocities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

from .core import Grid2D, VectorField2D, _real_array, _real_scalar, _xy_points


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _neighbors(tree, points, count, sigma):
    distances, indices = tree.query(points, k=count)
    # cKDTree squeezes the last dimension for one neighbour.
    distances = distances.reshape(len(points), count)
    return indices.reshape(len(points), count), np.exp(-np.square(distances) / sigma)


@dataclass(frozen=True, slots=True, eq=False)
class RBFVectorFieldInterpolator:
    """Fitted vector-valued Gaussian basis with a fixed nearest-center stencil.

    fit solves sparse least squares for both components. Evaluation also works
    outside the sample bounds. Changing the nearest-center set can introduce
    a jump, and the least-squares fit can have residuals at observation sites.
    """

    _tree: cKDTree
    _weights: np.ndarray
    neighbors: int
    sigma: float

    @property
    def centers(self) -> np.ndarray:
        return self._tree.data

    @property
    def weights_x(self) -> np.ndarray:
        return self._weights[:, 0]

    @property
    def weights_y(self) -> np.ndarray:
        return self._weights[:, 1]

    @classmethod
    def fit(
        cls,
        sample_points: npt.ArrayLike,
        sample_vectors: npt.ArrayLike,
        *,
        domain: tuple[tuple[float, float], tuple[float, float]] | None = None,
        grid_shape: tuple[int, int] = (10, 10),
        neighbors: int = 5,
        sigma: float = 1.0,
    ) -> RBFVectorFieldInterpolator:
        """Fit exp(-distance**2 / sigma) bases on a (ny, nx) lattice of centers.

        domain contains ((xmin, xmax), (ymin, ymax)) in physical coordinates.
        By default the lattice spans the observations. A zero-span coordinate
        yields a single row or column of centers.
        """
        points = _xy_points(sample_points)
        vectors = _xy_points(sample_vectors)
        if points.ndim != 2 or not len(points) or points.shape != vectors.shape:
            raise ValueError("Provide nonempty sample_points and sample_vectors of shape (n, 2).")
        sigma = _real_scalar(sigma, "sigma")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive and finite.")
        if len(grid_shape) != 2:
            raise ValueError("grid_shape must contain (ny, nx).")
        ny, nx = (_positive_integer(n, "grid_shape entries") for n in grid_shape)
        count = _positive_integer(neighbors, "neighbors")
        bounds = (
            np.column_stack((points.min(axis=0), points.max(axis=0)))
            if domain is None
            else _real_array(domain, "domain")
        )
        if (
            bounds.shape != (2, 2)
            or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 0] > bounds[:, 1])
        ):
            raise ValueError("domain must contain finite ordered x and y bounds.")
        axes = []
        for (lower, upper), size in zip(bounds, (nx, ny)):
            if size == 1 or lower == upper:
                axes.append(np.array([0.5 * lower + 0.5 * upper]))
            else:
                axes.append(np.linspace(lower, upper, size))
        cx, cy = np.meshgrid(*axes)
        centers = np.column_stack((cx.ravel(), cy.ravel()))
        centers.setflags(write=False)
        tree = cKDTree(centers)
        count = min(count, tree.n)
        indices, basis = _neighbors(tree, points, count, sigma)
        indptr = np.arange(0, (len(points) + 1) * count, count)
        design = csr_matrix((basis.ravel(), indices.ravel(), indptr), shape=(len(points), tree.n))
        weights = np.column_stack([lsqr(design, component)[0] for component in vectors.T])
        weights.setflags(write=False)
        return cls(tree, weights, count, sigma)

    def _evaluate_block(self, points: np.ndarray) -> np.ndarray:
        indices, basis = _neighbors(self._tree, points, self.neighbors, self.sigma)
        return np.einsum("ij,ijk->ik", basis, self._weights[indices])

    @property
    def _batch_size(self) -> int:
        # Limit temporary distance, weight, and index arrays for large queries.
        return max(1, 262_144 // self.neighbors)

    def evaluate(self, points: npt.ArrayLike) -> np.ndarray:
        """Evaluate at physical coordinates of shape (..., 2), preserving shape."""
        points = _xy_points(points)
        flat = points.reshape(-1, 2)
        result = np.empty_like(flat)
        for start in range(0, len(flat), self._batch_size):
            batch = slice(start, start + self._batch_size)
            result[batch] = self._evaluate_block(flat[batch])
        return result.reshape(points.shape)

    def sample_grid(self, grid: Grid2D) -> VectorField2D:
        """Evaluate on a target grid using bounded batches of physical points."""
        ny, nx = grid.shape
        result = np.empty((nx * ny, 2))
        for start in range(0, len(result), self._batch_size):
            stop = min(start + self._batch_size, len(result))
            j, i = np.divmod(np.arange(start, stop), nx)
            points = np.column_stack((grid.x[i], grid.y[j]))
            result[start:stop] = self._evaluate_block(points)
        return VectorField2D.from_array(result.reshape(ny, nx, 2), grid=grid)

    def evaluate_grid(self, x_grid: npt.ArrayLike, y_grid: npt.ArrayLike) -> VectorField2D:
        """Sample on 1D x and y axes or two matching rectilinear xy meshgrids."""
        xx = _real_array(x_grid, "x_grid")
        yy = _real_array(y_grid, "y_grid")
        if xx.ndim == yy.ndim == 2 and xx.shape == yy.shape and xx.size:
            if not np.all(xx == xx[0, :]) or not np.all(yy == yy[:, :1]):
                raise ValueError("Coordinate meshgrids must be rectilinear in xy indexing.")
            xx, yy = xx[0, :], yy[:, 0]
        return self.sample_grid(Grid2D(xx, yy))
