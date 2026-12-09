"""Sparse infinitesimal Koopman generators on rectilinear sample grids."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse

from .core import VectorField2D, _derivative_stencil


def _derivative(axis, period):
    """Sparse matrix for the same physical derivative used by snapshots."""
    n = len(axis)
    left, right, a, b = _derivative_stencil(axis, period)
    columns = np.r_[left, (left + 1) % n, right, (right + 1) % n]
    result = sparse.csr_matrix(
        (np.r_[-a, a, -b, b], (np.tile(np.arange(n), 4), columns)),
        shape=(n, n),
    )
    result.eliminate_zeros()
    return result


def _smoothing(n, periodic, a, b):
    """Scharr smoothing perpendicular to the derivative, normalized at each wall."""
    i = np.arange(n)
    middle = np.full(n, a, dtype=float)
    side = np.full(n if periodic else n - 1, b, dtype=float)
    left = i if periodic else i[1:]
    right = i if periodic else i[:-1]
    weights = sparse.csr_matrix(
        (
            np.r_[middle, side, side],
            (np.r_[i, left, right], np.r_[i, (left - 1) % n, (right + 1) % n]),
        ),
        shape=(n, n),
    )
    return weights.multiply(1 / np.asarray(weights.sum(axis=1))).tocsr()


def _assemble(vx, vy, spacing, scharr, constraint_indices, constraint_weight):
    if isinstance(vx, VectorField2D):
        if vy is not None or spacing is not None:
            raise ValueError("a VectorField2D already supplies both components and its grid")
        field = vx
    else:
        if vy is None:
            raise ValueError("supply a VectorField2D or both velocity components")
        field = VectorField2D(vx, vy, spacing=(1, 1) if spacing is None else spacing)
    ny, nx = field.shape
    px, py = field.grid.periods
    dx, dy = _derivative(field.grid.x, px), _derivative(field.grid.y, py)
    if scharr is None:
        sx, sy = sparse.eye(nx), sparse.eye(ny)
    else:
        if any(not np.isfinite(w) or w < 0 for w in scharr) or max(scharr) == 0:
            raise ValueError("Scharr weights must be finite, nonnegative and have positive sum")
        # The separable Scharr stencil assumes equally spaced samples on each axis.
        _ = field.grid.spacing
        scale = max(scharr)
        a, b = scharr[0] / scale, scharr[1] / scale
        sx = _smoothing(nx, px is not None, a, b)
        sy = _smoothing(ny, py is not None, a, b)
    x_term = sparse.kron(sy, dx, format="csr").multiply(field.u.reshape(-1, 1))
    y_term = sparse.kron(dy, sx, format="csr").multiply(field.v.reshape(-1, 1))
    matrix = (x_term + y_term).tocsr()
    if len(constraint_indices):
        cols = np.asarray(constraint_indices)
        if cols.ndim != 1 or cols.dtype.kind not in "iu" or np.any((cols < 0) | (cols >= nx * ny)):
            raise ValueError("constraint_indices must be flat vertex indices in the grid")
        if not np.isfinite(constraint_weight):
            raise ValueError("constraint_weight must be finite")
        rows = np.arange(len(cols))
        constraints = sparse.csr_matrix(
            (np.full(len(cols), constraint_weight), (rows, cols)), shape=(len(cols), nx * ny)
        )
        matrix = sparse.vstack((matrix, constraints), format="csr")
    matrix.eliminate_zeros()
    return matrix


def build_koopman_generator(
    vx: VectorField2D | np.ndarray,
    vy: np.ndarray | None = None,
    *,
    spacing: tuple[float, float] | None = None,
    constraint_indices: Sequence[int] = (),
    constraint_weight: float = 1e3,
) -> sparse.csr_matrix:
    """Build u ∂x + v ∂y on row-major samples, optionally appending weighted point rows."""
    return _assemble(vx, vy, spacing, None, constraint_indices, constraint_weight)


def build_koopman_generator_scharr(
    vx: VectorField2D | np.ndarray,
    vy: np.ndarray | None = None,
    *,
    spacing: tuple[float, float] | None = None,
    a: float = 10,
    b: float = 3,
    constraint_indices: Sequence[int] = (),
    constraint_weight: float = 1e3,
) -> sparse.csr_matrix:
    """Build the velocity-weighted Scharr derivative on a uniform grid."""
    return _assemble(vx, vy, spacing, (a, b), constraint_indices, constraint_weight)
