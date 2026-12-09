"""Directed neighbor projections of a snapshot on its physical grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .core import VectorField2D, _real_scalar


@dataclass(frozen=True, slots=True)
class ProjectedFlowGraph:
    """CSR rates, strongly connected component labels on the grid and their sizes."""

    rates: csr_matrix
    labels: np.ndarray
    sizes: np.ndarray

    @property
    def cyclic(self) -> np.ndarray:
        """Grid vertices lying on a directed cycle (there are no self-edges)."""
        return self.sizes[self.labels] > 1


def _step(axis, period, offset):
    src = np.arange(len(axis))
    dest = src + offset
    if period is None:
        keep = (dest >= 0) & (dest < len(axis))
        src, dest = src[keep], dest[keep]
        return src, dest, axis[dest] - axis[src]
    wrapped = dest % len(axis)
    delta = (axis[wrapped] - axis[src]) + (dest // len(axis)) * period
    return src, wrapped, delta


def projected_flow_graph(
    field: VectorField2D,
    *,
    adjacency: str = "axial",
    min_rate: float = 0.0,
    min_alignment: float = 0.0,
) -> ProjectedFlowGraph:
    """Project velocity onto four/eight grid neighbors and find directed SCCs.

    For physical neighbor displacement d keep an edge when v·d/|d|² > min_rate
    and cos(v,d) >= min_alignment. The rate is in inverse time. Missing neighbors
    at cropped/wall edges are omitted and periodic offsets cross the seam.
    Vertices use the field's flat C-order (y, x) indices.
    """
    if adjacency not in ("axial", "eight"):
        raise ValueError("adjacency must be 'axial' or 'eight'")
    min_rate = _real_scalar(min_rate, "min_rate")
    min_alignment = _real_scalar(min_alignment, "min_alignment")
    if not np.isfinite(min_rate) or min_rate < 0 or not 0 <= min_alignment <= 1:
        raise ValueError("min_rate must be finite and nonnegative, and min_alignment in [0, 1]")

    grid = field.grid
    ny, nx = field.shape
    offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if adjacency == "eight":
        offsets += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    rows, columns, rates = [], [], []
    # Binary rescaling preserves exactly orthogonal inputs. Normalizing each
    # displacement to a unit vector first can introduce spurious positive edges.
    _, velocity_exp = np.frexp(np.maximum(np.abs(field.u), np.abs(field.v)))
    scaled_u = np.ldexp(field.u, -velocity_exp)
    scaled_v = np.ldexp(field.v, -velocity_exp)
    for di, dj in offsets:
        i, ni, dx = _step(grid.x, grid.periods[0], di)
        j, nj, dy = _step(grid.y, grid.periods[1], dj)
        dx, dy = dx[None, :], dy[:, None]
        _, distance_exp = np.frexp(np.maximum(np.abs(dx), np.abs(dy)))
        dx, dy = np.ldexp(dx, -distance_exp), np.ldexp(dy, -distance_exp)
        vertices = np.ix_(j, i)
        u, v = scaled_u[vertices], scaled_v[vertices]
        dot = u * dx + v * dy
        norm2 = dx * dx + dy * dy
        with np.errstate(over="ignore"):
            rate = np.ldexp(dot / norm2, velocity_exp[vertices] - distance_exp)
        keep = rate > min_rate
        if min_alignment:
            # Allow the last few ulps of the dot product at a collinear tie.
            bound = np.hypot(u, v) * np.sqrt(norm2) * min_alignment
            keep &= dot >= bound * (1 - 4 * np.finfo(float).eps)
        if np.any(keep & ~np.isfinite(rate)):
            raise ValueError("a neighbor rate exceeds the representable range")
        y, x = np.nonzero(keep)
        rows.append(j[y] * nx + i[x])
        columns.append(nj[y] * nx + ni[x])
        rates.append(rate[y, x])
    graph = csr_matrix(
        (np.concatenate(rates), (np.concatenate(rows), np.concatenate(columns))),
        shape=(ny * nx, ny * nx),
    )
    count, labels = connected_components(graph, directed=True, connection="strong")
    return ProjectedFlowGraph(graph, labels.reshape(ny, nx), np.bincount(labels, minlength=count))
