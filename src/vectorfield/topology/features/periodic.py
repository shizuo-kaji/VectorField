"""Zero-dimensional sublevel records on a doubly periodic four-neighbor grid."""

from functools import lru_cache

import numpy as np

from .records import ProfileRecords, sublevel_records


@lru_cache(maxsize=12)
def _torus_neighbors(rows: int, columns: int) -> tuple[tuple[int, ...], ...]:
    """Undirected axial adjacency for row-major vertex indices, including seams."""
    result = []
    for row in range(rows):
        for column in range(columns):
            site = row * columns + column
            neighbors = (
                ((row - 1) % rows) * columns + column,
                ((row + 1) % rows) * columns + column,
                row * columns + (column - 1) % columns,
                row * columns + (column + 1) % columns,
            )
            # A singleton or two-site axis can identify neighbors or create self-loops.
            result.append(tuple(i for i in dict.fromkeys(neighbors) if i != site))
    return tuple(result)


def periodic_records(array2d) -> ProfileRecords:
    """Extract observed-height merge events of components on the torus grid.

    At threshold h, retain sites with value <= h and axial edges with both
    endpoints present. Updates at a common height form a simultaneous event.
    The records track connected components and their surviving birth heights.
    Cycles, winding directions and level-fiber separatrices are outside this
    representation. For upper excursion sets pass the negated field.
    """
    field = np.asarray(array2d)
    if field.ndim != 2 or not field.size:
        raise ValueError("a nonempty two-dimensional grid is required")
    if field.dtype.kind not in "iuf" or not np.isfinite(field).all():
        raise ValueError("expected a finite real-valued numeric grid")
    return sublevel_records(field.ravel(order="C"), _torus_neighbors(*field.shape))
