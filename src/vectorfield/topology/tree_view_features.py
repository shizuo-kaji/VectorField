"""Views of a known merge tree, without field samples or stored COT words.

The exact cophenetic matrix retains pairwise merge heights and leaf births.
Its display order is canonical only for distinct leaf births.  Sorting can
change under perturbations; this is not a stable matrix feature theorem.

The Gaussian image is an ordinary finite H0 diagram summary.  It discards
attachments.  Fixed parameters and cell-integrated Gaussians follow the
persistence-image construction; this module makes no complete PCOT claim.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction

from .orbit_tree import OrbitTree


def leaf_order(tree: OrbitTree) -> tuple[int, ...]:
    """DFS leaves, ordering siblings by their minimum descendant birth.

    Tied leaf births are rejected instead of silently ordering by vertex ID.
    The algorithm is iterative, including for a deep comb tree.
    """
    children = tree.children
    leaves = [v for v, lower in enumerate(children) if not lower]
    if len({tree.heights[v] for v in leaves}) != len(leaves):
        raise ValueError("canonical display order requires distinct leaf births")
    minimum = {}
    for v in sorted(range(len(tree.heights)), key=tree.heights.__getitem__):
        minimum[v] = min((minimum[c] for c in children[v]), default=tree.heights[v])
    ordered = []
    pending = [tree.boundary]
    while pending:
        v = pending.pop()
        if not children[v]:
            ordered.append(v)
        else:
            pending.extend(sorted(children[v], key=minimum.__getitem__, reverse=True))
    return tuple(ordered)


def cophenetic_matrix(
    tree: OrbitTree,
) -> tuple[tuple[int, ...], tuple[tuple[Fraction, ...], ...]]:
    """Return leaves and exact LCA heights, with births on the diagonal.

    The N-by-N output costs quadratic space.  Values are assigned at each
    merge to pairs in different child subtrees; unary subdivisions do not
    affect the matrix.  This routine does not compute a cross-tree matching.
    """
    order = leaf_order(tree)
    index = {v: i for i, v in enumerate(order)}
    values = [[Fraction(0) for _ in order] for _ in order]
    children = tree.children
    descendants = {}
    for v in sorted(range(len(tree.heights)), key=tree.heights.__getitem__):
        if not children[v]:
            i = index[v]
            values[i][i] = tree.heights[v]
            descendants[v] = [i]
            continue
        accumulated = []
        for c in children[v]:
            current = descendants.pop(c)
            for i in accumulated:
                for j in current:
                    values[i][j] = values[j][i] = tree.heights[v]
            accumulated.extend(current)
        descendants[v] = accumulated
    return order, tuple(tuple(row) for row in values)


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a finite real number")  # noqa: TRY004
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def persistence_image(
    pairs: Iterable[tuple[float, float]],
    *,
    bounds: tuple[float, float, float, float],
    resolution: int = 32,
    sigma: float = 0.1,
    weight_scale: float = 1,
) -> list[list[float]]:
    """Integrate weighted Gaussian mass over a fixed birth/lifetime grid.

    ``bounds=(xmin,xmax,ymin,ymax)`` with lifetime on y.  Output rows and
    columns both increase in their coordinate.  Each pair uses weight
    ``min((death-birth)/weight_scale, 1)`` and a normalized isotropic Gaussian
    with standard deviation ``sigma``.  Essential bars must be excluded;
    zero-length pairs contribute zero.  Out-of-range Gaussian mass is not
    renormalized, and no data-dependent bounds or bandwidth are selected.
    """
    if type(resolution) is not int or resolution < 1:
        raise ValueError("resolution must be a positive integer")
    sigma = _finite(sigma, "sigma")
    weight_scale = _finite(weight_scale, "weight_scale")
    if sigma <= 0 or weight_scale <= 0:
        raise ValueError("sigma and weight_scale must be positive")
    try:
        if len(bounds) != 4:
            raise ValueError("bounds must have four finite entries")
        xmin, xmax, ymin, ymax = (_finite(x, "bound") for x in bounds)
    except TypeError as error:
        raise ValueError("bounds must have four finite entries") from error
    if not xmin < xmax or not ymin < ymax:
        raise ValueError("bounds must be strictly increasing on each axis")
    dx, dy = (xmax - xmin) / resolution, (ymax - ymin) / resolution
    if not math.isfinite(dx) or not math.isfinite(dy) or dx <= 0 or dy <= 0:
        raise ValueError("grid step must be finite and positive")
    xs = [xmin + dx * i for i in range(resolution + 1)]
    ys = [ymin + dy * i for i in range(resolution + 1)]
    result = [[0.0 for _ in range(resolution)] for _ in range(resolution)]
    denominator = math.sqrt(2) * sigma
    if not math.isfinite(denominator):
        raise ValueError("sigma is too large for finite Gaussian evaluation")

    def masses(edges, center):
        cdf = [math.erf((edge - center) / denominator) for edge in edges]
        return [(cdf[i + 1] - cdf[i]) / 2 for i in range(resolution)]

    for pair in pairs:
        try:
            birth, death = pair
        except (TypeError, ValueError) as error:
            raise ValueError("every pair must have a finite birth and death") from error
        birth, death = _finite(birth, "birth"), _finite(death, "death")
        lifetime = death - birth
        if not math.isfinite(lifetime) or lifetime < 0:
            raise ValueError("death minus birth must be finite and nonnegative")
        if lifetime == 0:
            continue
        weight = min(lifetime / weight_scale, 1.0)
        mx, my = masses(xs, birth), masses(ys, lifetime)
        for y, y_mass in enumerate(my):
            for x, x_mass in enumerate(mx):
                result[y][x] += weight * y_mass * x_mass
    return result
