"""Fixed-grid margins for k old components that stay distinct and later merge."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, pairwise

import numpy as np

from .records import ProfileRecords


def _heights(values):
    values = tuple(v.item() if isinstance(v, np.generic) else v for v in values)
    if any(
        type(v) not in (int, float, Fraction) or (type(v) is float and not np.isfinite(v))
        for v in values
    ):
        raise ValueError("levels must be finite real heights")
    return values


def _indices(triples):
    if not triples:
        return None
    grid = np.asarray(triples, dtype=int)
    lower, expansion = np.unique(grid[:, :2], axis=0, return_inverse=True)
    return lower[:, 0], lower[:, 1], expansion.reshape(-1), grid[:, 2]


@lru_cache(maxsize=16)
def _grid_indices(size):
    return _indices(list(combinations(range(size), 3)))


@lru_cache(maxsize=16)
def _bank_indices(bank):
    levels = tuple(sorted({x for triple in bank for x in triple}))
    indices = {level: i for i, level in enumerate(levels)}
    return levels, _indices([tuple(indices[x] for x in triple) for triple in bank])


def fork_landscape(records: ProfileRecords, levels, orders=(2, 3, 4)) -> np.ndarray:
    """Return fork margins at all lexicographically ordered triples of levels.

    Columns follow itertools.combinations(levels, 3). Levels must be strictly
    increasing. The height units and witness definition match fork_coordinates.
    """
    levels = _heights(levels)
    if any(a >= b for a, b in pairwise(levels)):
        raise ValueError("levels must be strictly increasing")
    return _evaluate(records, levels, _grid_indices(len(levels)), orders)


def fork_coordinates(records: ProfileRecords, triples, orders=(2, 3, 4)) -> np.ndarray:
    """Evaluate fork margins at the supplied ordered bank of (b,s,t), b<s<t.

    A radius r is witnessed by k leaves born by b-r, still in distinct
    components at s+r, with all leaves in a single component by t-r. Each
    column is the nonnegative supremum over witnesses, zero if none qualify.
    Repeated triples give repeated columns; no unused combinations are evaluated.
    """
    try:
        bank = tuple(_heights(triple) for triple in triples)
    except TypeError as exc:
        raise ValueError("expected an iterable of height triples") from exc
    if any(len(row) != 3 or not row[0] < row[1] < row[2] for row in bank):
        raise ValueError("each coordinate must contain three heights b < s < t")
    levels, indices = _bank_indices(bank)
    return _evaluate(records, levels, indices, orders)


def _evaluate(records, levels, indices, orders):
    orders = tuple(k.item() if isinstance(k, np.generic) else k for k in orders)
    if any(type(k) is not int or k < 2 for k in orders):
        raise ValueError("fork orders must be integers of at least two")
    if indices is None:
        return np.zeros((len(orders), 0))
    # The first stage needs only (b,s). Reuse its result across every t.
    b_index, s_index, expansion, t_index = indices
    output = np.zeros((len(orders), len(t_index)))
    if not orders:
        return output
    children = [[] for _ in records.heights]
    for child, parent in enumerate(records.parents):
        if parent >= 0:
            children[parent].append(child)
    largest = min(max(orders), sum(not child_list for child_list in children))
    active = {}
    floating_grid = all(type(x) is float for x in levels) and all(
        type(h) is float for h in records.heights
    )
    grid = np.asarray(levels) if floating_grid else tuple(map(Fraction, levels))
    for vertex in sorted(range(len(children)), key=records.heights.__getitem__):
        height = records.heights[vertex]
        # Subtract exact integer/rational inputs before converting their differences.
        if floating_grid:
            with np.errstate(over="ignore"):
                diffs = grid - height
        else:
            exact_height = Fraction(height)
            try:
                diffs = np.asarray([float(level - exact_height) for level in grid])
            except OverflowError as exc:
                raise ValueError("level differences must fit a finite floating-point grid") from exc
        if not np.isfinite(diffs).all():
            raise ValueError("level differences must fit a finite floating-point grid")
        if not children[vertex]:
            state = diffs[b_index][None, :]
        else:
            state = active.pop(children[vertex][0])
            separation = -diffs[s_index]
            for child in children[vertex][1:]:
                other = active.pop(child)
                n_left, n_right = len(state), len(other)
                merged = np.full((min(largest, n_left + n_right), len(b_index)), -np.inf)
                # A witness wholly inside one side carries its previous slack.
                merged[:n_left] = state
                np.maximum(merged[:n_right], other, out=merged[:n_right])
                for left_k in range(1, n_left + 1):
                    for right_k in range(1, min(n_right, largest - left_k) + 1):
                        # Every cross-side pair has this vertex as its LCA.
                        joint = np.minimum(state[left_k - 1], other[right_k - 1])
                        np.minimum(joint, separation, out=joint)
                        row = merged[left_k + right_k - 1]
                        np.maximum(row, joint, out=row)
                state = merged
        active[vertex] = state
        merger = diffs[t_index]
        for i, k in enumerate(orders):
            if k <= len(state):
                np.maximum(output[i], np.minimum(state[k - 1, expansion], merger), out=output[i])
    return output
