"""Persistence-guided pruning of upper- and lower-boundary merge trees."""

from dataclasses import dataclass
from fractions import Fraction

from .branch_display import decompose_branches
from .disk_pcot import DiskPCOT
from .orbit_tree import OrbitTree, Scalar, exact_height


@dataclass(frozen=True)
class RemovedBranch:
    """Source vertices from the center to its attachment, in traversal order."""

    vertices: tuple[int, ...]
    persistence: Fraction


@dataclass(frozen=True)
class DiskSimplification:
    tree: DiskPCOT
    source_vertices: tuple[int, ...]
    source_bands: tuple[int, ...]
    removed: tuple[RemovedBranch, ...]


def simplify_disk(tree: DiskPCOT, max_persistence: Scalar) -> DiskSimplification:
    """Remove complete finite elder branches of lifetime <= max_persistence.

    For a marked upper cap use sublevel H0. For a lower cap use superlevel
    H0, computing the same decomposition on -H. Lifetimes and thresholds
    are exact, in the original energy units. The essential branch and all
    original vertices on retained branches (including subdivisions) survive.
    Equal center births and mixed split/merge carriers are unsupported.
    """
    if not isinstance(tree, DiskPCOT):
        raise TypeError("expected DiskPCOT")
    limit = exact_height(max_persistence)
    if limit < 0:
        raise ValueError("persistence threshold must be nonnegative")
    neighbor, _ = tree.neighbors[tree.boundary][0]
    upper_cap = tree.heights[neighbor] < tree.heights[tree.boundary]
    levels = tree.heights if upper_cap else tuple(-h for h in tree.heights)
    edges = tree.edges if upper_cap else tuple((b, a) for a, b in tree.edges)
    # Each interior point must have a unique direction toward the cap.
    outgoing = [0] * len(levels)
    for low, _ in edges:
        outgoing[low] += 1
    if any(n != 1 for v, n in enumerate(outgoing) if v != tree.boundary):
        raise ValueError("persistence pruning requires a merge tree rooted at the marked boundary")
    display = decompose_branches(OrbitTree(levels, edges, tree.boundary, tree.orientation))
    removed = []
    discarded_edges = set()
    for branch in display.branches:
        lifetime = branch.lifetime
        if lifetime is not None and lifetime <= limit:
            removed.append(RemovedBranch(branch.source_vertices, lifetime))
            discarded_edges.update(branch.source_edges)
    if not removed:
        return DiskSimplification(tree, tuple(range(len(levels))), tuple(range(len(edges))), ())
    # Every surviving nonessential branch attaches to a longer one, so their
    # union is a connected marked subtree irrespective of cancellation order.
    bands = tuple(i for i, edge in enumerate(edges) if edge not in discarded_edges)
    vertices = tuple(sorted({v for i in bands for v in tree.edges[i]}))
    index = {v: i for i, v in enumerate(vertices)}
    simplified = DiskPCOT(
        tuple(tree.heights[v] for v in vertices),
        tuple((index[tree.edges[i][0]], index[tree.edges[i][1]]) for i in bands),
        index[tree.boundary], tree.orientation,
    )
    return DiskSimplification(simplified, vertices, bands, tuple(removed))
