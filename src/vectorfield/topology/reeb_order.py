"""Literal finite reference implementation of Uda's discrete Reeb ordering.

Source: Tomoki Uda, "Stability of Reeb Ordering by Interleaving Distance",
Definition 3, https://jxiv.jst.go.jp/index.php/jxiv/preprint/download/519/1600/1418

For a connected undirected graph with vertex values f, the two relations are

    x <=_- y iff x and y are connected in the vertices with f <= f(y),
    x <=_+ y iff x and y are connected in the vertices with f >= f(x).

Their intersection is a quasi-order.  Quotienting by mutual comparability
gives the finite poset returned here.  This is not monotone-path reachability
and not merely contraction of equal-valued edges: different sublevel and
superlevel paths may identify equal-height vertices without a constant-height
path between them.  That distinction is part of the cited discrete definition.

Only samples and the supplied adjacency are used.  There is no interpolation,
triangulation, synthetic vertex, jitter, tolerance, or inferred saddle value.
Consequently the result depends explicitly on that adjacency.  It is a finite
Reeb poset, not a certificate of the original continuous Reeb graph or a full
COT representation.  No interleaving metric or stability theorem is implemented
here.  In particular, a tree-shaped Hasse graph alone does not certify those
claims or recover the topology between sample locations.

Integers and fractions.Fraction retain exact comparisons and original values.
Finite built-in floats are compared as represented, without any tolerance;
no claim about the exact real numbers underlying measured floats is made.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

Scalar = int | float | Fraction


@dataclass(frozen=True)
class FiniteReebPoset:
    """A deterministic finite quotient and its complete order relation.

    Classes are sorted by their smallest original vertex; members are sorted.
    ``heights`` keeps the input value of each class's first member, without
    conversion.  Every other member has an equal value.  ``class_of[v]`` is
    the class index of original vertex v.  Order and quasi-order pairs include
    reflexive pairs.  Covers point from lower to higher classes and omit
    reflexive/transitive edges.  All relation tuples are lexicographically
    ordered.  ``cover_graph_is_tree`` refers only to the connected, undirected
    graph underlying these finite covers, including the one-vertex tree.
    """

    classes: tuple[tuple[int, ...], ...]
    heights: tuple[Scalar, ...]
    class_of: tuple[int, ...]
    order_pairs: tuple[tuple[int, int], ...]
    cover_relations: tuple[tuple[int, int], ...]
    quasiorder_pairs: tuple[tuple[int, int], ...]
    cover_graph_is_tree: bool


def _valid_vertex(vertex: int, size: int) -> bool:
    return type(vertex) is int and 0 <= vertex < size


def _validated_input(
    values: Sequence[Scalar],
    edges: Iterable[tuple[int, int]],
    max_vertices: int,
) -> tuple[tuple[Scalar, ...], tuple[frozenset[int], ...]]:
    if type(max_vertices) is not int or max_vertices < 1:
        raise ValueError("max_vertices must be a positive integer")
    heights = tuple(values)
    if not heights:
        raise ValueError("the input graph must be nonempty")
    if len(heights) > max_vertices:
        raise ValueError(f"reference implementation supports at most {max_vertices} vertices")
    for value in heights:
        if type(value) not in (int, float, Fraction):
            raise ValueError("values must be built-in int, finite float, or Fraction; bool is not supported")
        if type(value) is float and not isfinite(value):
            raise ValueError("float values must be finite")
    neighbors: list[set[int]] = [set() for _ in heights]
    for edge in edges:
        try:
            left, right = edge
        except (TypeError, ValueError) as exc:
            raise ValueError("each edge must contain two vertex indices") from exc
        if not _valid_vertex(left, len(heights)) or not _valid_vertex(right, len(heights)):
            raise ValueError("edge endpoints must be valid integer vertex indices")
        if left == right:
            raise ValueError("self-loops are not supported")
        neighbors[left].add(right)
        neighbors[right].add(left)
    adjacency = tuple(frozenset(adjacent) for adjacent in neighbors)
    components = _component_labels(adjacency, (True,) * len(heights))
    if len(set(components)) != 1:
        raise ValueError("Definition 3 requires a connected input graph")
    return heights, adjacency


def _component_labels(
    neighbors: tuple[frozenset[int], ...], active: tuple[bool, ...]
) -> tuple[int, ...]:
    """Label induced graph components, leaving excluded vertices at -1."""
    labels = [-1] * len(neighbors)
    component = 0
    for start in range(len(neighbors)):
        if not active[start] or labels[start] != -1:
            continue
        labels[start] = component
        pending = [start]
        while pending:
            vertex = pending.pop()
            for neighbor in neighbors[vertex]:
                if active[neighbor] and labels[neighbor] == -1:
                    labels[neighbor] = component
                    pending.append(neighbor)
        component += 1
    return tuple(labels)


def _cover_graph_is_tree(size: int, covers: tuple[tuple[int, int], ...]) -> bool:
    if size < 1 or len(covers) != size - 1:
        return False
    neighbors: list[set[int]] = [set() for _ in range(size)]
    for left, right in covers:
        neighbors[left].add(right)
        neighbors[right].add(left)
    seen = {0}
    pending = [0]
    while pending:
        for neighbor in neighbors[pending.pop()]:
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    return len(seen) == size


def discrete_reeb_poset(
    values: Sequence[Scalar],
    edges: Iterable[tuple[int, int]],
    max_vertices: int = 128,
) -> FiniteReebPoset:
    """Compute Definition 3 on a connected finite graph without interpolation.

    Vertices are indexed 0 through len(values)-1.  Edges are undirected;
    duplicate/reversed edges are accepted.  A single isolated vertex is a
    connected graph, while empty or disconnected inputs are rejected.

    This transparent reference algorithm computes both threshold component
    tables, the complete quasi-order, its quotient, and a transitive reduction.
    For n vertices and m undirected edges it takes O(n(n+m) + n^3) elementary
    operations and O(n^2 + m) storage.  These bounds treat numeric comparisons
    as unit cost; large-integer/Fraction bit complexity depends on input size.
    ``max_vertices`` is an explicit guard, which callers may deliberately raise.
    """
    heights, neighbors = _validated_input(values, edges, max_vertices)
    size = len(heights)
    sublevel = tuple(
        _component_labels(neighbors, tuple(height <= threshold for height in heights))
        for threshold in heights
    )
    superlevel = tuple(
        _component_labels(neighbors, tuple(height >= threshold for height in heights))
        for threshold in heights
    )
    quasiorder = tuple(
        tuple(
            sublevel[right][left] == sublevel[right][right]
            and superlevel[left][left] == superlevel[left][right]
            for right in range(size)
        )
        for left in range(size)
    )
    quasiorder_pairs = tuple(
        (left, right)
        for left in range(size)
        for right in range(size)
        if quasiorder[left][right]
    )

    classes: list[tuple[int, ...]] = []
    class_of = [-1] * size
    for vertex in range(size):
        if class_of[vertex] != -1:
            continue
        members = tuple(
            other for other in range(size)
            if quasiorder[vertex][other] and quasiorder[other][vertex]
        )
        index = len(classes)
        for other in members:
            class_of[other] = index
        classes.append(members)

    quotient_order = {(class_of[left], class_of[right]) for left, right in quasiorder_pairs}
    order_pairs = tuple(sorted(quotient_order))
    covers = tuple(
        (left, right)
        for left, right in order_pairs
        if left != right and not any(
            middle != left and middle != right
            and (left, middle) in quotient_order and (middle, right) in quotient_order
            for middle in range(len(classes))
        )
    )
    return FiniteReebPoset(
        classes=tuple(classes),
        heights=tuple(heights[members[0]] for members in classes),
        class_of=tuple(class_of),
        order_pairs=order_pairs,
        cover_relations=covers,
        quasiorder_pairs=quasiorder_pairs,
        cover_graph_is_tree=_cover_graph_is_tree(len(classes), covers),
    )
