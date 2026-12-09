"""Exact lower-star H0 persistence of a finite, vertex-weighted 1-skeleton.

For a piecewise linear function on a simplicial complex, its sublevel-set
connected components are determined by the lower-star filtration of the
1-skeleton. This module computes that invariant only; it does not construct a
Reeb graph, a COT representation, or a distance between flows.

All vertices at the same height enter simultaneously. Merge events describe
the preexisting components joined by the *whole* level, rather than a binary
resolution chosen by an edge or vertex traversal order. Input values are
converted to finite Python floats without symbolic perturbation.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from numbers import Integral, Real


@dataclass(frozen=True)
class PersistencePair:
    """A positive-length finite H0 interval [birth, death).

    ``birth_vertex`` is the smallest-index vertex representing the component's
    birth plateau. ``death_vertex`` marks the merge group: it is the smallest
    index among vertices newly entering that connected group at ``death``.
    It need not be a unique critical vertex or adjacent to every dying branch.
    """

    birth: float
    death: float
    birth_vertex: int
    death_vertex: int

    @property
    def persistence(self) -> float:
        return self.death - self.birth


@dataclass(frozen=True)
class MergeEvent:
    """A simultaneous merge of at least two positive-age components.

    Child identifiers are birth vertices of components present strictly below
    ``height``; they are sorted by vertex index and include the survivor.
    A new zero-lifetime component does not become a child. The representative
    vertex follows the same convention as ``PersistencePair.death_vertex``.
    """

    height: float
    surviving_birth_vertex: int
    child_birth_vertices: tuple[int, ...]
    representative_vertex: int


@dataclass(frozen=True)
class H0Result:
    """Persistence and merge-event data, with deterministic tuple ordering.

    Finite intervals are ordered by (death, birth, birth vertex, death vertex).
    Essential births are ordered by (birth, birth vertex); the parallel
    ``essential_birth_vertices`` tuple identifies their representatives.
    Events are ordered by (height, representative vertex, child identifiers).
    """

    finite_pairs: tuple[PersistencePair, ...]
    essential_births: tuple[float, ...]
    merge_events: tuple[MergeEvent, ...]
    essential_birth_vertices: tuple[int, ...]


def lower_star_h0(
    values: Sequence[float], edges: Iterable[tuple[int, int]]
) -> H0Result:
    """Compute H0 persistence, retaining simultaneous multiway merge events.

    Edges are undirected. Repeated and reversed edges are harmless. Endpoints
    must be integer indices in ``range(len(values))``; self-loops are rejected.
    Values must be finite real numbers (booleans and strings are rejected).
    Empty input and disconnected graphs are supported.

    The elder rule compares (birth height, birth vertex index). It determines
    interval representatives without resolving an equal-height event into an
    arbitrary sequence of binary merges. Only positive-length finite bars are
    returned. Time is O(n log n + m alpha(n)) and storage O(n + m), where m is
    the number of distinct edges (excluding validation of repeated input).
    """
    heights = _finite_heights(values)
    count = len(heights)
    neighbors = _neighbors_from_edges(count, _unique_edges(count, edges))
    return _lower_star_sweep(heights, neighbors)


def _finite_heights(values: Sequence[float]) -> list[float]:
    heights: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"values[{index}] must be a real number")
        try:
            height = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"values[{index}] must be finite as a float") from exc
        if not isfinite(height):
            raise ValueError(f"values[{index}] must be finite")
        heights.append(height)

    return heights


def _unique_edges(count: int, edges: Iterable[tuple[int, int]]) -> Iterable[tuple[int, int]]:
    """Validate an arbitrary user graph and yield each undirected edge once."""
    seen_edges: set[tuple[int, int]] = set()
    for index, edge in enumerate(edges):
        try:
            endpoints = tuple(edge)
        except TypeError as exc:
            raise TypeError(f"edges[{index}] must contain two vertex indices") from exc
        if len(endpoints) != 2:
            raise ValueError(f"edges[{index}] must contain exactly two indices")
        left, right = endpoints
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in endpoints):
            raise TypeError(f"edges[{index}] endpoints must be integers")
        left, right = int(left), int(right)
        if not (0 <= left < count and 0 <= right < count):
            raise ValueError(f"edges[{index}] endpoint outside vertex range")
        if left == right:
            raise ValueError(f"edges[{index}] is a self-loop")
        canonical = (min(left, right), max(left, right))
        if canonical not in seen_edges:
            seen_edges.add(canonical)
            yield left, right


def _neighbors_from_edges(count: int, edges: Iterable[tuple[int, int]]) -> tuple[tuple[int, ...], ...]:
    """Build read-only neighbor rows from a stream of unique, valid edges."""
    adjacency: list[list[int]] = [[] for _ in range(count)]
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    return tuple(map(tuple, adjacency))


def _lower_star_sweep(heights: list[float], adjacency: tuple[tuple[int, ...], ...]) -> H0Result:
    """Sweep one validated frame. All mutable state belongs to this call."""
    count = len(heights)
    parent = [-1] * count
    size = [1] * count
    elder = list(range(count))

    def find(vertex: int) -> int:
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    def elder_key(vertex: int) -> tuple[float, int]:
        return heights[vertex], vertex

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left == right:
            return
        if size[left] < size[right]:
            left, right = right, left
        parent[right] = left
        size[left] += size[right]
        elder[left] = min(elder[left], elder[right], key=elder_key)

    finite_pairs: list[PersistencePair] = []
    merge_events: list[MergeEvent] = []
    ordered_vertices = sorted(range(count), key=elder_key)

    for height, at_height in groupby(ordered_vertices, key=heights.__getitem__):
        entering = list(at_height)

        # Snapshot strict-sublevel components before activating any vertices.
        # Separate plateau patches can still join through one such component.
        predecessors: dict[int, int] = {}
        for vertex in entering:
            for neighbor in adjacency[vertex]:
                if parent[neighbor] != -1:
                    root = find(neighbor)
                    predecessors[root] = elder[root]

        for vertex in entering:
            parent[vertex] = vertex
        for vertex in entering:
            for neighbor in adjacency[vertex]:
                if parent[neighbor] != -1:
                    union(vertex, neighbor)

        representatives: dict[int, int] = {}
        for vertex in entering:
            root = find(vertex)
            representatives[root] = min(representatives.get(root, vertex), vertex)

        children: dict[int, list[int]] = defaultdict(list)
        for old_root, birth_vertex in predecessors.items():
            children[find(old_root)].append(birth_vertex)

        for root, birth_vertices in children.items():
            if len(birth_vertices) < 2:
                continue
            survivor = elder[root]
            representative = representatives[root]
            merge_events.append(
                MergeEvent(height, survivor, tuple(sorted(birth_vertices)), representative)
            )
            for birth_vertex in birth_vertices:
                if birth_vertex != survivor:
                    finite_pairs.append(
                        PersistencePair(heights[birth_vertex], height, birth_vertex, representative)
                    )

    essential_vertices = sorted(
        (elder[vertex] for vertex in range(count) if parent[vertex] == vertex),
        key=elder_key,
    )
    return H0Result(
        finite_pairs=tuple(sorted(
            finite_pairs,
            key=lambda pair: (pair.death, pair.birth, pair.birth_vertex, pair.death_vertex),
        )),
        essential_births=tuple(heights[vertex] for vertex in essential_vertices),
        merge_events=tuple(sorted(
            merge_events,
            key=lambda event: (event.height, event.representative_vertex, event.child_birth_vertices),
        )),
        essential_birth_vertices=tuple(essential_vertices),
    )
