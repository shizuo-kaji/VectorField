"""Exact, symbol-free height trees for the analytic disk multiwell examples.

The supported geometric source is a known H(x,y)=V(x)+y*y on the closed disk
{H <= cap}, with a regular outer boundary above all critical values.  This is
an adapter for an already established analytic orbit hierarchy, not a Reeb
extractor, an interpolation rule, or a certificate for an arbitrary flow.

Only heights, incidence, the physical boundary vertex, and a global orientation
convention are stored.  The optional decoder returns a *rooted interior COT
subword* in the sigma-/b-- family (or sigma+/b++ after reversal).  It does not
produce a formal boundary-root word or classify general Hamiltonian flows.
Nonbinary components are retained by the codec but rejected by that decoder.
No metric, stability theorem, or information about a critical fiber's internal
separatrices is supplied by this tree representation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .examples.analytic import VisualExample


Scalar = int | Fraction
_SCHEMA = "orbit-tree-v1"


def exact_height(value: Scalar) -> Fraction:
    if type(value) not in (int, Fraction):
        raise ValueError("heights must be exact int or Fraction values; no float or bool")
    return Fraction(value)


def read_height_strings(encoded_heights: list) -> tuple[Fraction, ...]:
    """Read the canonical JSON representation shared by exact disk carriers."""
    if type(encoded_heights) is not list:
        raise ValueError("serialized heights must be a list")
    heights = []
    for encoded in encoded_heights:
        if type(encoded) is not str:
            raise ValueError("serialized heights must be canonical rational strings")
        try:
            value = Fraction(encoded)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("invalid rational height") from exc
        if str(value) != encoded:
            raise ValueError("serialized heights must be canonical rational strings")
        heights.append(value)
    return tuple(heights)


@dataclass(frozen=True)
class OrbitTree:
    """A finite merge tree with one marked, regular, upper boundary leaf.

    Vertex IDs are positions in ``heights``; their order has no geometric
    meaning.  Edges point strictly from lower to higher height.  Every vertex
    other than ``boundary`` has one outgoing edge, so it has a unique path to
    the boundary.  Incoming degree may be zero, one, two, or larger: regular
    subdivisions and unresolved simultaneous merges remain in the data.

    ``orientation=1`` fixes X_H=(H_y,-H_x) in the standard oriented plane;
    its multiwell centers rotate clockwise.  ``orientation=-1`` reverses the
    flow while leaving the Hamiltonian heights and edges unchanged.  It is
    metadata, not information inferred from an abstract unoriented tree.
    """

    heights: tuple[Scalar, ...]
    edges: tuple[tuple[int, int], ...]
    boundary: int
    orientation: int = 1

    def __post_init__(self) -> None:
        try:
            heights = tuple(exact_height(value) for value in self.heights)
            edges = tuple(tuple(edge) for edge in self.edges)
        except TypeError as exc:
            raise ValueError("heights and edges must be finite iterable collections") from exc
        object.__setattr__(self, "heights", heights)
        object.__setattr__(self, "edges", edges)
        self.validate()
        object.__setattr__(self, "edges", tuple(sorted(edges)))

    def validate(self) -> None:
        """Check the finite tree conditions, not an underlying flow's regularity."""
        size = len(self.heights)
        if size < 2:
            raise ValueError("a disk orbit tree needs an interior vertex and a boundary")
        if any(type(height) is not Fraction for height in self.heights):
            raise ValueError("stored heights must be exact Fractions")
        if type(self.boundary) is not int or not 0 <= self.boundary < size:
            raise ValueError("boundary must be a valid integer vertex index")
        if type(self.orientation) is not int or self.orientation not in (-1, 1):
            raise ValueError("orientation must be +1 or -1")
        if any(self.heights[v] >= self.heights[self.boundary]
               for v in range(size) if v != self.boundary):
            raise ValueError("the physical boundary must be the unique highest vertex")

        children = [[] for _ in self.heights]
        outgoing = [0] * size
        neighbors = [set() for _ in self.heights]
        seen = set()
        for edge in self.edges:
            if len(edge) != 2:
                raise ValueError("every edge must contain two vertex indices")
            lower, upper = edge
            if any(type(v) is not int or not 0 <= v < size for v in edge):
                raise ValueError("edge endpoints must be valid integer vertex indices")
            if edge in seen:
                raise ValueError("duplicate edges are not allowed")
            seen.add(edge)
            if self.heights[lower] >= self.heights[upper]:
                raise ValueError("edges must point strictly from lower to higher height")
            children[upper].append(lower)
            outgoing[lower] += 1
            neighbors[lower].add(upper)
            neighbors[upper].add(lower)
        if len(self.edges) != size - 1:
            raise ValueError("the underlying graph must be a tree")
        reached, pending = set(), [self.boundary]
        while pending:
            vertex = pending.pop()
            if vertex not in reached:
                reached.add(vertex)
                pending.extend(neighbors[vertex] - reached)
        if len(reached) != size:
            raise ValueError("the underlying tree must be connected")
        if outgoing[self.boundary] or len(children[self.boundary]) != 1:
            raise ValueError("the regular physical boundary must be an upper leaf")
        if any(outgoing[v] != 1 for v in range(size) if v != self.boundary):
            raise ValueError("every interior vertex must have one outgoing edge")

    @property
    def children(self) -> tuple[tuple[int, ...], ...]:
        """Lower neighbors, computed solely from incidence; IDs only order storage."""
        result = [[] for _ in self.heights]
        for lower, upper in self.edges:
            result[upper].append(lower)
        return tuple(tuple(sorted(child_ids)) for child_ids in result)

    def decode_interior_word(self) -> str:
        """Decode the restricted rooted interior subword, without a boundary root.

        On the known analytic multiwell source, a minimum gives ``sigma_-``
        and a binary merge gives ``b--{...,...}`` for orientation=1.  The sign
        is reversed for orientation=-1.  Equal-sign binary children can be
        exchanged, so sorting their complete words gives an ID-independent
        spelling.  Heights are not part of this qualitative word.

        A unary regular vertex contributes no symbol, but is never deleted
        from this object or its serialization.  Three or more incoming bands
        are not interpreted as a single stable saddle.  In particular the
        analytic ``triple_equal`` example raises ValueError here.
        """
        children = self.children
        sign = "-" if self.orientation == 1 else "+"
        words: dict[int, str] = {}
        for vertex in sorted(range(len(self.heights)), key=self.heights.__getitem__):
            if vertex == self.boundary:
                continue
            child_words = sorted(words[child] for child in children[vertex])
            if not child_words:
                words[vertex] = f"sigma_{sign}"
            elif len(child_words) == 1:
                words[vertex] = child_words[0]
            elif len(child_words) == 2:
                words[vertex] = f"b{sign}{sign}" + "{" + ",".join(child_words) + "}"
            else:
                raise ValueError(
                    f"nonbinary component at vertex {vertex}: "
                    f"{len(child_words)} incoming bands; no stable interior word"
                )
        return words[children[self.boundary][0]]

    def relabel(self, old_to_new: Iterable[int]) -> OrbitTree:
        """Return the same marked height tree with permuted integer vertex IDs."""
        try:
            permutation = tuple(old_to_new)
        except TypeError as exc:
            raise ValueError("relabeling must be a permutation of vertex indices") from exc
        size = len(self.heights)
        if (len(permutation) != size or any(type(v) is not int for v in permutation)
                or set(permutation) != set(range(size))):
            raise ValueError("relabeling must be a permutation of vertex indices")
        heights = [Fraction(0)] * size
        for old, new in enumerate(permutation):
            heights[new] = self.heights[old]
        return OrbitTree(
            tuple(heights), tuple((permutation[a], permutation[b]) for a, b in self.edges),
            permutation[self.boundary], self.orientation,
        )

    def to_dict(self) -> dict:
        """JSON-ready lossless data, with canonical rational strings and no COT labels."""
        return {
            "schema": _SCHEMA,
            "heights": [str(height) for height in self.heights],
            "edges": [list(edge) for edge in self.edges],
            "boundary": self.boundary,
            "orientation": self.orientation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> OrbitTree:
        """Read this version's exact payload; reject inexact numbers and extra fields."""
        keys = {"schema", "heights", "edges", "boundary", "orientation"}
        if type(data) is not dict or set(data) != keys or data["schema"] != _SCHEMA:
            raise ValueError("expected the complete orbit-tree-v1 schema")
        if type(data["heights"]) is not list or type(data["edges"]) is not list:
            raise ValueError("serialized heights and edges must be lists")
        return cls(read_height_strings(data["heights"]), data["edges"], data["boundary"], data["orientation"])


def from_visual_example(example: VisualExample, *, orientation: int = 1) -> OrbitTree:
    """Adapt only node IDs/heights and band endpoints from a known analytic example.

    No ``kind``, COT label, critical-point ID, stored children, or root ID is
    consulted.  The unique highest node is the boundary in this supported
    analytic disk family.  This inference is not valid for arbitrary input
    flows; the adapter does not establish the geometric source assumptions.
    """
    nodes = tuple(example.nodes)
    heights = tuple(exact_height(node.height) for node in nodes)
    if not heights:
        raise ValueError("the analytic example must have nodes")
    try:
        indices = {node.id: index for index, node in enumerate(nodes)}
        if len(indices) != len(nodes):
            raise ValueError("analytic node IDs must be unique")
        edges = tuple((indices[band.source], indices[band.target]) for band in example.bands)
    except (KeyError, TypeError) as exc:
        raise ValueError("band endpoints must reference unique hashable node IDs") from exc
    maximum = max(heights)
    roots = [index for index, height in enumerate(heights) if height == maximum]
    if len(roots) != 1:
        raise ValueError("the analytic boundary must be the unique highest node")
    return OrbitTree(heights, edges, roots[0], orientation)
