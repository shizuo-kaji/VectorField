"""Raw induced-band connectivity and certified identity-vertex interleavings.

For a finite graph G with vertex values h and a nonempty open interval I,
F_h(I) is the set of components of the induced graph on vertices with h in I.
Inclusion of intervals induces component maps. Thickening acts by expanding
the query interval; it does not insert sample values or interpolate edges.

This is a set-valued functor, not generally a cosheaf on ordinary open
intervals: an edge's endpoints can lie in separate covering intervals without
their edge appearing in either induced graph. It is also not determined by
Uda's finite Reeb quotient in general. Raw adjacency must be retained.

The identity-vertex construction below certifies an interleaving radius on the
same graph. It does not optimize over arbitrary natural transformations,
compute an intrinsic distance, or classify continuous flows or COTs.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite

Scalar = int | float | Fraction


def exact_scalar(value: Scalar) -> Fraction:
    """Preserve an int/Fraction or the exact represented value of a finite float."""
    if type(value) not in (int, float, Fraction):
        raise TypeError("a scalar must be a built-in int, finite float, or Fraction")
    if type(value) is float and not isfinite(value):
        raise ValueError("a scalar must be finite")
    return Fraction(value)


def _radius(value: Scalar) -> Fraction:
    radius = exact_scalar(value)
    if radius < 0:
        raise ValueError("epsilon must be nonnegative")
    return radius


@dataclass(frozen=True)
class OpenInterval:
    """A nonempty open interval with finite exact endpoints.

    Equal or reversed endpoints are rejected. An empty *section* is instead
    represented by a valid interval containing no active vertices. This avoids
    treating different presentations (a,a) of the empty set as distinct objects
    whose expansions would depend on a.
    """

    lower: Fraction
    upper: Fraction

    def __post_init__(self) -> None:
        lower, upper = exact_scalar(self.lower), exact_scalar(self.upper)
        if lower >= upper:
            raise ValueError("an open interval requires lower < upper")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def expanded(self, epsilon: Scalar) -> OpenInterval:
        radius = _radius(epsilon)
        return OpenInterval(self.lower-radius, self.upper+radius)

    def is_subset_of(self, other: OpenInterval) -> bool:
        if not isinstance(other, OpenInterval):
            raise TypeError("other must be an OpenInterval")
        return other.lower <= self.lower and self.upper <= other.upper


@dataclass(frozen=True)
class BandQuery:
    """A canonical component inventory for one actually evaluated interval.

    Components are nonempty sorted vertex tuples, ordered by smallest vertex.
    ``component_of`` has one entry per original vertex and -1 for inactive
    vertices. For a thickened query, ``interval`` is the expanded interval.
    """

    interval: OpenInterval
    components: tuple[tuple[int, ...], ...]
    component_of: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.interval, OpenInterval):
            raise TypeError("interval must be an OpenInterval")
        components = tuple(tuple(component) for component in self.components)
        component_of = tuple(self.component_of)
        if any(type(index) is not int for index in component_of):
            raise ValueError("component_of must contain integer indices")
        expected = [-1] * len(component_of)
        for index, component in enumerate(components):
            if not component or any(type(vertex) is not int for vertex in component):
                raise ValueError("components must contain nonempty integer vertex tuples")
            if any(left >= right for left, right in itertools.pairwise(component)):
                raise ValueError("component vertices must be sorted and distinct")
            for vertex in component:
                if not 0 <= vertex < len(expected) or expected[vertex] != -1:
                    raise ValueError("components must be disjoint subsets of the vertex inventory")
                expected[vertex] = index
        if any(left[0] >= right[0] for left, right in itertools.pairwise(components)) \
                or tuple(expected) != component_of:
            raise ValueError("components and component_of must be canonical and consistent")
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "component_of", component_of)


@dataclass(frozen=True)
class ComponentMap:
    """A function between component inventories, encoded by target indices."""

    source: BandQuery
    target: BandQuery
    images: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.source, BandQuery) or not isinstance(self.target, BandQuery):
            raise TypeError("source and target must be BandQuery objects")
        images = tuple(self.images)
        if len(images) != len(self.source.components):
            raise ValueError("one image is required for each source component")
        if any(type(index) is not int or not 0 <= index < len(self.target.components)
               for index in images):
            raise ValueError("images must be valid target component indices")
        object.__setattr__(self, "images", images)

    def then(self, next_map: ComponentMap) -> ComponentMap:
        """Compose this map followed by next_map, checking the middle object."""
        if not isinstance(next_map, ComponentMap):
            raise TypeError("next_map must be a ComponentMap")
        if self.target != next_map.source:
            raise ValueError("component maps do not have the same intermediate query")
        return ComponentMap(self.source, next_map.target,
                            tuple(next_map.images[index] for index in self.images))

    @property
    def image_size(self) -> int:
        return len(set(self.images))

    @property
    def is_injective(self) -> bool:
        return self.image_size == len(self.images)


def vertex_induced_map(source: BandQuery, target: BandQuery) -> ComponentMap:
    """Map each component into the target component containing all its vertices.

    Reject missing vertices and components split across multiple target
    components. Interval containment is not required here: this primitive also
    constructs maps between different functions with expanded query intervals.
    """
    if not isinstance(source, BandQuery) or not isinstance(target, BandQuery):
        raise TypeError("source and target must be BandQuery objects")
    images = []
    for component in source.components:
        if any(vertex >= len(target.component_of) for vertex in component):
            raise ValueError("a source vertex is missing from the target inventory")
        targets = {target.component_of[vertex] for vertex in component}
        if -1 in targets or len(targets) != 1:
            raise ValueError("each source component must lie in one target component")
        images.append(next(iter(targets)))
    return ComponentMap(source, target, tuple(images))


@dataclass(frozen=True)
class RawBandConnectivity:
    """Exact raw graph input, with O(n+m) component queries.

    Input must be nonempty; disconnected graphs and isolated vertices are
    permitted. Undirected edges are normalized and duplicates removed. No
    hidden size limit is applied. Values use exact Fraction arithmetic,
    including the represented binary value of any finite input float.
    """

    values: tuple[Fraction, ...]
    edges: tuple[tuple[int, int], ...]
    _neighbors: tuple[tuple[int, ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        values = tuple(exact_scalar(value) for value in self.values)
        if not values:
            raise ValueError("the input graph must be nonempty")
        normalized = set()
        for edge in self.edges:
            try:
                left, right = edge
            except (TypeError, ValueError) as exc:
                raise ValueError("each edge must contain two vertex indices") from exc
            if any(type(vertex) is not int or not 0 <= vertex < len(values)
                   for vertex in (left, right)):
                raise ValueError("edge endpoints must be valid integer vertex indices")
            if left == right:
                raise ValueError("self-loops are not supported")
            normalized.add((min(left, right), max(left, right)))
        edges = tuple(sorted(normalized))
        neighbors: list[list[int]] = [[] for _ in values]
        for left, right in edges:
            neighbors[left].append(right)
            neighbors[right].append(left)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "_neighbors", tuple(tuple(sorted(adjacent)) for adjacent in neighbors))

    def query(self, interval: OpenInterval) -> BandQuery:
        if not isinstance(interval, OpenInterval):
            raise TypeError("interval must be an OpenInterval")
        active = tuple(interval.lower < value < interval.upper for value in self.values)
        component_of = [-1] * len(self.values)
        component_count = 0
        for start in range(len(self.values)):
            if not active[start] or component_of[start] != -1:
                continue
            index = component_count
            component_count += 1
            pending = [start]
            component_of[start] = index
            while pending:
                vertex = pending.pop()
                for neighbor in self._neighbors[vertex]:
                    if active[neighbor] and component_of[neighbor] == -1:
                        component_of[neighbor] = index
                        pending.append(neighbor)
        members: list[list[int]] = [[] for _ in range(component_count)]
        for vertex, index in enumerate(component_of):
            if index >= 0:
                members[index].append(vertex)
        return BandQuery(interval, tuple(tuple(component) for component in members), tuple(component_of))

    def inclusion(self, source: OpenInterval, target: OpenInterval) -> ComponentMap:
        if not source.is_subset_of(target):
            raise ValueError("the source interval must be contained in the target interval")
        return vertex_induced_map(self.query(source), self.query(target))

    def translated(self, shift: Scalar) -> RawBandConnectivity:
        offset = exact_scalar(shift)
        return RawBandConnectivity(tuple(value+offset for value in self.values), self.edges)

    def thicken(self, epsilon: Scalar) -> ThickenedBandConnectivity:
        return ThickenedBandConnectivity(self, _radius(epsilon))


@dataclass(frozen=True)
class ThickenedBandConnectivity:
    """Precomposition with interval expansion, not a graph contraction."""

    base: RawBandConnectivity
    epsilon: Fraction

    def __post_init__(self) -> None:
        if not isinstance(self.base, RawBandConnectivity):
            raise TypeError("base must be a RawBandConnectivity object")
        object.__setattr__(self, "epsilon", _radius(self.epsilon))

    def query(self, interval: OpenInterval) -> BandQuery:
        return self.base.query(interval.expanded(self.epsilon))

    def inclusion(self, source: OpenInterval, target: OpenInterval) -> ComponentMap:
        if not source.is_subset_of(target):
            raise ValueError("the source interval must be contained in the target interval")
        return self.base.inclusion(source.expanded(self.epsilon), target.expanded(self.epsilon))

    def thicken(self, epsilon: Scalar) -> ThickenedBandConnectivity:
        return ThickenedBandConnectivity(self.base, self.epsilon+_radius(epsilon))


def _same_graph(left: RawBandConnectivity, right: RawBandConnectivity) -> None:
    if not isinstance(left, RawBandConnectivity) or not isinstance(right, RawBandConnectivity):
        raise TypeError("left and right must be RawBandConnectivity objects")
    if len(left.values) != len(right.values) or left.edges != right.edges:
        raise ValueError("identity correspondence requires the same vertex inventory and graph")


@dataclass(frozen=True)
class SameGraphInterleaving:
    """Certified identity-vertex maps, not an optimal intrinsic distance.

    ``right_aligned`` already includes ``right_shift``; it is this translated
    function that participates in the maps. The shift records the alignment
    used by the factory and is not applied a second time by query methods.
    """

    left: RawBandConnectivity
    right_aligned: RawBandConnectivity
    epsilon: Fraction
    right_shift: Fraction

    def __post_init__(self) -> None:
        _same_graph(self.left, self.right_aligned)
        epsilon = _radius(self.epsilon)
        if max(abs(a-b) for a, b in zip(self.left.values, self.right_aligned.values)) > epsilon:
            raise ValueError("epsilon is smaller than the aligned sup-norm difference")
        object.__setattr__(self, "epsilon", epsilon)
        object.__setattr__(self, "right_shift", exact_scalar(self.right_shift))

    def forward(self, interval: OpenInterval) -> ComponentMap:
        return vertex_induced_map(self.left.query(interval),
                                  self.right_aligned.query(interval.expanded(self.epsilon)))

    def backward(self, interval: OpenInterval) -> ComponentMap:
        return vertex_induced_map(self.right_aligned.query(interval),
                                  self.left.query(interval.expanded(self.epsilon)))


def identity_interleaving(
    left: RawBandConnectivity, right: RawBandConnectivity, *,
    mod_constant: bool = False, epsilon: Scalar | None = None,
) -> SameGraphInterleaving:
    """Certify maps at the exact same-graph sup error, optionally after alignment.

    With mod_constant, add c=(min(left-right)+max(left-right))/2 to the right
    values. The required radius is then half the range of the differences.
    An explicitly supplied radius may be larger but must not be smaller.
    """
    _same_graph(left, right)
    if type(mod_constant) is not bool:
        raise TypeError("mod_constant must be bool")
    differences = tuple(a-b for a, b in zip(left.values, right.values))
    shift = (min(differences)+max(differences))/2 if mod_constant else Fraction(0)
    aligned = right.translated(shift)
    required = max(abs(a-b) for a, b in zip(left.values, aligned.values))
    radius = required if epsilon is None else _radius(epsilon)
    return SameGraphInterleaving(left, aligned, radius, shift)
