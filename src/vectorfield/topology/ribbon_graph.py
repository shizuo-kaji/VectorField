"""Finite oriented ribbon graphs and topology-preserving patch summaries.

``alpha`` pairs darts into edges and ``sigma`` is the positive cyclic order
around vertices. Our boundary permutation is ``phi = sigma o alpha``. Darts
are storage IDs, not invariants. Isomorphisms preserve cyclic order; reflection
is not silently quotiented out. Isolated vertices need separate marked disks
and are not represented by this dart-only schema (the empty graph is allowed).

This module does not extract a graph from samples or define a PCOT distance.
In particular, a separatrix edge need not have positive Hamiltonian height
span. A ribbon graph is the local critical-fiber structure, not a replacement
for the height-bearing Reeb skeleton and its attachment maps.
"""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

_SCHEMA = "persistent-cot/ribbon-graph/v1"


def _permutation(values: Iterable[int], n: int, name: str) -> tuple[int, ...]:
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a permutation") from exc
    if (len(result) != n or any(type(v) is not int for v in result)
            or set(result) != set(range(n))):
        raise ValueError(f"{name} must be a permutation of 0,...,{n - 1}")
    return result


def _cycles(permutation: dict[int, int] | tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    remaining = set(permutation if isinstance(permutation, dict) else range(len(permutation)))
    result = []
    while remaining:
        start = min(remaining)
        cycle = [start]
        remaining.remove(start)
        current = permutation[start]
        while current != start:
            cycle.append(current)
            remaining.remove(current)
            current = permutation[current]
        result.append(tuple(cycle))
    return tuple(result)


@dataclass(frozen=True)
class SurfaceComponent:
    """One thickened component; boundary circles are not filled with disks."""

    darts: tuple[int, ...]
    vertex_indices: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    boundary_cycles: tuple[tuple[int, ...], ...]
    genus: int

    @property
    def vertex_count(self) -> int:
        return len(self.vertex_indices)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def boundary_count(self) -> int:
        return len(self.boundary_cycles)

    @property
    def euler_characteristic(self) -> int:
        return self.vertex_count - self.edge_count

    def to_dict(self) -> dict:
        return {
            "darts": list(self.darts),
            "vertex_indices": list(self.vertex_indices),
            "edges": [list(edge) for edge in self.edges],
            "boundary_cycles": [list(cycle) for cycle in self.boundary_cycles],
            "genus": self.genus,
            "boundary_count": self.boundary_count,
            "euler_characteristic": self.euler_characteristic,
        }


@dataclass(frozen=True)
class RibbonPatch:
    """Lossless selected subgraph plus its coarser external surface interface.

    External ports are ``(inside_dart, outside_dart)``. Keeping each selected
    vertex's cycle and all internal pairs permits exact expansion; the surface
    interface alone intentionally forgets the internal graph. Empty entries in
    ``boundary_ports`` are meaningful boundary circles without external ports.
    """

    selected_vertex_indices: tuple[int, ...]
    vertex_cycles: tuple[tuple[int, ...], ...]
    internal_edges: tuple[tuple[int, int], ...]
    external_ports: tuple[tuple[int, int], ...]
    boundary_cycles: tuple[tuple[int, ...], ...]
    boundary_ports: tuple[tuple[int, ...], ...]
    components: tuple[SurfaceComponent, ...]

    @property
    def can_contract_to_vertex(self) -> bool:
        """Whether a disk with the induced port order has the same interface.

        This is a topological condition, not a persistence or error guarantee.
        A port-free disk still needs an explicit isolated-vertex representation
        if an actual quotient graph is subsequently constructed.
        """
        return (len(self.components) == 1 and self.components[0].genus == 0
                and self.components[0].boundary_count == 1)

    def to_dict(self) -> dict:
        return {
            "schema": "persistent-cot/ribbon-patch/v1",
            "selected_vertex_indices": list(self.selected_vertex_indices),
            "vertex_cycles": [list(cycle) for cycle in self.vertex_cycles],
            "internal_edges": [list(edge) for edge in self.internal_edges],
            "external_ports": [list(port) for port in self.external_ports],
            "boundary_cycles": [list(cycle) for cycle in self.boundary_cycles],
            "boundary_ports": [list(cycle) for cycle in self.boundary_ports],
            "components": [component.to_dict() for component in self.components],
            "can_contract_to_vertex": self.can_contract_to_vertex,
            "scope": "topological interface; no PCOT distance or stability certificate",
        }


@dataclass(frozen=True)
class RibbonGraph:
    """Validated finite oriented ribbon graph with dart IDs ``0,...,n-1``."""

    alpha: tuple[int, ...]
    sigma: tuple[int, ...]

    def __post_init__(self) -> None:
        try:
            raw_alpha = tuple(self.alpha)
        except TypeError as exc:
            raise ValueError("alpha must be a permutation") from exc
        n = len(raw_alpha)
        alpha = _permutation(raw_alpha, n, "alpha")
        sigma = _permutation(self.sigma, n, "sigma")
        if any(alpha[d] == d or alpha[alpha[d]] != d for d in range(n)):
            raise ValueError("alpha must be a fixed-point-free involution")
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "sigma", sigma)

    def vertex_cycles(self) -> tuple[tuple[int, ...], ...]:
        return _cycles(self.sigma)

    def boundary_cycles(self) -> tuple[tuple[int, ...], ...]:
        return _cycles(tuple(self.sigma[self.alpha[d]] for d in range(len(self.alpha))))

    def connected_components(self) -> tuple[tuple[int, ...], ...]:
        return self._components(set(range(len(self.alpha))))

    def _components(self, selected: set[int]) -> tuple[tuple[int, ...], ...]:
        remaining = set(selected)
        result = []
        while remaining:
            start = min(remaining)
            component = {start}
            remaining.remove(start)
            queue = deque([start])
            while queue:
                dart = queue.popleft()
                for other in (self.sigma[dart], self.alpha[dart]):
                    if other in remaining:
                        remaining.remove(other)
                        component.add(other)
                        queue.append(other)
            result.append(tuple(sorted(component)))
        return tuple(result)

    def _surface_components(self, selected: set[int], boundaries: tuple[tuple[int, ...], ...]
                            ) -> tuple[SurfaceComponent, ...]:
        vertices = self.vertex_cycles()
        result = []
        for darts in self._components(selected):
            dart_set = set(darts)
            ids = tuple(i for i, cycle in enumerate(vertices) if cycle[0] in dart_set)
            edges = tuple((d, self.alpha[d]) for d in darts
                          if self.alpha[d] in dart_set and d < self.alpha[d])
            circles = tuple(cycle for cycle in boundaries if cycle[0] in dart_set)
            twice_genus = 2 - len(circles) - len(ids) + len(edges)
            if twice_genus < 0 or twice_genus % 2:
                raise ValueError("invalid orientable surface Euler characteristic")
            result.append(SurfaceComponent(darts, ids, edges, circles, twice_genus // 2))
        return tuple(result)

    def surface_components(self) -> tuple[SurfaceComponent, ...]:
        return self._surface_components(set(range(len(self.alpha))), self.boundary_cycles())

    def relabel(self, old_to_new: Iterable[int]) -> "RibbonGraph":
        mapping = _permutation(old_to_new, len(self.alpha), "old_to_new")
        alpha, sigma = [0] * len(mapping), [0] * len(mapping)
        for old, new in enumerate(mapping):
            alpha[new] = mapping[self.alpha[old]]
            sigma[new] = mapping[self.sigma[old]]
        return RibbonGraph(tuple(alpha), tuple(sigma))

    def canonical_signature(self) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
        """Exact oriented isomorphism key, independent of IDs and component order.

        Every possible root dart is tried. Rooted traversal uses the ordered
        operations alpha then sigma. This reference implementation takes O(n²)
        time in the largest connected component; it is not a large-graph solver.
        """
        signatures = []
        for component in self.connected_components():
            candidates = []
            for start in component:
                order = [start]
                labels = {start: 0}
                for dart in order:
                    for other in (self.alpha[dart], self.sigma[dart]):
                        if other not in labels:
                            labels[other] = len(order)
                            order.append(other)
                candidates.append((tuple(labels[self.alpha[d]] for d in order),
                                   tuple(labels[self.sigma[d]] for d in order)))
            signatures.append(min(candidates))
        return tuple(sorted(signatures))

    def summarize_patch(self, vertex_indices: Iterable[int]) -> RibbonPatch:
        """Summarize the thickening of a full-vertex induced ribbon subgraph.

        Cut edges become external ports. In the boundary walk their local alpha
        is the identity (an unpaired stub); internal alpha pairs are unchanged.
        Thus loops/handles and all boundary circles survive the summary. No
        representative height, graph quotient or geometric interpolation is
        introduced here.
        """
        vertices = self.vertex_cycles()
        try:
            ids = tuple(vertex_indices)
        except TypeError as exc:
            raise ValueError("vertex_indices must be a nonempty collection") from exc
        if (not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids)
                or any(i < 0 or i >= len(vertices) for i in ids)):
            raise ValueError("vertex_indices must be distinct valid integer vertex indices")
        ids = tuple(sorted(ids))
        cycles = tuple(vertices[i] for i in ids)
        selected = {d for cycle in cycles for d in cycle}
        internal = tuple((d, self.alpha[d]) for d in sorted(selected)
                         if self.alpha[d] in selected and d < self.alpha[d])
        external = tuple((d, self.alpha[d]) for d in sorted(selected)
                         if self.alpha[d] not in selected)
        local_phi = {d: self.sigma[self.alpha[d] if self.alpha[d] in selected else d]
                     for d in selected}
        boundaries = _cycles(local_phi)
        port_set = {d for d, _ in external}
        boundary_ports = tuple(tuple(d for d in cycle if d in port_set) for cycle in boundaries)
        components = self._surface_components(selected, boundaries)
        return RibbonPatch(ids, cycles, internal, external, boundaries, boundary_ports, components)

    def to_dict(self) -> dict:
        return {"schema": _SCHEMA, "alpha": list(self.alpha), "sigma": list(self.sigma)}

    @classmethod
    def from_dict(cls, data: dict) -> "RibbonGraph":
        if (not isinstance(data, dict) or set(data) != {"schema", "alpha", "sigma"}
                or data["schema"] != _SCHEMA):
            raise ValueError("invalid ribbon graph schema")
        return cls(data["alpha"], data["sigma"])
