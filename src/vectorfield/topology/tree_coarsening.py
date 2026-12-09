"""Exact, certified bin coarsening of known heighted orbit trees.

The Reeb-distance certificate concerns the continuous heighted graph already
specified by an analytic orbit model, NOT reconstruction of a sampled field.
It does not bound a full COT-decorated metric. The hard-bin map is provably
discontinuous when a height crosses a bin boundary, so this is a
single-input approximation/pipeline baseline, not the final stable reducer.
Dyadic scales give nested quotients with original-range audit.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction

from .orbit_tree import OrbitTree


def _budget(value):
    if type(value) not in (int, Fraction) or value < 0:
        raise ValueError("epsilon must be a nonnegative exact int/Fraction")
    return Fraction(value)


def _fingerprint(tree):
    encoded = json.dumps(tree.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _finite_float(value):
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("exact value cannot be exported as a finite ML float") from exc
    if not math.isfinite(converted):
        raise ValueError("exact value cannot be exported as a finite ML float")
    return converted


@dataclass(frozen=True)
class CoarseBlock:
    source_ids: tuple[int, ...]
    low: Fraction
    high: Fraction
    bin_index: int | None

    @property
    def representative(self):
        return (self.low + self.high) / 2

    @property
    def radius(self):
        return (self.high - self.low) / 2


@dataclass(frozen=True)
class CoarsenedTree:
    tree: OrbitTree
    blocks: tuple[CoarseBlock, ...]
    vertex_map: tuple[int, ...]
    edge_sources: tuple[tuple[tuple[int, int], ...], ...]
    epsilon: Fraction
    actual_error: Fraction
    source_fingerprint: str

    @property
    def has_contractions(self):
        return any(len(block.source_ids) > 1 for block in self.blocks)

    def decode_exact_interior(self):
        """Refuse to infer the ORIGINAL interior word after deleting structure."""
        if self.has_contractions:
            raise ValueError("contracted blocks are unresolved; original COT cannot be decoded")
        return self.tree.decode_interior_word()

    def verify(self, source: OrbitTree):
        """Independently audit partition, ports, ranges, budget and exact source."""
        _budget(self.epsilon)
        _budget(self.actual_error)
        if self.source_fingerprint != _fingerprint(source):
            raise ValueError("certificate belongs to a different source")
        n, q = len(source.heights), len(self.blocks)
        if len(self.vertex_map) != n or len(self.tree.heights) != q:
            raise ValueError("map or block size mismatch")
        if sorted(v for block in self.blocks for v in block.source_ids) != list(range(n)):
            raise ValueError("blocks do not partition the source vertices")
        if self.tree.orientation != source.orientation:
            raise ValueError("orientation changed")
        neighbors = [set() for _ in source.heights]
        for a, b in source.edges:
            neighbors[a].add(b)
            neighbors[b].add(a)
        anchor = source.heights[source.boundary]
        for i, block in enumerate(self.blocks):
            members = set(block.source_ids)
            if not members or any(self.vertex_map[v] != i for v in members):
                raise ValueError("invalid quotient map")
            reached, pending = set(), [min(members)]
            while pending:
                v = pending.pop()
                if v not in reached:
                    reached.add(v)
                    pending.extend((neighbors[v] & members) - reached)
            if reached != members:
                raise ValueError("a block is disconnected")
            low, high = min(source.heights[v] for v in members), max(source.heights[v] for v in members)
            if (low, high) != (block.low, block.high):
                raise ValueError("original range certificate is incorrect")
            if self.tree.heights[i] != block.representative:
                raise ValueError("representative is not the original-range midpoint")
            if source.boundary in members:
                if members != {source.boundary} or i != self.tree.boundary or block.bin_index is not None:
                    raise ValueError("physical boundary must remain a singleton")
            elif self.epsilon:
                bins = {(anchor-source.heights[v]) // (2*self.epsilon) for v in members}
                if bins != {block.bin_index}:
                    raise ValueError("original block crosses a bin cut")
            elif len(members) != 1 or block.bin_index is not None:
                raise ValueError("zero scale must be identity")
        expected = {}
        for a, b in source.edges:
            u, v = self.vertex_map[a], self.vertex_map[b]
            if u != v:
                expected.setdefault((u, v), []).append((a, b))
        if tuple(sorted(expected)) != self.tree.edges:
            raise ValueError("external attachment changed")
        if self.edge_sources != tuple(tuple(sorted(expected[e])) for e in self.tree.edges):
            raise ValueError("edge provenance is incorrect")
        actual = max(abs(source.heights[v]-self.tree.heights[self.vertex_map[v]]) for v in range(n))
        if actual != self.actual_error or actual > self.epsilon:
            raise ValueError("height error exceeds or differs from the certificate")
        self.tree.validate()
        return True

    def to_dict(self):
        return {
            "schema": "persistent-cot.tree-coarsening/v1", "tree": self.tree.to_dict(),
            "epsilon": str(self.epsilon), "actual_error": str(self.actual_error),
            "metric_scope": "Reeb interleaving upper bound on the known continuous heighted graph only",
            "reducer_stability": "discontinuous hard-bin baseline; not the production stable reducer",
            "original_cot_recoverable": "not asserted; contracted blocks unresolved" if self.has_contractions
                                        else "interior word only on the restricted binary analytic class",
            "blocks": [{"source_ids": list(b.source_ids), "original_low": str(b.low),
                        "original_high": str(b.high), "bin": b.bin_index} for b in self.blocks],
            "vertex_map": list(self.vertex_map),
            "edge_sources": [[list(e) for e in group] for group in self.edge_sources],
            "source_fingerprint": self.source_fingerprint,
        }

    def to_ml_graph(self):
        """A variable-size graph, not a fixed-vector or ML stability theorem.

        x rows correspond to quotient vertices; edge_index has shape [2,m].
        Node IDs are addresses, never numeric features. Floating conversion
        belongs only to this export, while the exact source/certificate stays.
        """
        _budget(self.epsilon)
        _budget(self.actual_error)
        features = [[_finite_float(self.tree.heights[v]), _finite_float(b.low), _finite_float(b.high),
                     len(b.source_ids), int(v == self.tree.boundary), int(len(b.source_ids) > 1)]
                    for v, b in enumerate(self.blocks)]
        if any(not math.isfinite(value) for row in features for value in row):
            raise ValueError("ML float features are not finite")
        return {"feature_names": ["height", "original_low", "original_high", "member_count",
                                  "physical_boundary", "unresolved"], "x": features,
                "edge_index": [[a for a, _ in self.tree.edges], [b for _, b in self.tree.edges]],
                "graph_features": {"epsilon": _finite_float(self.epsilon), "error_bound": _finite_float(self.actual_error),
                                   "orientation": self.tree.orientation},
                "scope": "graph model input; permutation-equivariant model required; no ML stability guarantee"}


def _identity(source):
    return CoarsenedTree(source, tuple(CoarseBlock((v,), h, h, None) for v, h in enumerate(source.heights)),
                         tuple(range(len(source.heights))), tuple((e,) for e in source.edges),
                         Fraction(0), Fraction(0), _fingerprint(source))


def coarsen_more(previous: CoarsenedTree, epsilon) -> CoarsenedTree:
    """Coarsen by an integer power-of-two budget increase, retaining old ranges."""
    budget = _budget(epsilon)
    if previous.epsilon:
        ratio = budget / previous.epsilon
        if ratio.denominator != 1 or ratio < 1 or (ratio.numerator & (ratio.numerator-1)):
            raise ValueError("successive positive budgets must have a power-of-two ratio")
    elif not budget:
        return previous
    current = previous.tree
    anchor = current.heights[current.boundary]
    bins = [None if v == current.boundary else (anchor-h)//(2*budget)
            for v, h in enumerate(current.heights)]
    neighbors = [set() for _ in current.heights]
    for a, b in current.edges:
        if a != current.boundary and b != current.boundary and bins[a] == bins[b]:
            neighbors[a].add(b)
            neighbors[b].add(a)
    unseen, groups = set(range(len(current.heights))), []
    for seed in range(len(current.heights)):
        if seed not in unseen:
            continue
        pending, group = [seed], set()
        while pending:
            v = pending.pop()
            if v not in group:
                group.add(v)
                pending.extend(neighbors[v] - group)
        unseen -= group
        groups.append(tuple(sorted(group)))
    # Source ID order affects only storage addresses, not which blocks merge.
    groups.sort(key=lambda group: min(v for node in group for v in previous.blocks[node].source_ids))
    mapping = {v: i for i, group in enumerate(groups) for v in group}
    blocks = []
    for group in groups:
        old = [previous.blocks[v] for v in group]
        block = CoarseBlock(tuple(sorted(v for b in old for v in b.source_ids)),
                            min(b.low for b in old), max(b.high for b in old), bins[group[0]])
        if block.radius > budget:
            raise ValueError("original range exceeds the new budget")
        blocks.append(block)
    external = {}
    for edge, provenance in zip(current.edges, previous.edge_sources):
        a, b = map(mapping.__getitem__, edge)
        if a != b:
            external.setdefault((a, b), []).extend(provenance)
    edges = tuple(sorted(external))
    tree = OrbitTree(tuple(b.representative for b in blocks), edges, mapping[current.boundary], current.orientation)
    return CoarsenedTree(tree, tuple(blocks), tuple(mapping[v] for v in previous.vertex_map),
                         tuple(tuple(sorted(external[e])) for e in edges), budget,
                         max(b.radius for b in blocks), previous.source_fingerprint)


def coarsen(source: OrbitTree, epsilon) -> CoarsenedTree:
    """Start a new boundary-anchored partition at any exact nonnegative scale."""
    result = coarsen_more(_identity(source), epsilon)
    result.verify(source)
    return result


def refinement_map(fine: CoarsenedTree, coarse: CoarsenedTree):
    """Return the commuting quotient map, or reject a non-nested pair."""
    if fine.source_fingerprint != coarse.source_fingerprint:
        raise ValueError("different sources")
    mapping = []
    for block in fine.blocks:
        targets = {coarse.vertex_map[v] for v in block.source_ids}
        if len(targets) != 1:
            raise ValueError("the partitions are not nested")
        mapping.append(targets.pop())
    return tuple(mapping)


def coarsening_hierarchy(source: OrbitTree, budgets):
    previous = _identity(source)
    levels = []
    for epsilon in budgets:
        previous = coarsen_more(previous, epsilon)
        previous.verify(source)
        levels.append(previous)
    return tuple(levels)
