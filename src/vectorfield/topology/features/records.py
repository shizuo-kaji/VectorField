"""Sublevel merge records and fixed-grid summaries for observed scalar data.

Only the supplied vertices, values and adjacencies participate. Path endpoints
are ordinary sites with one neighbor. An optional disk realization adds a
regular cap above the data; the essential interval never enters the summaries.
Floating observations are compared as supplied, without rounding or jitter.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from math import isfinite

import numpy as np
from scipy.special import ndtr


def _levels(values):
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("expected one-dimensional observed values")
        values = values.tolist()
    result = tuple(v.item() if isinstance(v, np.generic) else v for v in values)
    if not result or any(
        type(v) not in (int, float, Fraction) or (type(v) is float and not isfinite(v))
        for v in result
    ):
        raise ValueError("expected a nonempty sequence of finite real measurements")
    return result


@dataclass(frozen=True)
class ProfileRecords:
    """Heights/parents describe the merge tree with no artificial top vertex.

    parents[v] == -1 at the root. death_nodes aligns to sorted triples.
    The numeric parent birth at a merge is the oldest surviving minimum.
    If that age is tied, exactly one copy survives; the scalar output and
    ancestor minima do not depend on which indistinguishable copy was kept.
    """

    heights: tuple
    parents: tuple
    node_births: tuple
    death_nodes: tuple
    triples: tuple
    minimum: object
    maximum: object
    essential_birth: object
    n_multifurcations: int
    n_tied_merges: int

    @property
    def pairs(self):
        return tuple((b, d) for b, d, _ in self.triples)

    def as_orbit_tree(self, cap=None):
        """Make an explicit synthetic disk tree, including an upper boundary.

        The default cap lies one energy unit above the highest observation.
        For arbitrary adjacency this realizes only the sublevel merge tree;
        the topology of the physical domain is not inferred by this lift.
        """
        from ..orbit_tree import OrbitTree

        highest = Fraction(self.maximum)
        cap = highest + 1 if cap is None else Fraction(cap)
        if cap <= highest:
            raise ValueError("the artificial cap must exceed all observed heights")
        top = len(self.heights)
        edges = tuple((v, p if p >= 0 else top) for v, p in enumerate(self.parents))
        return OrbitTree(tuple(map(Fraction, self.heights)) + (cap,), edges, top)


def records_from_tree(node_heights, children, root, minimum, maximum):
    """Summarize a known connected merge tree with strictly increasing bands."""
    heights = _levels(node_heights)
    minimum, maximum = _levels((minimum, maximum))
    n = len(heights)
    if not (
        len(children) == n
        and type(root) is int
        and 0 <= root < n
        and minimum == min(heights)
        and maximum >= max(heights)
    ):
        raise ValueError("inconsistent tree, root or observed height range")
    children = tuple(tuple(row) for row in children)
    parents = [-1] * n
    for v, row in enumerate(children):
        for c in row:
            if (
                type(c) is not int
                or not 0 <= c < n
                or parents[c] != -1
                or c == root
                or heights[c] >= heights[v]
            ):
                raise ValueError("invalid merge-tree incidence or nonincreasing band")
            parents[c] = v
    if parents.count(-1) != 1:
        raise ValueError("the input must be one connected rooted tree")
    births = [None] * n
    atoms = []
    multifurcations = tied = 0
    for v in sorted(range(n), key=heights.__getitem__):
        arrival = sorted(births[c] for c in children[v])
        births[v] = arrival[0] if arrival else heights[v]
        if len(arrival) >= 2:
            tied += int(arrival[0] == arrival[1])
            multifurcations += int(len(arrival) > 2)
            atoms.extend((b, heights[v], births[v], v) for b in arrival[1:])
    atoms.sort()
    return ProfileRecords(
        heights,
        tuple(parents),
        tuple(births),
        tuple(a[3] for a in atoms),
        tuple(a[:3] for a in atoms),
        minimum,
        maximum,
        births[root],
        multifurcations,
        tied,
    )


def sublevel_records(values, neighbors):
    """Lower-star sublevel components of a known connected undirected graph.

    All vertices of one height enter together. For each new component, collect
    the *distinct preexisting components* incident to it, so a plateau, a
    cycle-closing edge, or several simultaneous joins cannot manufacture bars.
    neighbors is the supplied symmetric adjacency, indexed by vertex ID.
    """
    heights = _levels(values)
    n = len(heights)
    if len(neighbors) != n:
        raise ValueError("one adjacency row is required per observation")
    parent = list(range(n))
    active = bytearray(n)
    top = {}
    events, children = [], []

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    indices = sorted(range(n), key=heights.__getitem__)
    for h, batch in groupby(indices, key=heights.__getitem__):
        sites = tuple(batch)
        incident = [(i, top[find(j)]) for i in sites for j in neighbors[i] if active[j]]
        for i in sites:
            active[i] = 1
        for i in sites:
            for j in neighbors[i]:
                if active[j]:
                    parent[find(j)] = find(i)
        merged = {find(i): set() for i in sites}
        for site, old in incident:
            merged[find(site)].add(old)
        for component, below in merged.items():
            if len(below) == 1:
                top[component] = next(iter(below))
            else:
                top[component] = len(events)
                events.append(h)
                children.append(tuple(sorted(below)))
    root = top[find(0)]
    return records_from_tree(events, children, root, heights[indices[0]], heights[indices[-1]])


@lru_cache(maxsize=16)
def _path_neighbors(n):
    return tuple(tuple(i for i in (v - 1, v + 1) if 0 <= i < n) for v in range(n))


def profile_records(values):
    """Treat the observed sequence as a finite path, condensing equal runs."""
    heights = _levels(values)
    plateaus = tuple(h for h, _ in groupby(heights))
    return sublevel_records(plateaus, _path_neighbors(len(plateaus)))


def disk_records(disk):
    """Read the genuine upper-boundary merge-tree subclass of DiskPCOT.

    Direction of physical time does not enter these sublevel features.
    The cap is removed before fitting feature axes. Mixed split/merge disks
    require a different construction and are rejected.
    """
    from ..disk_pcot import DiskPCOT

    if not isinstance(disk, DiskPCOT):
        raise TypeError("expected DiskPCOT")
    boundary = disk.boundary
    vertices = [v for v in range(len(disk.heights)) if v != boundary]
    index = {v: i for i, v in enumerate(vertices)}
    heights = tuple(disk.heights[v] for v in vertices)
    children = [[] for _ in heights]
    upwards = [0] * len(disk.heights)
    root = None
    for low, high in disk.edges:
        upwards[low] += 1
        if high == boundary:
            root = index[low]
        elif low != boundary:
            children[index[high]].append(index[low])
    if root is None or upwards[boundary] or any(upwards[v] != 1 for v in vertices):
        raise ValueError("requires a merge tree directed up towards its marked upper boundary")
    return records_from_tree(heights, children, root, min(heights), max(heights))


def same_pd_diagnostic():
    """Two observed paths, one comb and one balanced, with the same finite PD."""
    return profile_records([0, 6, 1, 5, 2, 4, 3]), profile_records([0, 4, 3, 6, 1, 5, 2])


def _attachment_weights(record, scale):
    """Average the joined component's elder birth over [death, death+S/8].

    A parent lasting only delta energy units influences just that portion of
    the window. The essential component continues at its birth above the top.
    Equal-birth elders have identical numeric weight. These facts alone do
    not give a uniform stability result for arbitrary changes of the tree.
    """
    result = []
    window = 0.125  # lengths below are measured in training-span units
    for (birth, _, _), v in zip(record.triples, record.death_nodes):
        left = window
        integral = 0.0
        while left > 0:
            p = record.parents[v]
            length = (
                left if p == -1 else min(left, float(record.heights[p] - record.heights[v]) / scale)
            )
            gap = float(birth - record.node_births[v]) / scale
            integral += length * gap
            left -= length
            v = p
        result.append(min(1.0, max(0.0, integral / window)))
    return np.asarray(result, dtype=float)


class ProfileVectorizer:
    """Fit axes to training records once, then apply fixed finite summaries.

    PI uses normalized birth/lifetime cells, Gaussian SD 1.5/resolution and
    clipped lifetime weight. Landscapes are sampled in normalized energy
    units with zero padding for absent layers. Attachment channels multiply
    PI weights or individual landscape tents by the averaged elder gap.
    Truncated Gaussian mass and out-of-grid tents are never renormalized.
    """

    def __init__(self, resolution=16, layers=3, landscape_samples=64):
        if any(type(k) is not int or k < 1 for k in (resolution, layers, landscape_samples)):
            raise ValueError("grid resolutions and layer count must be positive integers")
        self.resolution = resolution
        self.layers = layers
        self.landscape_samples = landscape_samples

    @property
    def dimensions(self):
        return {
            "pi": self.resolution**2,
            "landscape": self.layers * self.landscape_samples,
            "attachment_pi": self.resolution**2,
            "attachment_landscape": self.layers * self.landscape_samples,
        }

    def fit(self, train_records):
        train = tuple(train_records)
        if not train:
            raise ValueError("at least one training record is required")
        lo = min(r.minimum for r in train)
        hi = max(r.maximum for r in train)
        scale = float(hi - lo) if hi > lo else 1.0
        if not isfinite(scale) or scale <= 0:
            raise ValueError("training height span must admit a finite positive float grid")
        self.bounds_ = (lo, hi)
        self.scale_ = scale
        self._grid = np.linspace(0.0, 1.0, self.resolution + 1)
        self._samples = np.linspace(0.0, 1.0, self.landscape_samples)
        return self

    def _transform(self, records, kinds):
        if not hasattr(self, "scale_"):
            raise ValueError("fit the axes on training records before transforming")
        rows = tuple(records)
        output = {k: np.zeros((len(rows), self.dimensions[k])) for k in kinds}
        for i, r in enumerate(rows):
            if not r.triples:
                continue
            x = np.asarray([float(b - self.bounds_[0]) / self.scale_ for b, _, _ in r.triples])
            lifetime = np.asarray([float(d - b) / self.scale_ for b, d, _ in r.triples])
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(lifetime))):
                raise ValueError("normalized branch coordinates must fit finite float grids")
            if "attachment_pi" in kinds or "attachment_landscape" in kinds:
                connection = _attachment_weights(r, self.scale_)
            if "pi" in kinds or "attachment_pi" in kinds:
                sigma = 1.5 / self.resolution
                mx = np.diff(ndtr((self._grid - x[:, None]) / sigma), axis=1)
                my = np.diff(ndtr((self._grid - lifetime[:, None]) / sigma), axis=1)
                weights = np.minimum(lifetime, 1.0)
                for kind in ("pi", "attachment_pi"):
                    if kind in kinds:
                        w = weights if kind == "pi" else weights * connection
                        output[kind][i] = ((my * w[:, None]).T @ mx).ravel()
            if "landscape" in kinds or "attachment_landscape" in kinds:
                t = self._samples - x[:, None]
                tents = np.maximum(0.0, np.minimum(t, lifetime[:, None] - t))
                top = min(self.layers, len(tents))
                for kind in ("landscape", "attachment_landscape"):
                    if kind in kinds:
                        curves = tents if kind == "landscape" else tents * connection[:, None]
                        output[kind][i, : top * self.landscape_samples] = np.sort(curves, axis=0)[
                            -top:
                        ][::-1].ravel()
        return output

    def transform(self, records, kind="pi"):
        if kind not in self.dimensions:
            raise ValueError("unknown vectorization kind")
        return self._transform(records, (kind,))[kind]

    def transform_all(self, records):
        return self._transform(records, tuple(self.dimensions))
