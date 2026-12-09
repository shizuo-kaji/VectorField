"""Compact height trees for oriented Morse disks with one regular boundary.

The source is a known orbit tree. Its interior leaves are nondegenerate
centers, and every branching fiber contains one saddle with two homoclinic
loops. At such a saddle, alternating upper/lower sectors force the unique
band on one height side to touch both loops. The other two bands can be
exchanged by a half turn of the oriented ribbon. The tree therefore suffices
to read any cut word, without storing per-saddle darts or COT symbols.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .orbit_tree import Scalar, exact_height, read_height_strings

if TYPE_CHECKING:
    from .disk_ribbon import MorseDiskRibbon
    from .ribbon_orbit import RibbonOrbitTree


@dataclass(frozen=True)
class DiskPCOT:
    """Exact marked height tree; the supplied low-to-high edge order indexes cuts.

    Orientation +1 denotes X_H=(H_y,-H_x) in a positively oriented chart.
    Time reversal changes orientation to -1 and keeps the same heights.
    The derived neighbors[v] lists (neighbor vertex, band index) pairs.
    """

    heights: tuple[Scalar, ...]
    edges: tuple[tuple[int, int], ...]
    boundary: int
    orientation: int = 1
    neighbors: tuple[tuple[tuple[int, int], ...], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        try:
            heights = tuple(exact_height(h) for h in self.heights)
            edges = tuple(tuple(edge) for edge in self.edges)
        except TypeError as exc:
            raise ValueError("expected finite collections of heights and bands") from exc
        size = len(heights)
        if type(self.boundary) is not int or not 0 <= self.boundary < size:
            raise ValueError("invalid physical boundary vertex")
        if type(self.orientation) is not int or self.orientation not in (-1, 1):
            raise ValueError("orientation must be +1 or -1")
        if size < 2 or len(edges) != size - 1:
            raise ValueError("disk orbit bands must form a tree with at least two vertices")

        neighbors = [[] for _ in heights]
        for band, edge in enumerate(edges):
            if len(edge) != 2 or any(type(v) is not int or not 0 <= v < size for v in edge):
                raise ValueError("invalid band endpoints")
            low, high = edge
            if heights[low] >= heights[high]:
                raise ValueError("bands must point strictly from lower to higher height")
            neighbors[low].append((high, band))
            neighbors[high].append((low, band))

        reached = {self.boundary}
        pending = [self.boundary]
        while pending:
            for other, _ in neighbors[pending.pop()]:
                if other not in reached:
                    reached.add(other)
                    pending.append(other)
        # With |V|-1 edges, connectedness also rules out cycles and duplicates.
        if len(reached) != size or len(neighbors[self.boundary]) != 1:
            raise ValueError("expected a connected tree with the marked boundary at a leaf")
        for v, ports in enumerate(neighbors):
            if len(ports) == 1:
                continue
            if len(ports) not in (2, 3):
                raise ValueError("a branching fiber must contain a single Morse saddle")
            lower_count = sum(heights[other] < heights[v] for other, _ in ports)
            if lower_count == 0 or lower_count == len(ports):
                raise ValueError("regular subdivisions and saddles need lower and higher bands")

        object.__setattr__(self, "heights", heights)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "neighbors", tuple(tuple(ports) for ports in neighbors))

    @classmethod
    def from_ribbon(cls, source: MorseDiskRibbon | RibbonOrbitTree) -> DiskPCOT:
        """Forget the validated single-saddle ribbons, preserving all band IDs."""
        from .disk_ribbon import MorseDiskRibbon
        from .ribbon_orbit import RibbonOrbitTree

        if isinstance(source, MorseDiskRibbon):
            tree = source
        elif isinstance(source, RibbonOrbitTree):
            if any(len(f.ribbon.vertex_cycles()) != 1 for f in source.fibers):
                raise ValueError("a branching fiber must contain a single Morse saddle")
            tree = source.tree
        else:
            raise ValueError("expected a MorseDiskRibbon or RibbonOrbitTree")  # noqa: TRY004
        return cls(tree.heights, tree.edges, tree.boundary, tree.orientation)

    def to_ribbon(self) -> MorseDiskRibbon:
        """Realize each saddle by a planar bouquet with fixed local dart numbering.

        The minority height side uses walk (0,2). Band index order assigns
        the other two bands to (1,) and (3,); their exchange is a half turn.
        This recovers a representative up to oriented ribbon isomorphism
        with attachments to whole boundary walks.
        """
        from .disk_ribbon import MorseDiskRibbon
        from .ribbon_graph import RibbonGraph
        from .ribbon_orbit import BandAttachment, CriticalRibbonFiber

        bouquet = RibbonGraph(alpha=(1, 0, 3, 2), sigma=(1, 2, 3, 0))
        fibers = []
        for vertex, ports in enumerate(self.neighbors):
            if len(ports) != 3:
                continue
            lower = [band for _, band in ports if self.edges[band][1] == vertex]
            upper = [band for _, band in ports if self.edges[band][0] == vertex]
            single, pair = (lower, upper) if len(lower) == 1 else (upper, lower)
            attachments = (BandAttachment(single[0], 0), BandAttachment(pair[0], 1),
                           BandAttachment(pair[1], 3))
            fibers.append(CriticalRibbonFiber(vertex, bouquet, attachments))
        return MorseDiskRibbon(self.heights, self.edges, self.boundary,
                               self.orientation, tuple(fibers))

    def decode_cut_word(self, band: int) -> str:
        """Cut a regular band, then read its two components in (B_minus, B_plus) order."""
        if type(band) is not int or not 0 <= band < len(self.edges):
            raise ValueError("cut band must be a valid integer band index")
        low, high = self.edges[band]
        traversal = [(low, band), (high, band)]
        for vertex, incoming in traversal:
            traversal.extend((other, edge) for other, edge in self.neighbors[vertex]
                             if edge != incoming)

        words: dict[int, tuple[str, str]] = {}
        for vertex, incoming in reversed(traversal):
            on_high_side = self.edges[incoming][1] == vertex
            sign = "+" if on_high_side == (self.orientation == 1) else "-"
            children = [words.pop(other) for other, edge in self.neighbors[vertex]
                        if edge != incoming]
            if not children:
                word = f"beta_{sign}{{}}" if vertex == self.boundary else f"sigma_{sign}"
            elif len(children) == 1:
                word = children[0][1]
            elif children[0][0] == children[1][0]:
                first, second = sorted(word for _, word in children)
                word = f"b{sign}{sign}{{{first},{second}}}"
            else:
                same, opposite = children
                if same[0] != sign:
                    same, opposite = opposite, same
                word = f"b{sign}{opposite[0]}({same[1]},{opposite[1]})"
            words[vertex] = sign, word
        minus, plus = (low, high) if self.orientation == 1 else (high, low)
        return f"b_empty({words[minus][1]},{words[plus][1]})"

    def decode_boundary_cut_word(self) -> str:
        """Cut the unique band incident to the marked physical boundary."""
        _, band = self.neighbors[self.boundary][0]
        return self.decode_cut_word(band)

    def to_dict(self) -> dict:
        return {
            "schema": "disk-pcot-v1",
            "heights": [str(h) for h in self.heights],
            "edges": [list(edge) for edge in self.edges],
            "boundary": self.boundary,
            "orientation": self.orientation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DiskPCOT:
        keys = {"schema", "heights", "edges", "boundary", "orientation"}
        if type(data) is not dict or set(data) != keys or data["schema"] != "disk-pcot-v1":
            raise ValueError("expected complete disk-pcot-v1 schema")
        if type(data["edges"]) is not list or any(type(e) is not list for e in data["edges"]):
            raise ValueError("serialized edges must be a list of endpoint lists")
        return cls(read_height_strings(data["heights"]), data["edges"],
                   data["boundary"], data["orientation"])
