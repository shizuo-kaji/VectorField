"""Attach oriented critical-fiber ribbons to the existing disk orbit tree.

This is a validated, lossless carrier for known analytic examples. It is not
a sampled-field extractor or a stable PCOT distance. The scope is genus-zero
Morse saddle fibers in disk multiwell flows; periodic orbit graphs require a
different global carrier. A ribbon's boundary is a regular-band attachment,
not necessarily a physical boundary of the original flow domain.
"""

from __future__ import annotations

from dataclasses import dataclass

from .orbit_tree import OrbitTree
from .ribbon_graph import RibbonGraph


def validate_morse_boundary_sides(ribbon: RibbonGraph, sides: tuple[int, ...]) -> None:
    """Check a necessary local Hamiltonian condition, not full realizability.

Boundary walks use phi = sigma o alpha. The sector immediately after dart
``d`` at its vertex belongs to the walk containing ``alpha[d]``. Above/below
critical-height signs must alternate around every ordinary Morse saddle.
"""
    boundaries = ribbon.boundary_cycles()
    if len(sides) != len(boundaries) or any(type(s) is not int or s not in (-1, 1) for s in sides):
        raise ValueError("one above/below sign is required per ribbon boundary")
    side_at = {d: side for walk, side in zip(boundaries, sides) for d in walk}
    for vertex in ribbon.vertex_cycles():
        if len(vertex) != 4:
            raise ValueError("this adapter requires four-valent Morse saddles")
        sectors = [side_at[ribbon.alpha[d]] for d in vertex]
        if any(sectors[i] == sectors[(i + 1) % 4] for i in range(4)):
            raise ValueError("Hamiltonian above/below sectors must alternate")


@dataclass(frozen=True)
class BandAttachment:
    """Tree-edge index and a dart representing an entire ribbon boundary walk."""

    band: int
    boundary_dart: int

    def __post_init__(self) -> None:
        if any(type(x) is not int or x < 0 for x in (self.band, self.boundary_dart)):
            raise ValueError("attachment references must be nonnegative integers")


@dataclass(frozen=True)
class CriticalRibbonFiber:
    vertex: int
    ribbon: RibbonGraph
    attachments: tuple[BandAttachment, ...]

    def __post_init__(self) -> None:
        if type(self.vertex) is not int or self.vertex < 0:
            raise ValueError("fiber vertex must be a nonnegative integer")
        if not isinstance(self.ribbon, RibbonGraph):
            raise ValueError("fiber must contain a RibbonGraph")  # noqa: TRY004
        object.__setattr__(self, "attachments", tuple(self.attachments))
        if any(not isinstance(a, BandAttachment) for a in self.attachments):
            raise ValueError("expected BandAttachment records")

    def relabel_darts(self, old_to_new: tuple[int, ...]) -> CriticalRibbonFiber:
        ribbon = self.ribbon.relabel(old_to_new)
        return CriticalRibbonFiber(self.vertex, ribbon, tuple(
            BandAttachment(a.band, old_to_new[a.boundary_dart]) for a in self.attachments
        ))

    def bands_by_walk(self, incident_bands: set[int], band_count: int) -> tuple[int, ...]:
        """Resolve representative darts to whole boundary walks and verify the bijection."""
        walks = self.ribbon.boundary_cycles()
        boundary_of = {d: i for i, walk in enumerate(walks) for d in walk}
        assigned: dict[int, int] = {}
        used_bands: set[int] = set()
        for attachment in self.attachments:
            if attachment.band >= band_count or attachment.boundary_dart not in boundary_of:
                raise ValueError("attachment references an absent band or dart")
            if attachment.band not in incident_bands:
                raise ValueError("attached band is not incident to the critical fiber")
            boundary = boundary_of[attachment.boundary_dart]
            if boundary in assigned or attachment.band in used_bands:
                raise ValueError("boundaries and incident bands must be attached exactly once")
            assigned[boundary] = attachment.band
            used_bands.add(attachment.band)
        if used_bands != incident_bands or len(assigned) != len(walks):
            raise ValueError("every boundary and every incident band needs an attachment")
        return tuple(assigned[i] for i in range(len(walks)))

    def to_dict(self) -> dict:
        return {
            "vertex": self.vertex, "ribbon": self.ribbon.to_dict(),
            "attachments": [{"band": a.band, "boundary_dart": a.boundary_dart}
                            for a in self.attachments],
        }

    @classmethod
    def from_dict(cls, record: dict) -> CriticalRibbonFiber:
        if (type(record) is not dict or set(record) != {"vertex", "ribbon", "attachments"}
                or type(record["attachments"]) is not list):
            raise ValueError("invalid critical-fiber record")
        attachments = []
        for a in record["attachments"]:
            if type(a) is not dict or set(a) != {"band", "boundary_dart"}:
                raise ValueError("invalid attachment record")
            attachments.append(BandAttachment(a["band"], a["boundary_dart"]))
        return cls(record["vertex"], RibbonGraph.from_dict(record["ribbon"]), tuple(attachments))


@dataclass(frozen=True)
class RibbonOrbitTree:
    """Exact tree plus local ribbon fibers; no precomputed COT words are stored."""

    tree: OrbitTree
    fibers: tuple[CriticalRibbonFiber, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.tree, OrbitTree):
            raise ValueError("expected an OrbitTree")  # noqa: TRY004
        object.__setattr__(self, "fibers", tuple(self.fibers))
        if any(not isinstance(f, CriticalRibbonFiber) for f in self.fibers):
            raise ValueError("expected CriticalRibbonFiber records")
        self.validate()

    def boundary_sides(self, fiber: CriticalRibbonFiber) -> tuple[int, ...]:
        """Boundary order follows ribbon.boundary_cycles(); -1 below, +1 above."""
        incident = {i for i, e in enumerate(self.tree.edges) if fiber.vertex in e}
        bands = fiber.bands_by_walk(incident, len(self.tree.edges))
        return tuple(1 if self.tree.edges[i][0] == fiber.vertex else -1 for i in bands)

    def validate(self) -> None:
        expected = {v for v, kids in enumerate(self.tree.children) if len(kids) >= 2}
        actual = [f.vertex for f in self.fibers]
        if len(set(actual)) != len(actual) or set(actual) != expected:
            raise ValueError("provide exactly one ribbon for each branching tree vertex")
        for fiber in self.fibers:
            ribbon = fiber.ribbon
            if len(ribbon.connected_components()) != 1:
                raise ValueError("a critical-level component must have a connected ribbon")
            # The existing global carrier describes a disk. A higher-genus
            # local thickening cannot be silently attached to this carrier.
            chi = len(ribbon.vertex_cycles()) - len(ribbon.alpha) // 2
            boundaries = len(ribbon.boundary_cycles())
            if 2 - boundaries - chi != 0:
                raise ValueError("disk multiwell fibers must have genus zero")
            validate_morse_boundary_sides(ribbon, self.boundary_sides(fiber))

    def decode_interior_word(self) -> str:
        """Use the established restricted sigma/b decoder after ribbon validation.

        This does not add a formal boundary root or general COT families.
        Nonbinary simultaneous fibers remain representable but undecodable
        by the existing stable binary-multiwell word convention.
        """
        return self.tree.decode_interior_word()

    def decode_cut_word(self, band: int) -> str:
        """Read the full cut-root word when all critical fibers are single saddles."""
        from .disk_ribbon import MorseDiskRibbon

        disk = MorseDiskRibbon(self.tree.heights, self.tree.edges, self.tree.boundary,
                               self.tree.orientation, self.fibers)
        return disk.decode_cut_word(band)

    def to_dict(self) -> dict:
        return {
            "schema": "ribbon-orbit-tree-v1",
            "tree": self.tree.to_dict(),
            "fibers": [f.to_dict() for f in self.fibers],
        }

    @classmethod
    def from_dict(cls, data: dict) -> RibbonOrbitTree:
        if type(data) is not dict or set(data) != {"schema", "tree", "fibers"} or data["schema"] != "ribbon-orbit-tree-v1":
            raise ValueError("expected complete ribbon-orbit-tree-v1 schema")
        if type(data["fibers"]) is not list:
            raise ValueError("fibers must be a list")
        fibers = tuple(CriticalRibbonFiber.from_dict(f) for f in data["fibers"])
        return cls(OrbitTree.from_dict(data["tree"]), fibers)

    def compact_records(self) -> list[dict]:
        """Overview records derived from the main carrier; not lossless ML vectors."""
        records = []
        for fiber in self.fibers:
            walks = fiber.ribbon.boundary_cycles()
            band_at = {d: a.band for a in fiber.attachments for walk in walks
                       if a.boundary_dart in walk for d in walk}
            records.append({
                "height": str(self.tree.heights[fiber.vertex]),
                "saddles": len(fiber.ribbon.vertex_cycles()),
                "boundary_count": len(walks),
                "genus": 0,
                "boundary_sides": list(self.boundary_sides(fiber)),
                "boundary_bands": [band_at[walk[0]] for walk in walks],
            })
        return records
