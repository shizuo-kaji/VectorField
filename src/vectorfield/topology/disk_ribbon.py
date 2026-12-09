"""Rooted COT words for known oriented Morse disks with a regular boundary.

The orbit bands form a tree. Interior leaves are nondegenerate centers and
each critical ribbon is a single four-valent saddle with two homoclinic
loops. These are geometric assumptions on the source. Input consists only
of exact heights, directed incidence, a marked boundary, orientation and
attached ribbons. No cut or COT symbols belong to the serialized object.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .disk_pcot import DiskPCOT
from .orbit_tree import Scalar, read_height_strings
from .ribbon_orbit import CriticalRibbonFiber, validate_morse_boundary_sides


@dataclass(frozen=True)
class MorseDiskRibbon:
    """One regular periodic boundary, with interior minima and/or maxima.

    Bands point from low to high. Their positions in the supplied edge list
    are the IDs used by attachments and cuts. Orientation +1 means
    X_H=(H_y,-H_x) in a positively oriented chart; -1 reverses time.
    """

    heights: tuple[Scalar, ...]
    edges: tuple[tuple[int, int], ...]
    boundary: int
    orientation: int
    fibers: tuple[CriticalRibbonFiber, ...]
    _pcot: DiskPCOT = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        disk = DiskPCOT(self.heights, self.edges, self.boundary, self.orientation)
        try:
            fibers = tuple(self.fibers)
        except TypeError as exc:
            raise ValueError("expected a finite collection of fibers") from exc
        saddles = {v for v, ports in enumerate(disk.neighbors) if len(ports) == 3}
        if (any(not isinstance(f, CriticalRibbonFiber) for f in fibers)
                or len(fibers) != len(saddles) or {f.vertex for f in fibers} != saddles):
            raise ValueError("provide exactly one ribbon for each trivalent saddle vertex")
        for fiber in fibers:
            v = fiber.vertex
            ribbon = fiber.ribbon
            walks = ribbon.boundary_cycles()
            if len(ribbon.alpha) != 4 or len(ribbon.vertex_cycles()) != 1 or len(walks) != 3:
                raise ValueError("expected one four-valent genus-zero saddle per ribbon")
            bands = fiber.bands_by_walk({band for _, band in disk.neighbors[v]}, len(disk.edges))
            sides = tuple(1 if disk.edges[band][0] == v else -1 for band in bands)
            validate_morse_boundary_sides(ribbon, sides)

        object.__setattr__(self, "heights", disk.heights)
        object.__setattr__(self, "edges", disk.edges)
        object.__setattr__(self, "fibers", fibers)
        object.__setattr__(self, "_pcot", disk)

    def decode_cut_word(self, band: int) -> str:
        """Read both sides of a regular cut after validating the attached ribbons."""
        return self._pcot.decode_cut_word(band)

    def decode_boundary_cut_word(self) -> str:
        """Choose the regular band incident to this disk's unique physical boundary."""
        return self._pcot.decode_boundary_cut_word()

    def to_dict(self) -> dict:
        return {
            "schema": "morse-disk-ribbon-v1",
            "heights": [str(h) for h in self.heights],
            "edges": [list(edge) for edge in self.edges],
            "boundary": self.boundary,
            "orientation": self.orientation,
            "fibers": [f.to_dict() for f in self.fibers],
        }

    @classmethod
    def from_dict(cls, data: dict) -> MorseDiskRibbon:
        keys = {"schema", "heights", "edges", "boundary", "orientation", "fibers"}
        if type(data) is not dict or set(data) != keys or data["schema"] != "morse-disk-ribbon-v1":
            raise ValueError("expected complete morse-disk-ribbon-v1 schema")
        if type(data["edges"]) is not list or type(data["fibers"]) is not list:
            raise ValueError("serialized edges and fibers must be lists")
        fibers = tuple(CriticalRibbonFiber.from_dict(f) for f in data["fibers"])
        return cls(read_height_strings(data["heights"]), data["edges"], data["boundary"],
                   data["orientation"], fibers)
