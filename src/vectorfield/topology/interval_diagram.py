"""Lossless observed interval diagrams for finite Reeb posets.

This module reorganizes an existing finite poset into maximal directed cover
paths.  It does not interpolate a scalar field, fill in a continuous Reeb
graph, extract a periodic-orbit annulus, or define a persistence metric.

A band records EVERY quotient class on its path, all observed heights, and
the original sample members.  Its ``extent`` is only a display range between
the observed endpoint heights: it asserts no observations at intermediate
heights.  This is not yet a birth/death pairing or an interval-decomposition
theorem for COTs.  Degree-(1,1) classes remain in bands and in the full class
inventory, although they do not get separate junction glyphs.  Undirected
cycles and parallel bands are allowed; no tree is imposed.

COT types and cyclic order are explicitly unknown (None) in this version.
Only finite-poset indegrees and outdegrees are measured.  Annotations cannot
be inferred merely from those degrees.

JSON schema ``persistent-cot.interval-diagram/v1`` represents every scalar
with strings inside a tagged object: int/value, rational/numerator/denominator,
or float/hex.  Thus even a JavaScript JSON parser need not round large integer
sample values, and finite floats (including signed zero) round-trip exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Any

from .reeb_order import FiniteReebPoset, Scalar

SCHEMA = "persistent-cot.interval-diagram/v1"


@dataclass(frozen=True)
class Junction:
    """An observed class retained as an endpoint or branching junction."""

    class_id: int
    members: tuple[int, ...]
    height: Scalar
    indegree: int
    outdegree: int
    cot_type: str | None = None
    cyclic_order: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Band:
    """One maximal cover path, including its observed intermediate classes."""

    band_id: int
    class_ids: tuple[int, ...]
    heights: tuple[Scalar, ...]
    members: tuple[tuple[int, ...], ...]
    cot_type: str | None = None

    @property
    def source(self) -> int:
        return self.class_ids[0]

    @property
    def target(self) -> int:
        return self.class_ids[-1]

    @property
    def extent(self) -> tuple[Scalar, Scalar]:
        """Observed endpoint range for display, not a filled interval."""
        return self.heights[0], self.heights[-1]


@dataclass(frozen=True)
class IntervalDiagram:
    """A lossless finite representation with explicit sample provenance.

    The complete quotient order and original-vertex quasi-order can both be
    reconstructed from the bands and ``class_of``.  Class IDs are inherited
    from the input poset; band IDs follow sorted maximal cover paths.
    """

    classes: tuple[tuple[int, ...], ...]
    heights: tuple[Scalar, ...]
    class_of: tuple[int, ...]
    junctions: tuple[Junction, ...]
    bands: tuple[Band, ...]

    def to_poset(self) -> FiniteReebPoset:
        """Reconstruct all original finite relations, including quasi-order."""
        covers: list[tuple[int, int]] = []
        for band in self.bands:
            if len(band.class_ids) < 2:
                raise ValueError("each band must contain at least two observed classes")
            covers.extend(zip(band.class_ids, band.class_ids[1:]))
        poset = _reconstruct_poset(self.classes, self.heights, self.class_of, tuple(covers))
        junctions, bands = _layout(poset)
        # Compare encoded scalars, so int/float distinctions and signed zero
        # in redundant display records cannot silently replace the inventory.
        if (
            [_junction_json(node) for node in self.junctions]
            != [_junction_json(node) for node in junctions]
            or [_band_json(band) for band in self.bands]
            != [_band_json(band) for band in bands]
        ):
            raise ValueError("diagram records must match the canonical maximal cover paths and class inventory")
        return poset

    def to_json_dict(self) -> dict[str, Any]:
        """Return JSON-safe data with exact tagged scalar encodings."""
        self.to_poset()
        return {
            "schema": SCHEMA,
            "classes": [list(members) for members in self.classes],
            "heights": [_encode_scalar(height) for height in self.heights],
            "class_of": list(self.class_of),
            "junctions": [_junction_json(node) for node in self.junctions],
            "bands": [_band_json(band) for band in self.bands],
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> IntervalDiagram:
        """Decode schema v1 and reject inconsistent or invented display data.

        Annotations remain unknown in v1.  Unsupported annotation values,
        redundant edges, noncanonical IDs, or scalar encodings are rejected.
        """
        _keys(data, {"schema", "classes", "heights", "class_of", "junctions", "bands"})
        if data["schema"] != SCHEMA:
            raise ValueError("unsupported interval diagram schema")
        classes = _member_groups(data["classes"])
        heights = tuple(_decode_scalar(value) for value in _list(data["heights"]))
        class_of = _integers(data["class_of"])
        junctions: list[Junction] = []
        for record in _list(data["junctions"]):
            _keys(record, {"class_id", "members", "height", "indegree", "outdegree", "cot_type", "cyclic_order"})
            if record["cot_type"] is not None or record["cyclic_order"] is not None:
                raise ValueError("schema v1 leaves COT type and cyclic order unknown")
            junctions.append(Junction(
                class_id=_integer(record["class_id"]),
                members=_integers(record["members"]),
                height=_decode_scalar(record["height"]),
                indegree=_integer(record["indegree"]),
                outdegree=_integer(record["outdegree"]),
            ))
        bands: list[Band] = []
        for record in _list(data["bands"]):
            _keys(record, {"band_id", "class_ids", "heights", "members", "source", "target", "extent", "cot_type"})
            if record["cot_type"] is not None:
                raise ValueError("schema v1 leaves COT band type unknown")
            band = Band(
                band_id=_integer(record["band_id"]),
                class_ids=_integers(record["class_ids"]),
                heights=tuple(_decode_scalar(value) for value in _list(record["heights"])),
                members=_member_groups(record["members"]),
            )
            if not band.class_ids or not band.heights:
                raise ValueError("band class and height records must be nonempty")
            _integer(record["source"])
            _integer(record["target"])
            if record != _band_json(band):
                raise ValueError("band endpoint and extent records must agree with observed classes")
            bands.append(band)
        result = cls(classes, heights, class_of, tuple(junctions), tuple(bands))
        result.to_poset()
        return result


def interval_diagram(poset: FiniteReebPoset) -> IntervalDiagram:
    """Encode a finite Reeb poset as junctions and observed maximal bands.

    Intermediate class records are retained, rather than silently replaced
    by continuous intervals.  No new height is computed.  The input must be
    a valid canonical FiniteReebPoset as returned by ``discrete_reeb_poset``.
    """
    if not isinstance(poset, FiniteReebPoset):
        raise TypeError("poset must be a FiniteReebPoset")
    reconstructed = _reconstruct_poset(poset.classes, poset.heights, poset.class_of, poset.cover_relations)
    if reconstructed != poset:
        raise ValueError("input must be a canonical finite Reeb poset with consistent complete relations")
    junctions, bands = _layout(poset)
    return IntervalDiagram(poset.classes, poset.heights, poset.class_of, junctions, bands)


def _layout(poset: FiniteReebPoset) -> tuple[tuple[Junction, ...], tuple[Band, ...]]:
    size = len(poset.classes)
    incoming: list[list[int]] = [[] for _ in range(size)]
    outgoing: list[list[int]] = [[] for _ in range(size)]
    for source, target in poset.cover_relations:
        incoming[target].append(source)
        outgoing[source].append(target)
    retained = {vertex for vertex in range(size) if len(incoming[vertex]) != 1 or len(outgoing[vertex]) != 1}
    junctions = tuple(
        Junction(vertex, poset.classes[vertex], poset.heights[vertex], len(incoming[vertex]), len(outgoing[vertex]))
        for vertex in sorted(retained)
    )
    paths: list[tuple[int, ...]] = []
    for start in sorted(retained):
        for following in sorted(outgoing[start]):
            path = [start, following]
            while path[-1] not in retained:
                path.append(outgoing[path[-1]][0])
            paths.append(tuple(path))
    bands = tuple(
        Band(index, path, tuple(poset.heights[vertex] for vertex in path), tuple(poset.classes[vertex] for vertex in path))
        for index, path in enumerate(sorted(paths))
    )
    return junctions, bands


def _reconstruct_poset(
    classes: tuple[tuple[int, ...], ...],
    heights: tuple[Scalar, ...],
    class_of: tuple[int, ...],
    covers: tuple[tuple[int, int], ...],
) -> FiniteReebPoset:
    size = len(classes)
    if size == 0 or len(heights) != size:
        raise ValueError("a nonempty class inventory and one height per class are required")
    for height in heights:
        _encode_scalar(height)
    if any(not members or tuple(sorted(members)) != members for members in classes):
        raise ValueError("classes must have sorted nonempty member tuples")
    if tuple(sorted(classes, key=lambda members: members[0])) != classes:
        raise ValueError("class IDs must follow their smallest original sample index")
    members = tuple(vertex for group in classes for vertex in group)
    if any(type(vertex) is not int for vertex in members) or sorted(members) != list(range(len(members))):
        raise ValueError("classes must partition all original sample indices exactly once")
    if len(class_of) != len(members) or any(type(index) is not int for index in class_of):
        raise ValueError("class_of must assign every original sample to one class")
    if any(class_of[vertex] != index for index, group in enumerate(classes) for vertex in group):
        raise ValueError("class_of does not match class members")

    outgoing: list[set[int]] = [set() for _ in range(size)]
    undirected: list[set[int]] = [set() for _ in range(size)]
    for edge in covers:
        if len(edge) != 2 or any(type(vertex) is not int or not 0 <= vertex < size for vertex in edge):
            raise ValueError("cover endpoints must be valid class IDs")
        source, target = edge
        if not heights[source] < heights[target]:
            raise ValueError("covers must strictly increase the observed height")
        if target in outgoing[source]:
            raise ValueError("each cover edge must occur in exactly one band")
        outgoing[source].add(target)
        undirected[source].add(target)
        undirected[target].add(source)
    reachable: list[set[int]] = []
    for start in range(size):
        seen = {start}
        pending = [start]
        while pending:
            for target in outgoing[pending.pop()]:
                if target not in seen:
                    seen.add(target)
                    pending.append(target)
        reachable.append(seen)
    if any(any(middle != target and target in reachable[middle] for middle in outgoing[source]) for source, target in covers):
        raise ValueError("band edges must be covers, not redundant transitive relations")
    connected = {0}
    pending = [0]
    while pending:
        for neighbor in undirected[pending.pop()]:
            if neighbor not in connected:
                connected.add(neighbor)
                pending.append(neighbor)
    if len(connected) != size:
        raise ValueError("the finite cover graph must be connected")
    order_pairs = tuple((source, target) for source in range(size) for target in sorted(reachable[source]))
    quasiorder_pairs = tuple(
        (source, target)
        for source in range(len(class_of)) for target in range(len(class_of))
        if class_of[target] in reachable[class_of[source]]
    )
    return FiniteReebPoset(
        classes=classes, heights=heights, class_of=class_of,
        order_pairs=order_pairs, cover_relations=tuple(sorted(covers)),
        quasiorder_pairs=quasiorder_pairs, cover_graph_is_tree=len(covers) == size - 1,
    )


def _encode_scalar(value: Scalar) -> dict[str, str]:
    if type(value) is int:
        return {"kind": "int", "value": str(value)}
    if type(value) is Fraction:
        return {"kind": "rational", "numerator": str(value.numerator), "denominator": str(value.denominator)}
    if type(value) is float and isfinite(value):
        return {"kind": "float", "hex": value.hex()}
    raise ValueError("heights must be int, Fraction, or finite float; no coercion is performed")


def _decode_scalar(record: dict[str, str]) -> Scalar:
    if not isinstance(record, dict) or any(not isinstance(value, str) for value in record.values()):
        raise ValueError("a scalar must be a tagged object containing strings")
    try:
        if record.get("kind") == "int":
            _keys(record, {"kind", "value"})
            value: Scalar = int(record["value"])
        elif record.get("kind") == "rational":
            _keys(record, {"kind", "numerator", "denominator"})
            value = Fraction(int(record["numerator"]), int(record["denominator"]))
        elif record.get("kind") == "float":
            _keys(record, {"kind", "hex"})
            value = float.fromhex(record["hex"])
        else:
            raise ValueError("unsupported scalar tag")
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("invalid scalar encoding") from exc
    if _encode_scalar(value) != record:
        raise ValueError("scalar encodings must use canonical exact strings")
    return value


def _junction_json(node: Junction) -> dict[str, Any]:
    return {
        "class_id": node.class_id, "members": list(node.members),
        "height": _encode_scalar(node.height), "indegree": node.indegree,
        "outdegree": node.outdegree, "cot_type": node.cot_type,
        "cyclic_order": None if node.cyclic_order is None else list(node.cyclic_order),
    }


def _band_json(band: Band) -> dict[str, Any]:
    return {
        "band_id": band.band_id, "class_ids": list(band.class_ids),
        "heights": [_encode_scalar(height) for height in band.heights],
        "members": [list(group) for group in band.members],
        "source": band.source, "target": band.target,
        "extent": [_encode_scalar(height) for height in band.extent],
        "cot_type": band.cot_type,
    }


def _keys(value: Any, keys: set[str]) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"expected exactly these object keys: {sorted(keys)}")


def _list(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError("JSON sequence fields must be arrays")  # noqa: TRY004
    return value


def _integer(value: Any) -> int:
    if type(value) is not int:
        raise ValueError("class, member, and band IDs and degrees must be integers")
    return value


def _integers(value: Any) -> tuple[int, ...]:
    return tuple(_integer(item) for item in _list(value))


def _member_groups(value: Any) -> tuple[tuple[int, ...], ...]:
    return tuple(_integers(group) for group in _list(value))
