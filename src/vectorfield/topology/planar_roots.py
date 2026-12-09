"""Figure 8 root identities and conversion of the regular-boundary disk carrier."""

from .disk_pcot import DiskPCOT
from .planar_cot import PlanarNode, parse_planar_word


def _cut_root(first: PlanarNode, second: PlanarNode) -> PlanarNode:
    """Place the two signed B regions in the order of Figure 7."""
    plus, minus = (first, second) if first.kind == "B+" else (second, first)
    return PlanarNode("b_empty", ((plus,), (minus,)))


def expand_root(word: PlanarNode) -> PlanarNode:
    """Expand a signed open- or closed-disk root at its adjacent regular cut.

    An open disk's opposite port is the compactifying center. A closed
    disk's marked boundary contributes a beta node and its entire cyclic
    port. The two general roots already have the form used in §4.
    """
    if not isinstance(word, PlanarNode) or word.kind != "root":
        raise ValueError("expected a rooted planar COT word")
    if word.symbol in ("a_empty", "b_empty"):
        return word
    inside, = word.slots[0]
    if word.symbol.startswith("beta_empty"):
        boundary = PlanarNode("beta" + word.symbol[-1], (word.slots[1],))
        return _cut_root(boundary, inside)
    opposite = "-" if inside.kind == "B+" else "+"
    return _cut_root(PlanarNode("sigma" + opposite), inside)


def disk_word(disk: DiskPCOT, band: int | None = None) -> PlanarNode:
    """Decode the physical-boundary root, or the guide cut root at a chosen band."""
    if not isinstance(disk, DiskPCOT):
        raise ValueError("expected a DiskPCOT")  # noqa: TRY004
    if band is not None:
        return parse_planar_word(disk.decode_cut_word(band))

    cut = parse_planar_word(disk.decode_boundary_cut_word())
    ((plus,), (minus,)) = cut.slots
    # This cut is incident to the disk's unique physical boundary. The
    # center side may also be a leaf, so identify the marked side by type.
    boundary, inside = (plus, minus) if plus.symbol == "beta+" else (minus, plus)
    return PlanarNode("beta_empty" + boundary.symbol[-1], ((inside,), boundary.slots[0]))
