"""Portable fully specified PsiClone terms and height-witnessed disk lifts."""

from __future__ import annotations

import re
from collections.abc import Mapping

from .disk_pcot import DiskPCOT
from .orbit_tree import Scalar, exact_height
from .planar_cot import PlanarNode, parse_planar_word, slot_types

_LEGACY_SYMBOLS = {"a0": "a_empty", "a2": "a2"}
for _sign in "+-":
    _LEGACY_SYMBOLS.update({
        "a" + _sign: "a" + _sign, "c" + _sign: "c" + _sign,
        "s" + _sign: "sigma" + _sign, "B" + _sign: "beta" + _sign,
        **{"b" + _sign + t: "b" + _sign + t for t in "+-"},
    })
_EXPORT = {v: k for k, v in _LEGACY_SYMBOLS.items()}
_TOKEN = re.compile(r"a0|a2|[acsB][+-]|b[+-][+-]|L[+-]?|[(){},.]|\S")


def read_psiclone_word(text: str, *, abbreviated: bool = False) -> PlanarNode:
    """Read an a0 root or signed B subtree in the documented subset.

    By default every nonterminal must have explicit ports. Pass abbreviated
    only for a source known to use ordinary PsiClone shorthand: a bare label
    then supplies the grammar's implicit centers and empty lists. A pruned
    display uses some of the same spellings with different meanings.
    """
    if not isinstance(text, str):
        raise TypeError("expected portable PsiClone text")
    tokens = iter(_TOKEN.findall(text))
    token = next(tokens, None)

    def take(expected=None):
        nonlocal token
        value = token
        if value is None or (expected is not None and value != expected):
            raise ValueError(f"expected {expected or 'a symbol'}, found {value!r}")
        token = next(tokens, None)
        return value

    def node():
        label = take()
        if label not in _LEGACY_SYMBOLS:
            raise ValueError(f"unsupported PsiClone symbol {label!r}")
        symbol = _LEGACY_SYMBOLS[label]
        signature = slot_types(symbol)
        if not signature:
            return PlanarNode(symbol)
        if token not in ("(", "{"):
            if abbreviated:
                slots = []
                for kind, order in signature:
                    n = {"pair": 2, "one": 1}.get(order, 0)
                    slots.append((PlanarNode("sigma" + kind[-1]),) * n if n else ())
                return PlanarNode(symbol, tuple(slots))
            raise ValueError(f"{label} needs explicit ports; a pruned label is ambiguous")
        closing = ")" if take() == "(" else "}"
        slots = []
        for index, (kind, order) in enumerate(signature):
            if index:
                take("." if label[0] in ("b", "c") and token == "." else ",")
            if order == "one":
                children = (node(),)
            elif order == "pair":
                first = node()
                take("." if token == "." else ",")
                children = (first, node())
            elif token in (",", closing):
                children = ()
            elif token in ("L", "L+", "L-"):
                empty = take()
                if len(empty) == 2 and empty[1] != kind[-1]:
                    raise ValueError(f"empty marker {empty!r} disagrees with {kind} port")
                children = ()
            else:
                members = [node()]
                while token == ".":
                    take(".")
                    members.append(node())
                children = tuple(members)
            slots.append(children)
        take(closing)
        return PlanarNode(symbol, tuple(slots))

    term = node()
    if token is not None or term.kind not in ("root", "B-", "B+"):
        raise ValueError("expected a complete PsiClone a0 root or signed B subtree")
    return term


def write_psiclone_word(term: PlanarNode) -> str:
    """Write full portable text, retaining signed terms, slot boundaries and cyclic order."""
    if not isinstance(term, PlanarNode) or term.kind not in ("root", "B-", "B+"):
        raise ValueError("expected a planar root or signed B subtree")

    def render(node):
        if node.symbol not in _EXPORT:
            raise ValueError(f"the portable PsiClone subset has no symbol for {node.symbol!r}")
        label = _EXPORT[node.symbol]
        if not node.slots:
            return label
        parts = []
        for slot, (_, order) in zip(node.slots, slot_types(node.symbol)):
            delimiter = "," if order == "pair" else "."
            parts.append(delimiter.join(render(child) for child in slot))
        braces = node.symbol in ("b++", "b--", "beta+", "beta-")
        opening, closing = ("{", "}") if braces else ("(", ")")
        return label + opening + ",".join(parts) + closing

    return render(term)


def _disk_interior(term: PlanarNode) -> PlanarNode:
    if not isinstance(term, PlanarNode):
        raise TypeError("expected a PlanarNode")
    if term.kind in ("B+", "B-"):
        return term
    if term.symbol in ("b_empty-", "b_empty+"):
        return term.slots[0][0]
    if term.symbol == "b_empty":
        sides = [slot[0] for slot in term.slots]
        boundary_sides = [i for i, side in enumerate(sides)
                          if side.symbol in ("beta+", "beta-") and not side.slots[0]]
        if len(boundary_sides) == 1:
            return sides[1 - boundary_sides[0]]
    raise ValueError("expected a disk interior or a disk root cut at its regular boundary")


def disk_interior_cot(tree: DiskPCOT) -> PlanarNode:
    """Read the interior B term opposite the marked regular boundary."""
    if not isinstance(tree, DiskPCOT):
        raise TypeError("expected DiskPCOT")
    return _disk_interior(parse_planar_word(tree.decode_boundary_cut_word()))


def disk_from_cot(
    term: PlanarNode, *, heights: Mapping[tuple[int, ...], Scalar],
    boundary_height: Scalar, orientation: int,
) -> DiskPCOT:
    """Lift a signed disk interior word using exact measured critical heights.

    Accept the signed interior term, an open disk root or a marked boundary
    cut word. Keys index children of the normalized interior: () is its root,
    (0,) its first child, etc. Only center and simple binary saddle terms
    occur in this class. The caller identifies one regular physical boundary
    and supplies the chart's Hamiltonian orientation. The result is the
    carrier without optional regular subdivisions.
    """
    interior = _disk_interior(term)
    if type(orientation) is not int or orientation not in (-1, 1):
        raise ValueError("orientation must be +1 or -1")
    if not isinstance(heights, Mapping):
        raise TypeError("expected exact heights indexed by normalized child paths")
    if any(type(path) is not tuple or any(type(i) is not int for i in path) for path in heights):
        raise ValueError("height keys must be tuple paths of integer child indices")
    levels = [exact_height(boundary_height)]
    edges = []
    pending = [((), interior, 0)]
    while pending:
        path, term, parent = pending.pop()
        if term.symbol not in ("sigma+", "sigma-", "b++", "b--", "b+-", "b-+"):
            raise ValueError(f"unsupported disk interior constructor {term.symbol!r}")
        if path not in heights:
            raise ValueError(f"missing height witness at normalized child path {path}")
        index = len(levels)
        height = exact_height(heights[path])
        levels.append(height)
        edges.append((index, parent) if height < levels[parent] else (parent, index))
        # In the disk convention a positive symbol is high relative to its
        # parent for orientation +1. Check each path before symmetric children
        # are normalized again by projection.
        if height == levels[parent] or (height > levels[parent]) != (
            (term.kind == "B+") == (orientation == 1)
        ):
            raise ValueError(f"height witness contradicts the circulation sign at {path}")
        children = [child for slot in term.slots for child in slot]
        pending.extend(((*path, i), children[i], index) for i in reversed(range(len(children))))
    if len(levels) - 1 != len(heights):
        raise ValueError("additional height witnesses do not belong to the normalized word")
    return DiskPCOT(tuple(levels), tuple(edges), 0, orientation)
