"""Typed, rooted planar COT words from Yokoyama's January 2021 user guide.

Each port holds a tuple of children. A singular B port has one child, while
A and C lists can be empty. In Figure 9, c_s belongs to C_s and contains an
oppositely signed C list; Figure 10 and the transition formulas agree. The
two C substitution lines on pages 4 and 6 print the opposite assignment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _opposite(sign: str) -> str:
    return "-" if sign == "+" else "+"


# Symbol -> (output type, ordered port specifications).
_GRAMMAR = {
    "a_empty": ("root", (("A", "linear"),)),
    "b_empty": ("root", (("B+", "one"), ("B-", "one"))),
    "a2": ("A", (("C+", "linear"), ("C-", "linear"))),
}
for _s in "+-":
    _t = _opposite(_s)
    _b, _c = "B" + _s, "C" + _s
    _GRAMMAR.update({
        "b_empty" + _s: ("root", ((_b, "one"),)),
        "beta_empty" + _s: ("root", (("B" + _t, "one"), (_c, "cyclic"))),
        "a" + _s: ("A", ((_b, "one"),)),
        "b" + _s + _s: (_b, ((_b, "pair"),)),
        "b" + _s + _t: (_b, ((_b, "one"), ("B" + _t, "one"))),
        "sigma" + _s: (_b, ()),
        "beta" + _s: (_b, ((_c, "cyclic"),)),
        "c" + _s: (_c, ((_b, "one"), ("C" + _t, "linear"))),
    })


def slot_types(symbol: str) -> tuple[tuple[str, str], ...]:
    """Return (child type, cardinality/order) for each port of a guide symbol."""
    if not isinstance(symbol, str) or symbol not in _GRAMMAR:
        raise ValueError(f"unknown planar COT symbol {symbol!r}")
    return _GRAMMAR[symbol][1]


def _least_rotation(children: tuple[PlanarNode, ...]) -> tuple[PlanarNode, ...]:
    """Find the least cyclic rotation using linear many key comparisons."""
    n = len(children)
    if n < 2:
        return children
    keys = tuple(c.word() for c in children) * 2
    i, j, offset = 0, 1, 0
    while i < n and j < n and offset < n:
        left, right = keys[i + offset], keys[j + offset]
        if left == right:
            offset += 1
            continue
        if left > right:
            i = max(i + offset + 1, j + 1)
        else:
            j = max(j + offset + 1, i + 1)
        offset = 0
    start = min(i, j)
    return children[start:] + children[:start]


@dataclass(frozen=True)
class PlanarNode:
    """A validated COT constructor. Cyclic lists compare up to rotation."""

    symbol: str
    slots: tuple[tuple[PlanarNode, ...], ...] = ()

    def __post_init__(self):
        signature = slot_types(self.symbol)
        if not isinstance(self.slots, (list, tuple)) or len(self.slots) != len(signature):
            raise ValueError(f"{self.symbol} requires {len(signature)} ports")
        normalized = []
        for slot, (kind, order) in zip(self.slots, signature):
            if not isinstance(slot, (list, tuple)):
                raise ValueError(f"{self.symbol}: each port must contain a list of children")  # noqa: TRY004
            if (order == "one" and len(slot) != 1) or (order == "pair" and len(slot) != 2):
                raise ValueError(f"{self.symbol}: wrong number of children at {kind} port")
            if any(not isinstance(child, PlanarNode) or child.kind != kind for child in slot):
                raise ValueError(f"{self.symbol} requires {kind} children at this port")
            children = tuple(slot)
            if order in ("pair", "cyclic"):
                children = _least_rotation(children)
            normalized.append(children)
        object.__setattr__(self, "slots", tuple(normalized))

    @property
    def kind(self) -> str:
        return _GRAMMAR[self.symbol][0]

    def word(self, abbreviated: bool = False) -> str:
        """Render a complete word, optionally omitting centers as in Figure 10."""
        symbol = self.symbol
        if not self.slots:
            return symbol
        if abbreviated and symbol in ("b++", "b--", "b+-", "b-+", "a+", "a-", "b_empty+", "b_empty-"):
            visible = [child for slot in self.slots for child in slot if not child.symbol.startswith("sigma")]
            if not visible:
                return symbol
            if len(visible) == 1:
                child = visible[0].word(abbreviated)
                return symbol + "{" + child + "}" if symbol in ("b++", "b--") else f"{symbol}({child})"
        if symbol in ("b++", "b--"):
            return symbol + "{" + ",".join(child.word(abbreviated) for child in self.slots[0]) + "}"
        lists = ["·".join(child.word(abbreviated) for child in slot) for slot in self.slots]
        if symbol == "a_empty":
            if abbreviated and lists[0]:
                return lists[0]
            return f"a_empty({lists[0]})"
        if symbol == "a2":
            if abbreviated:
                used = ",".join(part for part in lists if part)
                return f"a2({used})" if used else "a2"
            return f"a2([{lists[0]}],[{lists[1]}])"
        if symbol in ("beta+", "beta-"):
            return symbol + "{" + lists[0] + "}"
        if symbol in ("beta_empty+", "beta_empty-"):
            return f"{symbol}({lists[0]},{{{lists[1]}}})"
        if symbol in ("c+", "c-"):
            if abbreviated and not lists[1]:
                return symbol if self.slots[0][0].symbol.startswith("sigma") else f"{symbol}({lists[0]})"
            tail = lists[1] if abbreviated else f"[{lists[1]}]"
            return f"{symbol}({lists[0]},{tail})"
        return f"{symbol}({','.join(lists)})"

    def to_dict(self) -> dict:
        """Serialize a complete rooted term, retaining the boundaries between ports."""
        if self.kind != "root":
            raise ValueError("a planar-cot-v1 document requires a guide root")

        def encode(node):
            return {"symbol": node.symbol, "slots": [[encode(c) for c in s] for s in node.slots]}

        return {"schema": "planar-cot-v1", "root": encode(self)}

    @classmethod
    def from_dict(cls, data: dict) -> PlanarNode:
        if (not isinstance(data, dict) or set(data) != {"schema", "root"}
                or data["schema"] != "planar-cot-v1"):
            raise ValueError("expected a planar-cot-v1 document")

        def decode(record):
            if (not isinstance(record, dict) or set(record) != {"symbol", "slots"}
                    or not isinstance(record["slots"], list)
                    or any(not isinstance(slot, list) for slot in record["slots"])):
                raise ValueError("expected a node with a symbol and a list of child lists")
            return cls(record["symbol"], tuple(tuple(decode(c) for c in s) for s in record["slots"]))

        root = decode(data["root"])
        if root.kind != "root":
            raise ValueError("a planar-cot-v1 document requires a guide root")
        return root


def _term(symbol, parts, bare):
    """Expand the shorthand for centers, omitted empty lists and disk aliases."""
    if symbol.startswith("sigma_empty") and symbol[-1] in "+-":
        symbol = "b_empty" + _opposite(symbol[-1]) if symbol[:-1] == "sigma_empty" else symbol
    signature = slot_types(symbol)
    if symbol in ("a_empty", "beta+", "beta-", "b++", "b--"):
        children = tuple(child for group in parts for child in group)
        if symbol in ("b++", "b--") and (bare or len(children) == 1):
            children += (PlanarNode("sigma" + symbol[-1]),) * (2 - len(children))
        return PlanarNode(symbol, (children,))
    if symbol == "a2" and len(parts) < 2:
        items = parts[0] if parts else ()
        if items and items[0].kind == "C-":
            parts = [(), items]
        else:
            parts = [items, ()]
    elif symbol in ("c+", "c-") and len(parts) < 2:
        inside = parts[0] if parts else (PlanarNode("sigma" + symbol[-1]),)
        parts = [inside, ()]
    elif bare and symbol in ("b+-", "b-+", "a+", "a-", "b_empty+", "b_empty-"):
        parts = [(PlanarNode("sigma" + kind[-1]),) for kind, _ in signature]
    elif symbol in ("b+-", "b-+") and len(parts) == 1 and len(parts[0]) == 1:
        child = parts[0][0]
        if child.kind not in ("B+", "B-"):
            raise ValueError(f"{symbol} requires B children")
        parts = [(child,) if kind == child.kind else (PlanarNode("sigma" + kind[-1]),)
                 for kind, _ in signature]
    elif symbol == "b_empty" and len(parts) == 2 and len(parts[0]) == 1 and parts[0][0].kind == "B-":
        # DiskPCOT cut words place the negative subtree first.
        parts = parts[::-1]
    return PlanarNode(symbol, tuple(parts))


class _WordReader:
    def __init__(self, text):
        text = (text.replace("−", "-").replace("σ", "sigma").replace("β", "beta")
                .replace("∅", "_empty").replace("_+", "+").replace("_-", "-"))
        self.tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_+-]*|[^\s]", text)
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected=None):
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise ValueError(f"expected {expected or 'a symbol'}, found {token or 'end of word'}")
        self.pos += 1
        return token

    def sequence(self, separators):
        nodes = [self.node()]
        while self.peek() in separators:
            self.take()
            nodes.append(self.node())
        return tuple(nodes)

    def argument(self):
        token = self.peek()
        if token not in ("[", "{"):
            return self.sequence((".", "·"))
        self.take()
        end = "]" if token == "[" else "}"
        nodes = () if self.peek() == end else self.sequence((".", "·", ","))
        self.take(end)
        return nodes

    def node(self):
        symbol = self.take()
        opening = self.peek()
        bare = opening not in ("(", "{")
        parts = []
        if not bare:
            if opening == "{" and symbol not in ("b++", "b--", "beta+", "beta-"):
                raise ValueError(f"{symbol} requires ordered arguments in parentheses")
            self.take()
            end = ")" if opening == "(" else "}"
            if self.peek() != end:
                parts.append(self.argument())
                while self.peek() == ",":
                    self.take()
                    parts.append(self.argument())
            self.take(end)
        return _term(symbol, parts, bare)


def parse_planar_word(text: str) -> PlanarNode:
    """Read a full guide word or an abbreviated dot-separated outer A list.

    Signed sigma_empty aliases use Figure 8: sigma_empty- is b_empty+.
    C lists in a2 may be enclosed in [] to express both empty ports explicitly.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected a non-empty planar COT word")
    reader = _WordReader(text)
    nodes = reader.sequence(("·", "."))
    if reader.peek() is not None:
        raise ValueError(f"unexpected trailing token {reader.peek()!r}")
    if len(nodes) == 1 and nodes[0].kind == "root":
        return nodes[0]
    return PlanarNode("a_empty", (nodes,))


def figure10() -> PlanarNode:
    """The labeled saddle diagram in Figure 10 of UGC20210119."""
    from .planar_diagram import decode_planar_diagram, figure10_diagram

    return decode_planar_diagram(figure10_diagram())
