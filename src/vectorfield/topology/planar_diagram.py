"""Recover a guide word from the incidence of an oriented planar saddle diagram.

The input records nested *regions*, oriented periodic bands, the outside
strip order, and the paired boundary-saddle endpoints in counterclockwise
order around the bounded obstacle (or around the disk, for its outer rim).
The two endpoints of a chord name its enclosed periodic region.
`enter` and `leave` mark the arc that bounds that cap during the CCW scan.
Paired endpoints on different sides of a through-flow are not permitted.
"""

from __future__ import annotations

from .planar_cot import PlanarNode


def _fields(record, *keys):
    if not isinstance(record, dict) or set(record) != set(keys):
        raise ValueError(f"expected fields {', '.join(keys)} in saddle diagram")


def _items(value, label, count=None):
    if not isinstance(value, list) or (count is not None and len(value) != count):
        length = "" if count is None else f" with {count} entries"
        raise ValueError(f"expected {label} to be a list{length}")
    return value


def _sign(record):
    value = record.get("sign")
    if value not in ("+", "-"):
        raise ValueError("band rotation sign must be '+' or '-'")
    return value


def _ordered(items, counterclockwise):
    return tuple(items if counterclockwise else reversed(items))


class _DiagramReader:
    def __init__(self, regions):
        if not isinstance(regions, dict) or any(type(k) is not str or not k for k in regions):
            raise ValueError("regions must be an object indexed by nonempty string IDs")
        self.regions = regions
        self.visited = set()

    def region(self, name):
        if not isinstance(name, str) or name not in self.regions:
            raise ValueError(f"unknown region ID {name!r}")
        if name in self.visited:
            raise ValueError(f"region {name!r} is shared or lies on a cycle")
        self.visited.add(name)
        record = self.regions[name]
        if not isinstance(record, dict):
            raise ValueError(f"invalid record for region {name!r}")  # noqa: TRY004
        sign = _sign(record)
        kind = record.get("kind")
        if kind == "center":
            _fields(record, "kind", "sign")
            return PlanarNode("sigma" + sign)
        if kind == "boundary":
            _fields(record, "kind", "sign", "walk")
            children = self.walk(record["walk"], sign, cyclic=True)
            return PlanarNode("beta" + sign, (children,))
        if kind == "saddle":
            _fields(record, "kind", "sign", "children")
            children = [self.region(c) for c in _items(record["children"], "saddle children", 2)]
            same = [c for c in children if c.kind[-1] == sign]
            if len(same) == 2:
                return PlanarNode("b" + sign * 2, (tuple(children),))
            if not same:
                raise ValueError(f"neither saddle branch has the incoming rotation at {name!r}")
            other = next(c for c in children if c.kind[-1] != sign)
            return PlanarNode("b" + sign + other.kind[-1], (tuple(same), (other,)))
        raise ValueError(f"unknown region kind {kind!r}")

    def walk(self, events, sign, *, cyclic=False, outer_rim=False):
        events = _items(events, "boundary events")
        level = minimum = start = 0
        for i, event in enumerate(events):
            action, name = _items(event, "boundary event", 2)
            if action not in ("enter", "leave") or not isinstance(name, str):
                raise ValueError("expected an enter/leave endpoint with its region ID")
            level += 1 if action == "enter" else -1
            if level < minimum:
                minimum, start = level, i + 1
        if level or (minimum < 0 and not cyclic):
            raise ValueError("boundary walk has unmatched chord endpoints")

        # On a full circle the seam may cut an occupied cap. A lowest prefix
        # places the start on the exposed boundary, possibly inside a run of
        # equivalent such gaps. The resulting top-level list is cyclic.
        groups = [[]]
        stack = []
        for action, name in events[start:] + events[:start]:
            if action == "enter":
                stack.append(name)
                groups.append([])
            else:
                if not stack or stack.pop() != name:
                    raise ValueError("boundary chords cross or their paired IDs disagree")
                depth = len(stack)
                turn = sign if depth % 2 == 0 else ("-" if sign == "+" else "+")
                inside = self.region(name)
                if inside.kind != "B" + turn:
                    raise ValueError(f"region {name!r} has the wrong rotation for its boundary chord")
                # In Fig. 9 a c+ cap numbers its C- children clockwise
                # around the hole, a c- cap its C+ children counterclockwise.
                # A closed disk has its excluded side outside the scanned rim.
                nested = _ordered(groups.pop(), (turn == "-") != outer_rim)
                groups[-1].append(PlanarNode("c" + turn, ((inside,), nested)))
        # Both numbered arcs at a2 run counterclockwise around the obstacle
        # (top C- from right to left, bottom C+ from left to right). On a
        # periodic boundary the top-level sequence follows the signed cycle.
        return _ordered(groups[0], not cyclic or (sign == "+") != outer_rim)

    def root(self, record):
        if not isinstance(record, dict):
            raise ValueError("expected an oriented saddle-diagram root")  # noqa: TRY004
        kind = record.get("kind")
        if kind == "plane":
            _fields(record, "kind", "strips")
            strips = []
            for strip in _items(record["strips"], "strips"):
                if isinstance(strip, dict) and set(strip) == {"loop"}:
                    child = self.region(strip["loop"])
                    strips.append(PlanarNode("a" + child.kind[-1], ((child,),)))
                else:
                    _fields(strip, "positive", "negative")
                    plus = self.walk(strip["positive"], "+")
                    minus = self.walk(strip["negative"], "-")
                    strips.append(PlanarNode("a2", (plus, minus)))
            return PlanarNode("a_empty", (tuple(strips),))
        if kind == "sphere":
            _fields(record, "kind", "sides")
            children = [self.region(c) for c in _items(record["sides"], "cut sides", 2)]
            if children[0].kind == "B-":
                children.reverse()
            return PlanarNode("b_empty", tuple((c,) for c in children))
        if kind == "open_disk":
            _fields(record, "kind", "region")
            child = self.region(record["region"])
            return PlanarNode("b_empty" + child.kind[-1], ((child,),))
        if kind == "closed_disk":
            _fields(record, "kind", "sign", "region", "walk")
            # In Fig. 8 the physical outer rim of beta_empty- runs CCW.
            root_sign = "-" if _sign(record) == "+" else "+"
            interior = self.region(record["region"])
            branches = self.walk(record["walk"], root_sign, cyclic=True, outer_rim=True)
            return PlanarNode("beta_empty" + root_sign, ((interior,), branches))
        raise ValueError(f"unknown saddle-diagram root kind {kind!r}")


def decode_planar_diagram(data: dict) -> PlanarNode:
    """Peel a finite, already traced oriented saddle diagram into a typed word."""
    _fields(data, "schema", "regions", "root")
    if data["schema"] != "planar-saddle-diagram-v1":
        raise ValueError("expected a planar-saddle-diagram-v1 document")
    reader = _DiagramReader(data["regions"])
    root = reader.root(data["root"])
    if reader.visited != set(reader.regions):
        missing = sorted(set(reader.regions) - reader.visited)
        raise ValueError(f"unreachable regions in saddle diagram: {', '.join(missing)}")
    return root


def figure10_diagram() -> dict:
    """Incidence and rotations of the four centers and two strips in Figure 10."""
    return {
        "schema": "planar-saddle-diagram-v1",
        "root": {"kind": "plane", "strips": [
            {"positive": [], "negative": [
                ["enter", "double"], ["enter", "lower-center"],
                ["leave", "lower-center"], ["leave", "double"],
            ]},
            {"loop": "upper-center"},
        ]},
        "regions": {
            "double": {"kind": "saddle", "sign": "-", "children": ["left", "right"]},
            "left": {"kind": "center", "sign": "-"},
            "right": {"kind": "center", "sign": "-"},
            "lower-center": {"kind": "center", "sign": "+"},
            "upper-center": {"kind": "center", "sign": "+"},
        },
    }
