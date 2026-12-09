"""Exact analytic multiwell examples for comparing compact visual displays.

These Hamiltonians are defined analytically as H(x,y)=V(x)+y*y. Their critical
points and merge hierarchy come from the explicitly supplied roots of V', not
from interpolation or extraction from sampled fields. Fraction arithmetic is
used throughout construction. Rendering may evaluate the known polynomial at
floating-point coordinates without changing this exact model.

The bands below are regular orbit-band display envelopes with attachments.
They are not a proved stable barcode, and no formal COT symbols are inferred.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

Number = int | Fraction | float


def _evaluate(coefficients: tuple[Fraction, ...], x: Number) -> Fraction | float:
    value: Fraction | float = Fraction(0)
    for coefficient in reversed(coefficients):
        value = value * x + coefficient
    return value


def _differentiate(coefficients: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(i * coefficient for i, coefficient in enumerate(coefficients) if i)


@dataclass(frozen=True)
class CriticalPoint:
    id: str
    kind: str  # center or saddle for X_H=(2y,-V'(x))
    x: Fraction
    height: Fraction
    second_derivative: Fraction


@dataclass(frozen=True)
class HierarchyNode:
    id: str
    kind: str  # center, junction, or boundary
    height: Fraction
    critical_ids: tuple[str, ...]
    center_ids: tuple[str, ...]
    children: tuple[str, ...]


@dataclass(frozen=True)
class OrbitBand:
    id: str
    source: str
    target: str
    lower: Fraction
    upper: Fraction
    center_ids: tuple[str, ...]


@dataclass(frozen=True)
class VisualExample:
    id: str
    title: str
    coefficients: tuple[Fraction, ...]  # ascending powers: constant, x, x^2, ...
    critical_points: tuple[CriticalPoint, ...]  # left to right in x
    cap: Fraction
    nodes: tuple[HierarchyNode, ...]
    bands: tuple[OrbitBand, ...]
    root_id: str
    description: str

    @property
    def derivative_coefficients(self) -> tuple[Fraction, ...]:
        return _differentiate(self.coefficients)

    @property
    def critical_roots(self) -> tuple[Fraction, ...]:
        return tuple(point.x for point in self.critical_points)

    def potential(self, x: Number) -> Fraction | float:
        """Evaluate the explicitly defined V; rational input stays exact."""
        return _evaluate(self.coefficients, x)

    def derivative(self, x: Number) -> Fraction | float:
        return _evaluate(self.derivative_coefficients, x)

    def hamiltonian(self, x: Number, y: Number) -> Fraction | float:
        return self.potential(x) + y * y

    def vector_field(self, x: Number, y: Number) -> tuple[Number, Number]:
        """The fixed convention X_H=(dH/dy,-dH/dx)."""
        return 2 * y, -self.derivative(x)

    def hierarchy(self) -> dict:
        """Return the rooted attachment tree, with rational heights intact."""
        lookup = {node.id: node for node in self.nodes}

        def visit(node_id: str) -> dict:
            node = lookup[node_id]
            return {
                "id": node.id, "kind": node.kind, "height": node.height,
                "critical_ids": node.critical_ids, "center_ids": node.center_ids,
                "children": tuple(visit(child) for child in node.children),
            }

        return visit(self.root_id)

    def to_dict(self) -> dict:
        """JSON-ready payload: all exact rational numbers are strings."""
        grouped: dict[tuple[Fraction, Fraction], list[str]] = defaultdict(list)
        for band in self.bands:
            grouped[band.lower, band.upper].append(band.id)

        def encode(value):
            if isinstance(value, Fraction):
                return str(value)
            if isinstance(value, dict):
                return {key: encode(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [encode(item) for item in value]
            return value

        return encode({
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "hamiltonian": "V(x)+y^2",
            "coefficient_order": "ascending",
            "coefficients": self.coefficients,
            "derivative_coefficients": self.derivative_coefficients,
            "critical_roots": self.critical_roots,
            "critical_points": [
                {"id": point.id, "kind": point.kind, "x": point.x, "y": Fraction(0),
                 "height": point.height, "second_derivative": point.second_derivative}
                for point in self.critical_points
            ],
            "cap": self.cap,
            "domain": {"inequality": "V(x)+y^2 <= cap",
                       "regular_boundary": True, "topology": "closed disk"},
            "nodes": [
                {"id": node.id, "kind": node.kind, "height": node.height,
                 "critical_ids": node.critical_ids, "center_ids": node.center_ids,
                 "children": node.children}
                for node in self.nodes
            ],
            "bands": [
                {"id": band.id, "source": band.source, "target": band.target,
                 "lower": band.lower, "upper": band.upper,
                 "center_ids": band.center_ids}
                for band in self.bands
            ],
            "root_id": self.root_id,
            "rooted_hierarchy": self.hierarchy(),
            "endpoint_points": [
                {"lower": lower, "upper": upper, "band_ids": ids,
                 "multiplicity": len(ids)}
                for (lower, upper), ids in sorted(grouped.items())
            ],
            "semantics": {
                "source": "analytic polynomial; not sampled-field extraction",
                "normalization": "part of toy definition; not a distance quotient",
                "intervals": "closed display envelopes; regular orbits lie in interiors",
                "children_order": "left-to-right x order for display",
                "cot_symbols_inferred": False,
                "stable_barcode_proved": False,
            },
        })


def _potential_from_roots(roots: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    """Integrate the product of distinct roots, then define the toy's scale."""
    derivative = (Fraction(1),)
    for root in roots:
        product = [Fraction(0)] * (len(derivative) + 1)
        for i, coefficient in enumerate(derivative):
            product[i] -= root * coefficient
            product[i + 1] += coefficient
        derivative = tuple(product)
    coefficients = [Fraction(0)] + [
        coefficient / (i + 1) for i, coefficient in enumerate(derivative)
    ]
    minimum = min(_evaluate(tuple(coefficients), root) for root in roots[::2])
    coefficients[0] -= minimum
    if len(roots) == 1:
        scale = Fraction(2)  # The supplied root 0 gives exactly V(x)=x^2.
    else:
        maximum = max(_evaluate(tuple(coefficients), root) for root in roots)
        scale = 1 / maximum
    return tuple(coefficient * scale for coefficient in coefficients)


def _make_example(
    example_id: str, title: str, roots: tuple[Fraction, ...], description: str,
) -> VisualExample:
    if not roots or len(roots) % 2 != 1:
        raise ValueError("a confining multiwell needs an odd positive number of roots")
    if any(type(root) is not Fraction for root in roots):
        raise TypeError("critical roots must be exact Fractions")
    if any(left >= right for left, right in itertools.pairwise(roots)):
        raise ValueError("critical roots must be strictly increasing")

    coefficients = _potential_from_roots(roots)
    second = _differentiate(_differentiate(coefficients))
    points = tuple(
        CriticalPoint(
            f"C{i // 2}" if i % 2 == 0 else f"S{i // 2}",
            "center" if i % 2 == 0 else "saddle",
            root, _evaluate(coefficients, root), _evaluate(second, root),
        )
        for i, root in enumerate(roots)
    )
    centers = points[::2]
    saddles = points[1::2]
    nodes = {
        point.id: HierarchyNode(point.id, "center", point.height,
                                (point.id,), (point.id,), ())
        for point in centers
    }
    bands: list[OrbitBand] = []
    parent = list(range(len(centers)))
    top = {i: point.id for i, point in enumerate(centers)}
    center_order = {point.id: i for i, point in enumerate(centers)}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def add_band(source: str, target: str) -> None:
        lower, upper = nodes[source].height, nodes[target].height
        if lower >= upper:
            raise ValueError("simultaneous events must not create zero-length bands")
        bands.append(OrbitBand(f"band_{len(bands)}", source, target,
                               lower, upper, nodes[source].center_ids))

    junction_count = 0
    # Adjacent wells are separated by exactly one supplied saddle. Process all
    # saddles at one exact height together, before changing the component roots.
    for height in sorted({point.height for point in saddles}):
        edges = [
            (find(i), find(i + 1), point.id)
            for i, point in enumerate(saddles) if point.height == height
        ]
        adjacent: dict[int, set[int]] = defaultdict(set)
        for left, right, _ in edges:
            adjacent[left].add(right)
            adjacent[right].add(left)
        remaining = set(adjacent)
        while remaining:
            start = min(remaining)
            group, pending = set(), [start]
            while pending:
                item = pending.pop()
                if item in group:
                    continue
                group.add(item)
                pending.extend(adjacent[item] - group)
            remaining -= group
            members = sorted(group)
            children = tuple(top[item] for item in members)
            center_ids = tuple(sorted(
                (center for child in children for center in nodes[child].center_ids),
                key=center_order.__getitem__,
            ))
            critical_ids = tuple(
                saddle_id for left, right, saddle_id in edges
                if left in group and right in group
            )
            node_id = f"J{junction_count}"
            junction_count += 1
            nodes[node_id] = HierarchyNode(
                node_id, "junction", height, critical_ids, center_ids, children,
            )
            for child in children:
                add_band(child, node_id)
            representative = min(members)
            for member in members:
                parent[member] = representative
                del top[member]
            top[representative] = node_id

    if len(top) != 1:
        raise AssertionError("all wells must be connected above all saddle heights")
    child = next(iter(top.values()))
    cap = Fraction(2)
    nodes["boundary"] = HierarchyNode(
        "boundary", "boundary", cap, (), tuple(point.id for point in centers), (child,),
    )
    add_band(child, "boundary")
    return VisualExample(
        example_id, title, coefficients, points, cap, tuple(nodes.values()),
        tuple(bands), "boundary", description,
    )


def visual_examples() -> tuple[VisualExample, ...]:
    """Return five exact, independently defined Hamiltonians, all with cap 2."""
    f = Fraction
    specifications = (
        ("single", "Single well", (f(0),),
         "One center and one outer orbit band."),
        ("double_equal", "Equal double well", (f(-1), f(0), f(1)),
         "V=(x^2-1)^2: two equal center levels and one saddle."),
        ("double_unequal", "Unequal double well", (f(-1), f(-1, 4), f(5, 4)),
         "Two centers at different energy levels; the higher well has a short band."),
        ("triple_nested", "Nested triple well", (f(-2), f(-1), f(0), f(3, 2), f(5, 2)),
         "The left two wells join near height 1/2, then join the right well at 1."),
        ("triple_equal", "Equal-saddle triple well",
         (f(-2), f(-1), f(0), f(1), f(2)),
         "Two saddles share height 1 and one connected critical level component."),
    )
    return tuple(_make_example(*specification) for specification in specifications)


def get_example(example_id: str) -> VisualExample:
    """Look up one of the five stable example IDs."""
    for example in visual_examples():
        if example.id == example_id:
            return example
    raise KeyError(example_id)
