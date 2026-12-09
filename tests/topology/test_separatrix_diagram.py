"""Regression cases for reading the bounded faces of traced separatrices."""

import unittest
from math import prod
from types import SimpleNamespace

from vectorfield.topology.domain import RectilinearMesh, linspace
from vectorfield.topology.planar_cot import parse_planar_word
from vectorfield.topology.planar_diagram import decode_planar_diagram
from vectorfield.topology.separatrix import extract_saddle_connections
from vectorfield.topology.separatrix_diagram import planar_diagram_from_connections
from vectorfield.topology.velocity_grid import VelocityGrid


def center(x, y, sign="+"):
    return SimpleNamespace(kind="center", position=(x, y), sign=sign)


def saddle(x, y):
    return SimpleNamespace(kind="saddle", position=(x, y), sign=None)


def eight(x, y, size):
    base = (x, y)
    return [
        (base, (x-size, y+size), (x-2*size, y), (x-size, y-size), base),
        (base, (x+size, y-size), (x+2*size, y), (x+size, y+size), base),
    ]


def extraction(points, by_saddle):
    branches, connections = [], []
    for i, polygons in by_saddle.items():
        for ray, polygon in enumerate(polygons):
            for manifold in ("stable", "unstable"):
                branches.append(SimpleNamespace(saddle=i, manifold=manifold, ray=ray, status="connected"))
            connections.append(SimpleNamespace(source=i, target=i, kind="homoclinic",
                                               stable_ray=ray, unstable_ray=ray, points=polygon))
    return SimpleNamespace(equilibria=points, branches=branches, connections=connections)


class SeparatrixDiagramTests(unittest.TestCase):
    def setUp(self):
        mesh = RectilinearMesh((-8, 0, 8), (-7, 0, 7))
        self.field = SimpleNamespace(mesh=mesh, incompressible=True)

    def word(self, result):
        diagram = planar_diagram_from_connections(self.field, result, domain="open_disk")
        return decode_planar_diagram(diagram)

    def test_single_center_and_nested_figure_eights(self):
        self.assertEqual(self.word(extraction([center(0, 0, "-")], {})), parse_planar_word("b_empty-"))
        points = [saddle(0, 0), center(3, 0), saddle(-3, 0), center(-3.5, 0), center(-2.5, 0)]
        by_saddle = {0: eight(0, 0, 3), 2: eight(-3, 0, 0.5)}
        self.assertEqual(self.word(extraction(points, by_saddle)), parse_planar_word("b_empty+(b++{b++})"))

    def test_unequal_saddle_levels_of_a_sampled_three_well_velocity(self):
        # H = y^2/2 + V(x) with three minima. The higher saddle at -1
        # encloses one well on its left and the lower double well on its right.
        mesh = RectilinearMesh(linspace(-2.75, 2.75, 45), linspace(-2.5, 2.5, 41))
        roots = (-2, -1, 0, 0.625, 2)
        u = tuple(y for _, y in mesh.vertices)
        v = tuple(-0.3 * prod(x - t for t in roots) for x, _ in mesh.vertices)
        grid = VelocityGrid(mesh, u, v)
        result = extract_saddle_connections(grid)
        self.assertEqual([p.position[0] for p in result.equilibria], list(roots))
        self.assertEqual([c.kind for c in result.connections], ["homoclinic"] * 4)
        diagram = planar_diagram_from_connections(grid, result, domain="open_disk")
        self.assertEqual(diagram["root"]["region"], "saddle-1")
        self.assertCountEqual(diagram["regions"]["saddle-1"]["children"], ["center-0", "saddle-3"])
        self.assertCountEqual(diagram["regions"]["saddle-3"]["children"], ["center-2", "center-4"])
        self.assertEqual(decode_planar_diagram(diagram), parse_planar_word("b_empty-(b--{b--})"))

    def test_two_oppositely_oriented_loops_share_a_reflex_saddle_vertex(self):
        # The outer path has a notch at the saddle. The inner loop occupies
        # the south sector. The gap between them contains a second center.
        o = (0, 0)
        outer = [o, o, (-1, 1), (-3, 1), (-3, -3), (3, -3), (3, 1), (1, 1), o]
        inner = [o, (1, -1), (0, -2), (-1, -1), o]
        for pair in ([inner, outer], [outer, inner]):
            result = extraction([saddle(*o), center(2, 0), center(0, -1, "-")], {0: pair})
            self.assertEqual(self.word(result), parse_planar_word("b_empty+(b+-)"))
        with self.assertRaisesRegex(ValueError, "circulation"):
            self.word(extraction([saddle(*o), center(2, 0, "-"), center(0, -1, "-")],
                                 {0: [inner, outer]}))

    def test_loops_cannot_cross_touch_twice_or_overlap(self):
        left, right = eight(0, 0, 1)
        for bad in ((right[0], right[1], (-2, 1), right[-2], right[-1]),
                    (right[0], right[1], left[2], right[-2], right[-1]),
                    (right[0], left[1], right[2], right[-2], right[-1]),
                    (right[0], right[-2], right[1], right[2], right[-1])):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "cross|overlap|contact"):
                self.word(extraction([saddle(0, 0), center(-1, 0), center(1, 0)],
                                     {0: [left, bad]}))

    def test_incomplete_mixed_or_ambiguous_evidence_is_rejected(self):
        points = [saddle(0, 0), center(-1, 0), center(1, 0)]
        result = extraction(points, {0: eight(0, 0, 1)})
        result.branches[0].status = "boundary"
        with self.assertRaisesRegex(ValueError, "without a resolved"):
            self.word(result)
        result.branches[0].status = "connected"
        result.connections[0].kind = "heteroclinic"
        with self.assertRaisesRegex(ValueError, "heteroclinic"):
            self.word(result)
        for points in ([saddle(0, 0), center(-1, 0), center(1, 1)],
                       [saddle(0, 0), center(-1, 0), center(3, 0)],
                       [saddle(0, 0), center(-1, 0), center(-0.8, 0)]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                self.word(extraction(points, {0: eight(0, 0, 1)}))

    def test_open_disk_declaration_and_velocity_model(self):
        data = extraction([center(0, 0)], {})
        with self.assertRaises(ValueError):
            planar_diagram_from_connections(self.field, data, domain="closed_disk")
        self.field.incompressible = False
        with self.assertRaisesRegex(ValueError, "divergence-free"):
            self.word(data)
        self.field.incompressible = True
        self.field.mesh = RectilinearMesh((0, 1, 2), (0, 1), periodic=(True, False), periods=(3, None))
        with self.assertRaisesRegex(ValueError, "nonperiodic"):
            self.word(data)
