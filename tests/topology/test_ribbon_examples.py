"""Independent analytic checks for the ribbon flow fixtures."""

import json
import unittest
from fractions import Fraction
from math import sqrt

from vectorfield.topology.examples.ribbon import (
    doublewell_example,
    interleaved_bouquet,
    triplewell_example,
)


class RibbonExamplesTests(unittest.TestCase):
    def test_doublewell_critical_points_and_exact_tree(self):
        example = doublewell_example()
        for x in (-1, 0, 1):
            self.assertEqual(example.vector_field(x, 0), (0, 0))
        self.assertEqual(example.hamiltonian(Fraction(0), Fraction(0)), Fraction(1, 4))
        self.assertEqual(example.tree.heights, (0, 0, Fraction(1, 4), 1))
        self.assertEqual(example.tree.decode_interior_word(), "b--{sigma_-,sigma_-}")

    def test_doublewell_geometry_is_constant_level_and_tangent(self):
        example = doublewell_example()
        for side in (-1, 1):
            points = example.separatrix(side, 1001)
            self.assertEqual(points[0], (0, 0))
            self.assertEqual(points[-1], (0, 0))
            for x, y in points:
                self.assertAlmostEqual(example.hamiltonian(x, y), 0.25, places=12)
            for i in (100, 250, 400, 600, 750, 900):
                x, y = points[i]
                dx = points[i + 1][0] - points[i - 1][0]
                dy = points[i + 1][1] - points[i - 1][1]
                u, v = example.vector_field(x, y)
                self.assertGreater(dx * u + dy * v, 0)
                self.assertLess(abs(dx * v - dy * u), 1e-6)

    def test_triplewell_critical_points_and_fiber(self):
        example = triplewell_example()
        for x in (-sqrt(3), 0, sqrt(3)):
            self.assertAlmostEqual(example.hamiltonian(x, 0), 0, places=14)
            self.assertAlmostEqual(example.vector_field(x, 0)[1], 0, places=13)
        for x in (-1, 1):
            self.assertEqual(example.hamiltonian(Fraction(x), Fraction(0)), Fraction(1, 2))
            self.assertEqual(example.vector_field(x, 0), (0, 0))
        self.assertEqual(len(example.orbit.fibers), 1)
        self.assertEqual(example.tree.heights, (0, 0, 0, Fraction(1, 2), 1))
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            example.tree.decode_interior_word()

    def test_triplewell_geometry_is_constant_level_and_follows_flow(self):
        example = triplewell_example()
        curves = example.separatrices(1001)
        self.assertEqual(curves["upper_connection"][0], (-1, 0))
        self.assertEqual(curves["upper_connection"][-1], (1, 0))
        self.assertEqual(curves["lower_connection"][0], (1, 0))
        for points in curves.values():
            for x, y in points:
                self.assertAlmostEqual(example.hamiltonian(x, y), .5, places=12)
            for i in (100, 250, 400, 600, 750, 900):
                x, y = points[i]
                dx = points[i + 1][0] - points[i - 1][0]
                dy = points[i + 1][1] - points[i - 1][1]
                u, v = example.vector_field(x, y)
                self.assertGreater(dx * u + dy * v, 0)

    def test_reverse_flow_does_not_reverse_ambient_ribbon(self):
        for factory in (doublewell_example, triplewell_example):
            forward, reverse = factory(), factory(orientation=-1)
            self.assertEqual(forward.ribbon, reverse.ribbon)
            self.assertEqual(forward.vector_field(.3, .4),
                             tuple(-v for v in reverse.vector_field(.3, .4)))
            for name, points in forward.separatrices(41).items():
                self.assertEqual(tuple(reversed(points)), reverse.separatrices(41)[name])

    def test_no_topology_depends_on_drawing_resolution(self):
        for factory in (doublewell_example, triplewell_example):
            example = factory()
            before = json.dumps(example.to_dict(), sort_keys=True)
            example.separatrices(7)
            example.separatrices(103)
            self.assertEqual(before, json.dumps(example.to_dict(), sort_keys=True))

    def test_boundary_and_sample_constraints(self):
        for factory, saddle in ((doublewell_example, Fraction(1, 4)),
                                (triplewell_example, Fraction(1, 2))):
            for bad in (saddle, 0, 1.0, True):
                with self.assertRaises(ValueError):
                    factory(boundary_height=bad)
            example = factory()
            for bad in (0, 2, 4.2, True):
                with self.assertRaises(ValueError):
                    example.separatrices(bad)
        with self.assertRaises(ValueError):
            doublewell_example().separatrix(0)

    def test_interleaved_graph_keeps_abstract_edges(self):
        planar, interleaved = doublewell_example().ribbon, interleaved_bouquet()
        self.assertEqual(planar.alpha, interleaved.alpha)
        self.assertNotEqual(planar.sigma, interleaved.sigma)
        self.assertEqual(planar.boundary_cycles(), ((0, 2), (1,), (3,)))
        self.assertEqual((planar.surface_components()[0].genus,
                          planar.surface_components()[0].boundary_count), (0, 3))
        self.assertEqual((interleaved.surface_components()[0].genus,
                          interleaved.surface_components()[0].boundary_count), (1, 1))

    def test_triplewell_boundary_components_match_four_regular_bands(self):
        example = triplewell_example()
        self.assertEqual(example.ribbon.boundary_cycles(), ((0, 2, 6, 4), (1,), (3, 5), (7,)))
        surface = example.ribbon.surface_components()[0]
        self.assertEqual((surface.vertex_count, surface.edge_count,
                          surface.genus, surface.boundary_count), (2, 4, 0, 4))
        self.assertEqual(len(example.tree.edges), 4)


if __name__ == "__main__":
    unittest.main()
