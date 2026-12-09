"""Known-potential certification, independent of rendering/sample resolution."""

import itertools
import json
import unittest
from dataclasses import replace
from fractions import Fraction as F

from vectorfield.topology.examples.complex_flow import make_complex_flow
from vectorfield.topology.orbit_tree import OrbitTree


class ComplexFlowTests(unittest.TestCase):
    def test_default_has_128_morse_centers_and_127_morse_saddles(self):
        flow = make_complex_flow()
        self.assertEqual(flow.n_wells, 128)
        self.assertEqual(len(flow.tree.heights), 256)
        self.assertEqual(len(flow.tree.edges), 255)
        for q, height in enumerate(flow.critical_heights):
            self.assertEqual(flow.potential(q), height)
            self.assertEqual(flow.derivative(q), 0)
            self.assertEqual(flow.second_derivative(q), flow.kappa * (-1 if q % 2 else 1))
            self.assertEqual(len(flow.tree.children[q]), 2 if q % 2 else 0)
        self.assertEqual(flow.tree.heights[flow.tree.boundary], flow.cap)

    def test_polynomial_pieces_are_strictly_monotone_and_join_c2(self):
        flow = make_complex_flow(16)
        for i in range(len(flow.critical_heights) - 1):
            sign = 1 if i % 2 == 0 else -1
            previous = flow.potential(i)
            for j in range(1, 17):
                q = F(i) + F(j, 17)
                value = flow.potential(q)
                self.assertGreater(sign * flow.derivative(q), 0)
                self.assertGreater(sign * (value - previous), 0)
                previous = value
            # Explicit endpoint formulas from each polynomial piece, including
            # the right-hand endpoint that the evaluator routes to next piece.
            a, b = flow.critical_heights[i:i + 2]
            amplitude = 30 * abs(b - a) - 5 * flow.kappa
            self.assertEqual(a + sign * (flow.kappa / 6 + amplitude / 30), b)
            self.assertEqual(-sign * flow.kappa, flow.second_derivative(i + 1))
        for endpoint in (0, len(flow.critical_heights) - 1):
            self.assertEqual(flow.second_derivative(endpoint), flow.kappa)

    def test_tree_matches_interval_components_at_all_regular_levels(self):
        flow = make_complex_flow(19)
        levels = sorted((*flow.critical_heights, flow.cap))
        for a, b in itertools.pairwise(levels):
            h = (a + b) / 2
            # Each adjacent saddle at/below h joins neighboring born minima;
            # this path count is independent of the tree construction.
            expected = sum(v < h for v in flow.critical_heights[::2])
            expected -= sum(v < h for v in flow.critical_heights[1::2])
            crossing = sum(flow.tree.heights[u] < h < flow.tree.heights[v]
                           for u, v in flow.tree.edges)
            self.assertEqual(crossing, expected)

    def test_seed_determinism_distinct_heights_and_exact_schema(self):
        first = make_complex_flow()
        self.assertEqual(first, make_complex_flow())
        self.assertNotEqual(first.critical_heights, make_complex_flow(seed=8).critical_heights)
        self.assertEqual(len(set(first.critical_heights)), 255)
        data = json.loads(json.dumps(first.to_dict()))
        self.assertEqual(OrbitTree.from_dict(data['master_tree']), first.tree)
        self.assertEqual(tuple(map(F, data['critical_heights'])), first.critical_heights)
        self.assertNotIn('cot', json.dumps(data).lower())

    def test_one_well_and_non_power_of_two_counts(self):
        for count in (1, 2, 3, 7, 33, 129):
            flow = make_complex_flow(count)
            self.assertEqual(flow.n_wells, count)
            self.assertEqual(len(flow.tree.heights), 2 * count)
            self.assertEqual(sum(len(c) == 0 for c in flow.tree.children), count)
            left, right = flow.canonical_bounds()
            self.assertAlmostEqual(flow.potential(left), float(flow.cap))
            self.assertAlmostEqual(flow.potential(right), float(flow.cap))

    def test_exact_evaluation_and_hamiltonian_tangency(self):
        flow = make_complex_flow(8)
        for q in (F(-3, 2), F(0), F(7, 3), F(14), F(47, 3)):
            p = F(2, 7)
            self.assertIsInstance(flow.potential(q), F)
            self.assertIsInstance(flow.derivative(q), F)
            u, v = flow.vector_field(q, p)
            self.assertEqual(flow.derivative(q) * u + 2 * p * v, 0)
            self.assertAlmostEqual(flow.potential(float(q)), float(flow.potential(q)))

    def test_invalid_definitions_and_coordinates_rejected(self):
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                make_complex_flow(count)
        flow = make_complex_flow(2)
        for coordinate in (float('inf'), float('nan'), True, '0'):
            with self.assertRaises(ValueError):
                flow.potential(coordinate)
        with self.assertRaises(ValueError):
            replace(flow, cap=F(1, 10))
        with self.assertRaises(ValueError):
            replace(flow, critical_heights=(F(0), F(1, 1000), F(1, 2000)))
        with self.assertRaises(ValueError):
            replace(flow, tree=make_complex_flow(3).tree)


if __name__ == '__main__':
    unittest.main()
