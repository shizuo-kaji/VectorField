"""Analytic examples, boundary cases, and stability of the finite oracle."""

import itertools
import math
import random
import unittest

from vectorfield.topology.robustness import (
    anchored_connectivity_radius,
    anchored_connectivity_robustness,
    anchored_sublevel_connected,
    order_chamber_distance,
)


class OrderChamberTests(unittest.TestCase):
    def test_nonadjacent_inversion_controls_distance(self):
        self.assertEqual(order_chamber_distance([4, 3, 0], [0, 1, 2]), 2)
        self.assertEqual(order_chamber_distance([4, 3, 0], [2, 1, 0]), 0)

    def test_constructive_projection_is_feasible(self):
        heights = (3.5, -2.0, 1.0, 0.25)
        for order in itertools.permutations(range(4)):
            radius = order_chamber_distance(heights, order)
            projection = []
            for vertex in order:
                projection.append(max(projection[-1] if projection else -math.inf, heights[vertex] - radius))
            self.assertEqual(projection, sorted(projection))
            self.assertLessEqual(max(abs(projected - heights[v]) for v, projected in zip(order, projection)), radius)

    def test_large_finite_values_do_not_overflow(self):
        self.assertEqual(order_chamber_distance([1e308, -1e308], [0, 1]), 1e308)

    def test_rejects_invalid_order_and_values(self):
        for order in ([0, 0], [1], [0, 2], [False, 1]):
            with self.subTest(order=order), self.assertRaises(ValueError):
                order_chamber_distance([1, 2], order)
        for values in ([], [math.nan], [math.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                order_chamber_distance(values, list(range(len(values))))


class AnchoredConnectivityTests(unittest.TestCase):
    # Anchors 0 and 2 require bridge 1.  Reference 3 is a side leaf.
    edges = ((0, 1), (1, 2), (0, 3))

    def test_bridge_margin_has_analytic_radius(self):
        # Truth is exactly max(h0,h1,h2) <= h3, hence radius (5-2)/2.
        result = anchored_connectivity_robustness([0, 2, 1, 5], self.edges, 0, 2, 3)
        self.assertTrue(result.holds)
        self.assertEqual(result.value, 1.5)
        self.assertEqual(result.permutations_considered, math.factorial(4))
        self.assertIsNotNone(result.witness_order)
        self.assertEqual(order_chamber_distance([0, 2, 1, 5], result.witness_order), result.value)
        rank_values = [result.witness_order.index(v) for v in range(4)]
        self.assertFalse(anchored_sublevel_connected(rank_values, self.edges, 0, 2, 3))

    def test_absent_property_is_zero_not_distance_to_appearance(self):
        result = anchored_connectivity_robustness([0, 6, 1, 5], self.edges, 0, 2, 3)
        self.assertFalse(result.holds)
        self.assertEqual(result.value, 0)
        self.assertEqual(result.permutations_considered, 0)
        self.assertIsNone(result.witness_order)

    def test_anchor_above_reference_is_excluded(self):
        self.assertFalse(anchored_sublevel_connected([8, 1, 0, 5], self.edges, 0, 2, 3))

    def test_closed_tie_at_bridge_is_true_with_zero_radius(self):
        result = anchored_connectivity_robustness([0, 5, 1, 5], self.edges, 0, 2, 3)
        self.assertTrue(result.holds)
        self.assertEqual(result.value, 0)
        self.assertFalse(anchored_sublevel_connected([0, 5.0001, 1, 5], self.edges, 0, 2, 3))

    def test_irrelevant_tie_does_not_force_zero_radius(self):
        result = anchored_connectivity_robustness([0, 2, 0, 5], self.edges, 0, 2, 3)
        self.assertTrue(result.holds)
        self.assertEqual(result.value, 1.5)

    def test_reference_on_only_path_still_depends_on_anchors(self):
        result = anchored_connectivity_robustness([0, 2, 6], [(0, 2), (2, 1)], 0, 1, 2)
        self.assertTrue(result.holds)
        self.assertEqual(result.value, 2)

    def test_parallel_paths_require_breaking_both(self):
        # Paths have maximum internal heights 2 and 4.  To destroy both,
        # the lower bridge must cross reference 8: radius (8-2)/2 = 3.
        edges = [(0, 1), (1, 3), (0, 2), (2, 3), (0, 4)]
        result = anchored_connectivity_robustness([-4, 2, 4, -2, 8], edges, 0, 3, 4)
        self.assertEqual(result.value, 3)

    def test_disconnected_underlying_graph_and_duplicate_edges(self):
        self.assertFalse(anchored_sublevel_connected([0, 1, 2], [], 0, 1, 2))
        self.assertTrue(anchored_sublevel_connected([0, 1, 2], [(0, 1), (1, 0)], 0, 1, 2))

    def test_shift_invariance_and_positive_scaling(self):
        values = [0, 2, 1, 5]
        base = anchored_connectivity_robustness(values, self.edges, 0, 2, 3)
        shifted = anchored_connectivity_robustness([h + 17 for h in values], self.edges, 0, 2, 3)
        scaled = anchored_connectivity_robustness([3 * h for h in values], self.edges, 0, 2, 3)
        self.assertEqual(shifted.value, base.value)
        self.assertEqual(scaled.value, 3 * base.value)

    def test_lipschitz_bound_modulo_additive_constants(self):
        rng = random.Random(20261202)
        for _ in range(50):
            left = [rng.uniform(-3, 3) for _ in range(4)]
            right = [h + rng.uniform(-0.6, 0.6) + 7 for h in left]
            first = anchored_connectivity_robustness(left, self.edges, 0, 2, 3)
            second = anchored_connectivity_robustness(right, self.edges, 0, 2, 3)
            differences = [h - g for h, g in zip(left, right)]
            quotient_distance = (max(differences) - min(differences)) / 2
            self.assertLessEqual(abs(first.value - second.value), quotient_distance + 1e-12)

    def test_tiny_random_path_fields_match_analytic_formula(self):
        rng = random.Random(19)
        for _ in range(40):
            values = [rng.randint(-4, 4) for _ in range(4)]
            result = anchored_connectivity_robustness(values, self.edges, 0, 2, 3)
            expected = max(0, values[3] - max(values[:3])) / 2
            self.assertEqual(result.value, expected)

    def test_rejects_invalid_graph_marks_and_exponential_size(self):
        cases = [
            ([0, 1, 2], [(0, 3)], 0, 1, 2),
            ([0, 1, 2], [(0, 0)], 0, 1, 2),
            ([0, 1, 2], [(0,)], 0, 1, 2),
            ([0, 1, 2], [(0, 1)], 0, 0, 2),
            ([0, 1, 2], [(0, 1)], 0, 1, 8),
            ([0, 1, 2], [(0, 1)], False, 1, 2),
            ([0, math.nan, 2], [(0, 1)], 0, 1, 2),
            (list(range(9)), [], 0, 1, 2),
        ]
        for arguments in cases:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                anchored_connectivity_robustness(*arguments)


class FastAnchoredConnectivityTests(unittest.TestCase):
    def test_agrees_with_oracle_for_all_graphs_up_to_four_vertices(self):
        for size in (3, 4):
            possible_edges = list(itertools.combinations(range(size), 2))
            fields = list(itertools.permutations(range(size)))
            fields.extend([
                (0,) * size,
                (1,) * (size - 1) + (0,),
                (0,) * (size - 1) + (1,),
                tuple(vertex % 2 for vertex in range(size)),
            ])
            for edge_mask in range(1 << len(possible_edges)):
                edges = [edge for bit, edge in enumerate(possible_edges) if edge_mask & (1 << bit)]
                for values in fields:
                    with self.subTest(size=size, edges=edges, values=values):
                        expected = anchored_connectivity_robustness(values, edges, 0, 1, size - 1)
                        actual = anchored_connectivity_radius(values, edges, 0, 1, size - 1)
                        self.assertEqual(actual, expected.value)

    def test_seeded_five_vertex_graphs_agree_with_oracle(self):
        rng = random.Random(20261203)
        possible_edges = list(itertools.combinations(range(5), 2))
        for _ in range(80):
            edges = [edge for edge in possible_edges if rng.random() < 0.45]
            values = [rng.randint(-4, 4) for _ in range(5)]
            anchor_a, anchor_b, reference = rng.sample(range(5), 3)
            expected = anchored_connectivity_robustness(values, edges, anchor_a, anchor_b, reference)
            actual = anchored_connectivity_radius(values, edges, anchor_a, anchor_b, reference)
            self.assertEqual(actual, expected.value)

    def test_reference_on_every_path_is_excluded_from_barrier(self):
        self.assertEqual(anchored_connectivity_radius([0, 2, 6], [(0, 2), (2, 1)], 0, 1, 2), 2)
        self.assertEqual(anchored_connectivity_radius([0, 2, 6], [(0, 2), (2, 1)], 1, 0, 2), 2)

    def test_reference_may_be_an_isolated_threshold_vertex(self):
        self.assertEqual(anchored_connectivity_radius([0, 2, 6], [(0, 1)], 0, 1, 2), 2)
        self.assertEqual(anchored_connectivity_radius([0, 2, 6], [], 0, 1, 2), 0)

    def test_fast_algorithm_has_no_exhaustive_size_cap(self):
        self.assertEqual(anchored_connectivity_radius(list(range(100)), [(v, v + 1) for v in range(99)], 0, 98, 99), 0.5)

    def test_large_finite_values_do_not_overflow(self):
        self.assertEqual(anchored_connectivity_radius([-1e308, -1e308, 1e308], [(0, 1)], 0, 1, 2), 1e308)

    def test_shift_invariance_and_quotient_lipschitz_bound(self):
        rng = random.Random(31)
        edges = [(0, 1), (1, 3), (0, 2), (2, 3), (3, 4)]
        for _ in range(100):
            values = [rng.uniform(-3, 3) for _ in range(5)]
            other = [height + rng.uniform(-0.5, 0.5) for height in values]
            first = anchored_connectivity_radius(values, edges, 0, 3, 4)
            second = anchored_connectivity_radius(other, edges, 0, 3, 4)
            shifted = anchored_connectivity_radius([height + 13 for height in values], edges, 0, 3, 4)
            differences = [left - right for left, right in zip(values, other)]
            quotient_distance = (max(differences) - min(differences)) / 2
            self.assertAlmostEqual(first, shifted)
            self.assertLessEqual(abs(first - second), quotient_distance + 1e-12)

    def test_fast_algorithm_preserves_validation(self):
        with self.assertRaises(ValueError):
            anchored_connectivity_radius([0, 1, 2], [(0, 3)], 0, 1, 2)
        with self.assertRaises(ValueError):
            anchored_connectivity_radius([0, math.nan, 2], [(0, 1)], 0, 1, 2)
        with self.assertRaises(ValueError):
            anchored_connectivity_radius([0, 1, 2], [(0, 1)], 0, 0, 2)


if __name__ == "__main__":
    unittest.main()
