"""Checks against finite Definition 3, preserving ties and exact samples."""

import itertools
import math
import random
import unittest
from decimal import Decimal
from fractions import Fraction

from vectorfield.topology.reeb_order import discrete_reeb_poset


class FiniteReebPosetExamples(unittest.TestCase):
    square_edges = ((0, 1), (0, 2), (1, 3), (2, 3))

    def test_single_vertex_is_one_class_and_a_tree(self):
        result = discrete_reeb_poset([7], [])
        self.assertEqual(result.classes, ((0,),))
        self.assertEqual(result.heights, (7,))
        self.assertEqual(result.order_pairs, ((0, 0),))
        self.assertEqual(result.cover_relations, ())
        self.assertTrue(result.cover_graph_is_tree)

    def test_connected_constant_plateau_collapses_without_jitter(self):
        result = discrete_reeb_poset([2, 2, 2, 2], self.square_edges)
        self.assertEqual(result.classes, ((0, 1, 2, 3),))
        self.assertEqual(result.heights, (2,))
        self.assertEqual(result.class_of, (0, 0, 0, 0))
        self.assertEqual(len(result.quasiorder_pairs), 16)
        self.assertTrue(result.cover_graph_is_tree)

    def test_monotone_path_is_a_chain(self):
        result = discrete_reeb_poset([0, 1, 2, 3], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(result.classes, ((0,), (1,), (2,), (3,)))
        self.assertEqual(result.cover_relations, ((0, 1), (1, 2), (2, 3)))
        self.assertEqual(result.order_pairs, tuple((x, y) for x in range(4) for y in range(x, 4)))
        self.assertTrue(result.cover_graph_is_tree)

    def test_descending_path_covers_point_low_to_high(self):
        result = discrete_reeb_poset([3, 2, 1, 0], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(result.cover_relations, ((1, 0), (2, 1), (3, 2)))

    def test_checkerboard_boundary_has_four_class_k22_hasse_graph(self):
        result = discrete_reeb_poset([0, 2, 2, 0], self.square_edges)
        self.assertEqual(result.classes, ((0,), (1,), (2,), (3,)))
        self.assertEqual(result.cover_relations, ((0, 1), (0, 2), (3, 1), (3, 2)))
        self.assertFalse(result.cover_graph_is_tree)

    def test_low_diagonal_makes_v(self):
        result = discrete_reeb_poset([0, 2, 2, 0], self.square_edges + ((0, 3),))
        self.assertEqual(result.classes, ((0, 3), (1,), (2,)))
        self.assertEqual(result.heights, (0, 2, 2))
        self.assertEqual(result.cover_relations, ((0, 1), (0, 2)))
        self.assertTrue(result.cover_graph_is_tree)

    def test_high_diagonal_makes_inverted_v(self):
        result = discrete_reeb_poset([0, 2, 2, 0], self.square_edges + ((1, 2),))
        self.assertEqual(result.classes, ((0,), (1, 2), (3,)))
        self.assertEqual(result.heights, (0, 2, 0))
        self.assertEqual(result.cover_relations, ((0, 1), (2, 1)))
        self.assertTrue(result.cover_graph_is_tree)

    def test_both_diagonals_make_two_class_chain(self):
        result = discrete_reeb_poset([0, 2, 2, 0], self.square_edges + ((0, 3), (1, 2)))
        self.assertEqual(result.classes, ((0, 3), (1, 2)))
        self.assertEqual(result.cover_relations, ((0, 1),))
        self.assertTrue(result.cover_graph_is_tree)

    def test_equal_height_classes_need_not_be_level_connected(self):
        # Vertices 1 and 3 have no equal-level edge/path.  Their sublevel path
        # runs via vertex 0, while their superlevel path runs via vertex 2.
        result = discrete_reeb_poset([0, 1, 2, 1], [(0, 1), (1, 2), (2, 3), (3, 0)])
        self.assertEqual(result.classes, ((0,), (1, 3), (2,)))
        self.assertEqual(result.heights, (0, 1, 2))
        self.assertEqual(result.cover_relations, ((0, 1), (1, 2)))

    def test_equal_height_requires_both_sublevel_and_superlevel_connection(self):
        peak = discrete_reeb_poset([1, 2, 1], [(0, 1), (1, 2)])
        valley = discrete_reeb_poset([1, 0, 1], [(0, 1), (1, 2)])
        self.assertEqual(len(peak.classes), 3)
        self.assertEqual(len(valley.classes), 3)
        self.assertNotIn((0, 2), peak.quasiorder_pairs)
        self.assertNotIn((0, 2), valley.quasiorder_pairs)

    def test_large_integers_remain_distinct_and_unconverted(self):
        base = 2**53
        values = [base, base + 1, base + 2]
        result = discrete_reeb_poset(values, [(0, 1), (1, 2)])
        self.assertEqual(result.heights, tuple(values))
        self.assertTrue(all(type(value) is int for value in result.heights))
        self.assertEqual(len(result.classes), 3)
        huge = discrete_reeb_poset([10**1000, 10**1000 + 1], [(0, 1)])
        self.assertEqual(len(huge.classes), 2)

    def test_fractions_remain_exact_and_unconverted(self):
        values = [Fraction(1, 3), Fraction(1, 3) + Fraction(1, 10**30), Fraction(1, 2)]
        result = discrete_reeb_poset(values, [(0, 1), (1, 2)])
        self.assertEqual(result.heights, tuple(values))
        self.assertTrue(all(type(value) is Fraction for value in result.heights))
        self.assertEqual(result.cover_relations, ((0, 1), (1, 2)))

    def test_representable_float_steps_are_not_merged_by_tolerance(self):
        values = [1.0, math.nextafter(1.0, math.inf), math.nextafter(math.nextafter(1.0, math.inf), math.inf)]
        result = discrete_reeb_poset(values, [(0, 1), (1, 2)])
        self.assertEqual(result.heights, tuple(values))
        self.assertEqual(len(result.classes), 3)

    def test_edge_order_orientation_and_duplicates_do_not_change_output(self):
        edges = list(self.square_edges)
        shuffled = [(right, left) for left, right in reversed(edges)] + edges
        self.assertEqual(discrete_reeb_poset([0, 2, 2, 0], edges), discrete_reeb_poset([0, 2, 2, 0], shuffled))


class FiniteReebPosetLaws(unittest.TestCase):
    def test_quasiorder_quotient_and_cover_laws_on_seeded_graphs(self):
        rng = random.Random(20261202)
        for _ in range(40):
            size = rng.randrange(2, 8)
            edges = {(vertex, vertex + 1) for vertex in range(size - 1)}
            edges.update(edge for edge in itertools.combinations(range(size), 2) if rng.random() < 0.3)
            values = [rng.randrange(4) for _ in range(size)]
            result = discrete_reeb_poset(values, edges)
            relation = set(result.quasiorder_pairs)
            order = set(result.order_pairs)
            for vertex in range(size):
                self.assertIn((vertex, vertex), relation)
            for left, middle, right in itertools.product(range(size), repeat=3):
                if (left, middle) in relation and (middle, right) in relation:
                    self.assertIn((left, right), relation)
            for left, right in itertools.product(range(size), repeat=2):
                self.assertEqual(
                    result.class_of[left] == result.class_of[right],
                    (left, right) in relation and (right, left) in relation,
                )
                self.assertEqual((left, right) in relation, (result.class_of[left], result.class_of[right]) in order)
            for left, right in order:
                if left != right:
                    self.assertNotIn((right, left), order)
                    self.assertLess(result.heights[left], result.heights[right])
            for left, right in result.cover_relations:
                self.assertFalse(any(
                    middle not in (left, right) and (left, middle) in order and (middle, right) in order
                    for middle in range(len(result.classes))
                ))
            closure = set(result.cover_relations)
            closure.update((vertex, vertex) for vertex in range(len(result.classes)))
            for middle in range(len(result.classes)):
                closure.update((left, right) for left in range(len(result.classes)) for right in range(len(result.classes))
                               if (left, middle) in closure and (middle, right) in closure)
            self.assertEqual(closure, order)

    def test_strictly_increasing_exact_transform_preserves_order(self):
        values = [0, 1, 2, 1]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        original = discrete_reeb_poset(values, edges)
        changed = discrete_reeb_poset([3 * value + 10**30 for value in values], edges)
        self.assertEqual(original.classes, changed.classes)
        self.assertEqual(original.order_pairs, changed.order_pairs)
        self.assertEqual(original.cover_relations, changed.cover_relations)


class FiniteReebPosetValidation(unittest.TestCase):
    def test_rejects_empty_and_disconnected_graphs(self):
        for values, edges in (([], []), ([0, 1], []), ([0, 1, 2], [(0, 1)])):
            with self.subTest(values=values), self.assertRaises(ValueError):
                discrete_reeb_poset(values, edges)

    def test_rejects_unsupported_or_nonfinite_values(self):
        for value in (True, "1", Decimal(1), 1 + 0j, math.inf, -math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                discrete_reeb_poset([value], [])

    def test_rejects_invalid_edges(self):
        for edges in ([(0, 0)], [(0, 2)], [(-1, 1)], [(False, 1)], [(0.0, 1)], [(0,)], [(0, 1, 2)]):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                discrete_reeb_poset([0, 1], edges)

    def test_size_guard_is_explicit(self):
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                discrete_reeb_poset([0], [], max_vertices=limit)
        with self.assertRaises(ValueError):
            discrete_reeb_poset([0, 1, 2], [(0, 1), (1, 2)], max_vertices=2)
        result = discrete_reeb_poset([0, 1, 2], [(0, 1), (1, 2)], max_vertices=3)
        self.assertEqual(len(result.classes), 3)


if __name__ == "__main__":
    unittest.main()
