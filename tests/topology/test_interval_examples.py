import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

from vectorfield.topology.examples.intervals import (
    checkerboard_example,
    hierarchy_examples,
    resolution_chain,
    saddle_swap_examples,
)
from vectorfield.topology.persistence import lower_star_h0
from vectorfield.topology.reeb_order import discrete_reeb_poset


def height_covers(poset):
    return {(poset.heights[a], poset.heights[b]) for a, b in poset.cover_relations}


class IntervalExampleTests(unittest.TestCase):
    def test_hierarchies_have_same_h0_but_distinct_exact_covers(self):
        chain, balanced = hierarchy_examples()
        expected_covers = (
            {(0, 4), (1, 4), (4, 5), (3, 5), (5, 6), (2, 6), (6, 8)},
            {(0, 4), (1, 4), (4, 6), (2, 5), (3, 5), (5, 6), (6, 8)},
        )
        for example, covers in zip((chain, balanced), expected_covers, strict=True):
            with self.subTest(name=example.name):
                self.assertEqual(example.shape, (3, 9))
                self.assertEqual(example.boundary_semantics, "constant_boundary_samples")
                self.assertEqual(example.adjacency, "axial")
                self.assertTrue(all(type(value) is int for value in example.values))
                result = lower_star_h0(example.values, example.edges)
                self.assertEqual(tuple((p.birth, p.death) for p in result.finite_pairs),
                                 ((1, 4), (3, 5), (2, 6)))
                self.assertEqual(result.essential_births, (0,))
                poset = discrete_reeb_poset(example.values, example.edges)
                self.assertEqual((len(poset.classes), len(poset.cover_relations)), (8, 7))
                self.assertTrue(poset.cover_graph_is_tree)
                self.assertEqual(height_covers(poset), covers)
                boundary = tuple(range(10)) + tuple(range(17, 27))
                self.assertEqual(poset.classes[poset.heights.index(8)], boundary)
                self.assertEqual(len(boundary), 20)

    def test_saddle_patterns_preserve_exact_fraction_connector(self):
        delta = Fraction(1, 10)
        low, high = 4-delta, 4+delta
        examples = saddle_swap_examples(delta)
        expected = (
            {(0, low), (1, low), (low, high), (2, high), (high, 8)},
            {(0, high), (1, low), (2, low), (low, high), (high, 8)},
        )
        for example, covers in zip(examples, expected, strict=True):
            self.assertEqual(example.shape, (3, 7))
            self.assertEqual(example.boundary_semantics, "constant_boundary_samples")
            self.assertTrue(all(type(v) in (int, Fraction) for v in example.values))
            self.assertIn(low, example.values)
            self.assertIn(high, example.values)
            poset = discrete_reeb_poset(example.values, example.edges)
            self.assertEqual((len(poset.classes), len(poset.cover_relations)), (6, 5))
            self.assertEqual(height_covers(poset), covers)
            self.assertIs(type(poset.heights[poset.heights.index(low)]), Fraction)
            self.assertIs(type(poset.heights[poset.heights.index(high)]), Fraction)
            connector = next((a, b) for a, b in poset.cover_relations
                             if poset.heights[a] == low and poset.heights[b] == high)
            self.assertEqual(poset.heights[connector[1]]-poset.heights[connector[0]], 2*delta)
        self.assertEqual(saddle_swap_examples(), examples)

    def test_resolution_changes_regular_samples_not_energy_span(self):
        for count in (2, 5, 11):
            example = resolution_chain(count)
            self.assertIsNone(example.shape)
            self.assertTrue(all(type(v) is Fraction for v in example.values))
            self.assertEqual((example.values[0], example.values[-1]), (0, 1))
            self.assertEqual({b-a for a, b in zip(example.values, example.values[1:])},
                             {Fraction(1, count-1)})
            poset = discrete_reeb_poset(example.values, example.edges)
            self.assertEqual(len(poset.classes), count)
            self.assertEqual(poset.cover_relations, example.edges)
            self.assertTrue(poset.cover_graph_is_tree)

    def test_checkerboard_retains_non_tree_cover_cycle(self):
        example = checkerboard_example()
        self.assertEqual(example.shape, (2, 2))
        self.assertEqual(example.values, (0, 2, 2, 0))
        self.assertEqual(len(example.edges), 4)
        poset = discrete_reeb_poset(example.values, example.edges)
        self.assertEqual(poset.classes, ((0,), (1,), (2,), (3,)))
        self.assertEqual(poset.cover_relations, ((0, 1), (0, 2), (3, 1), (3, 2)))
        self.assertFalse(poset.cover_graph_is_tree)

    def test_examples_are_immutable(self):
        example = hierarchy_examples()[0]
        with self.assertRaises(FrozenInstanceError):
            example.name = "changed"
        self.assertIsInstance(example.values, tuple)
        self.assertIsInstance(example.edges, tuple)
        self.assertTrue(all(isinstance(edge, tuple) for edge in example.edges))

    def test_rejects_inexact_or_invalid_parameters(self):
        for delta in (0.1, True, 0, 1):
            with self.subTest(delta=delta), self.assertRaises(TypeError):
                saddle_swap_examples(delta)
        for delta in (Fraction(0), Fraction(-1, 10), Fraction(1), Fraction(2)):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                saddle_swap_examples(delta)
        for count in (0, 1, True, 2.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                resolution_chain(count)


if __name__ == "__main__":
    unittest.main()
