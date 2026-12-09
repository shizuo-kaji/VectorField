"""Exact lossless height-tree storage and the restricted analytic COT decoder."""

import json
import unittest
from dataclasses import replace
from fractions import Fraction
from itertools import permutations
from types import SimpleNamespace

from vectorfield.topology.examples.analytic import visual_examples
from vectorfield.topology.orbit_tree import OrbitTree, from_visual_example


class OrbitTreeCodecTests(unittest.TestCase):
    def test_all_analytic_examples_round_trip_without_symbol_fields(self):
        for example in visual_examples():
            with self.subTest(example=example.id):
                tree = from_visual_example(example)
                self.assertEqual(len(tree.heights), len(example.nodes))
                self.assertEqual(len(tree.edges), len(example.bands))
                self.assertTrue(all(type(height) is Fraction for height in tree.heights))
                data = tree.to_dict()
                self.assertEqual(set(data), {"schema", "heights", "edges", "boundary", "orientation"})
                self.assertEqual(OrbitTree.from_dict(json.loads(json.dumps(data))), tree)

    def test_large_rationals_do_not_pass_through_float(self):
        base = 10**100
        tree = OrbitTree((base, Fraction(3 * base + 1, 3)), ((0, 1),), 1)
        restored = OrbitTree.from_dict(json.loads(json.dumps(tree.to_dict())))
        self.assertEqual(restored, tree)
        self.assertEqual(restored.heights[1] - restored.heights[0], Fraction(1, 3))

    def test_adapter_uses_no_hidden_types_or_precomputed_children(self):
        # These objects deliberately lack kind, critical_ids, children, cap,
        # and root_id.  Node order and textual IDs carry no topological order.
        example = SimpleNamespace(
            nodes=(SimpleNamespace(id="cap", height=2),
                   SimpleNamespace(id="merge", height=1),
                   SimpleNamespace(id="right", height=Fraction(1, 2)),
                   SimpleNamespace(id="left", height=0)),
            bands=(SimpleNamespace(source="right", target="merge"),
                   SimpleNamespace(source="merge", target="cap"),
                   SimpleNamespace(source="left", target="merge")),
        )
        tree = from_visual_example(example)
        self.assertEqual(tree.boundary, 0)
        self.assertEqual(tree.decode_interior_word(), "b--{sigma_-,sigma_-}")

    def test_regular_subdivision_is_preserved_but_has_no_cot_symbol(self):
        tree = OrbitTree((0, Fraction(1, 3), 2), ((1, 2), (0, 1)), 2)
        self.assertEqual(tree.decode_interior_word(), "sigma_-")
        self.assertEqual(len(OrbitTree.from_dict(tree.to_dict()).heights), 3)
        self.assertEqual(tree.edges, ((0, 1), (1, 2)))

    def test_nonbinary_component_is_preserved_and_decoder_rejects_it(self):
        example = next(example for example in visual_examples() if example.id == "triple_equal")
        tree = from_visual_example(example)
        self.assertEqual(sorted(map(len, tree.children)), [0, 0, 0, 1, 3])
        self.assertEqual(OrbitTree.from_dict(tree.to_dict()), tree)
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            tree.decode_interior_word()

    def test_json_rejects_inexact_noncanonical_or_label_augmented_data(self):
        tree = OrbitTree((0, 1), ((0, 1),), 1)
        for bad in (0, 0.5, "0.0", "00", "0/1", "1/0", "nan", "1/2/3"):
            data = tree.to_dict()
            data["heights"][0] = bad
            with self.subTest(height=bad), self.assertRaises(ValueError):
                OrbitTree.from_dict(data)
        data = tree.to_dict()
        data["cot_type"] = "sigma_-"
        with self.assertRaises(ValueError):
            OrbitTree.from_dict(data)
        data = tree.to_dict()
        data["schema"] = "unknown"
        with self.assertRaises(ValueError):
            OrbitTree.from_dict(data)


class OrbitTreeDecoderTests(unittest.TestCase):
    def test_expected_interior_words_for_supported_analytic_toys(self):
        expected = {
            "single": "sigma_-",
            "double_equal": "b--{sigma_-,sigma_-}",
            "double_unequal": "b--{sigma_-,sigma_-}",
            "triple_nested": "b--{b--{sigma_-,sigma_-},sigma_-}",
        }
        for example in visual_examples():
            if example.id in expected:
                with self.subTest(example=example.id):
                    self.assertEqual(from_visual_example(example).decode_interior_word(), expected[example.id])

    def test_orientation_is_explicit_metadata(self):
        example = next(example for example in visual_examples() if example.id == "double_equal")
        forward = from_visual_example(example)
        reverse = from_visual_example(example, orientation=-1)
        self.assertEqual(reverse.heights, forward.heights)
        self.assertEqual(reverse.edges, forward.edges)
        self.assertEqual(reverse.decode_interior_word(), "b++{sigma_+,sigma_+}")
        self.assertEqual(OrbitTree.from_dict(reverse.to_dict()).orientation, -1)

    def test_decoder_is_invariant_under_all_vertex_relabelings(self):
        example = next(example for example in visual_examples() if example.id == "triple_nested")
        tree = from_visual_example(example)
        expected = tree.decode_interior_word()
        for permutation in permutations(range(len(tree.heights))):
            relabeled = tree.relabel(permutation)
            self.assertEqual(relabeled.decode_interior_word(), expected)
            inverse = tuple(permutation.index(vertex) for vertex in range(len(permutation)))
            self.assertEqual(relabeled.relabel(inverse), tree)

    def test_word_forgets_energy_but_codec_does_not(self):
        examples = {example.id: example for example in visual_examples()}
        equal = from_visual_example(examples["double_equal"])
        unequal = from_visual_example(examples["double_unequal"])
        self.assertEqual(equal.decode_interior_word(), unequal.decode_interior_word())
        self.assertNotEqual(equal.heights, unequal.heights)


class OrbitTreeValidationTests(unittest.TestCase):
    def test_invalid_input_is_rejected_instead_of_repaired(self):
        cases = (
            ((0,), (), 0),  # no regular boundary band
            ((0, 1), ((0, 1),), True),
            ((0, 1), ((0, 1),), 3),
            ((0, 1), ((1, 0),), 1),
            ((0, 1), ((0, 0),), 1),
            ((0, 1), ((0, 2),), 1),
            ((0, 1), ((False, 1),), 1),
            ((0, 1), ((0, 1, 0),), 1),
            ((0, 1), ((0, 1), (0, 1)), 1),
            ((0, 1, 2), ((0, 2), (1, 2)), 2),  # boundary is a junction
            ((0, 1, 2), ((0, 1),), 2),
            ((0, 0, 2), ((0, 1), (1, 2)), 2),  # zero-height edge
            ((0, 2, 2), ((0, 1), (0, 2)), 2),  # nonunique maximum
            ((0, 2, 1, 3), ((0, 1), (0, 2), (1, 3)), 3),  # split/local maximum
            ((0, 1, 2, 4), ((0, 1), (1, 2), (0, 2)), 3),  # cycle/disconnected cap
        )
        for heights, edges, boundary in cases:
            with self.subTest(heights=heights, edges=edges), self.assertRaises(ValueError):
                OrbitTree(heights, edges, boundary)

    def test_floats_booleans_and_invalid_orientation_are_rejected(self):
        for value in (0.0, float("nan"), float("inf"), True, "0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                OrbitTree((value, 2), ((0, 1),), 1)
        for orientation in (0, 2, True, -1.0, "-1"):
            with self.subTest(orientation=orientation), self.assertRaises(ValueError):
                OrbitTree((0, 2), ((0, 1),), 1, orientation)

    def test_bad_relabelings_are_rejected(self):
        tree = OrbitTree((0, 2), ((0, 1),), 1)
        for permutation in ((0,), (0, 0), (0, 2), (True, 0)):
            with self.subTest(permutation=permutation), self.assertRaises(ValueError):
                tree.relabel(permutation)

    def test_adapter_rejects_bad_ids_and_ambiguous_boundary(self):
        example = next(example for example in visual_examples() if example.id == "single")
        duplicate = replace(example, nodes=(example.nodes[0], example.nodes[0]))
        unknown = replace(example, bands=(replace(example.bands[0], source="missing"),))
        tied = replace(example, nodes=tuple(replace(node, height=2) for node in example.nodes))
        for invalid in (duplicate, unknown, tied):
            with self.assertRaises(ValueError):
                from_visual_example(invalid)


if __name__ == "__main__":
    unittest.main()
