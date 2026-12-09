"""Lossless structure, explicit unknown annotations, and exact JSON values."""

import copy
import json
import math
import unittest
from dataclasses import replace
from fractions import Fraction

from vectorfield.topology.interval_diagram import IntervalDiagram, interval_diagram
from vectorfield.topology.reeb_order import FiniteReebPoset, discrete_reeb_poset


class IntervalDiagramStructureTests(unittest.TestCase):
    square_edges = ((0, 1), (0, 2), (1, 3), (2, 3))

    def assert_round_trip(self, poset):
        diagram = interval_diagram(poset)
        self.assertEqual(diagram.to_poset(), poset)
        decoded = IntervalDiagram.from_json_dict(json.loads(json.dumps(diagram.to_json_dict())))
        self.assertEqual(decoded, diagram)
        self.assertEqual(decoded.to_poset(), poset)
        return diagram

    def test_chain_retains_all_observed_internal_classes(self):
        poset = discrete_reeb_poset([0, 2, 7, 10], [(0, 1), (1, 2), (2, 3)])
        diagram = self.assert_round_trip(poset)
        self.assertEqual([node.class_id for node in diagram.junctions], [0, 3])
        self.assertEqual(len(diagram.bands), 1)
        band = diagram.bands[0]
        self.assertEqual(band.class_ids, (0, 1, 2, 3))
        self.assertEqual(band.heights, (0, 2, 7, 10))
        self.assertEqual(band.members, ((0,), (1,), (2,), (3,)))
        self.assertEqual(band.extent, (0, 10))
        self.assertEqual((band.source, band.target), (0, 3))
        self.assertEqual(diagram.classes, poset.classes)
        self.assertEqual(diagram.class_of, poset.class_of)

    def test_singleton_has_one_junction_and_no_synthetic_band(self):
        diagram = self.assert_round_trip(discrete_reeb_poset([5], []))
        self.assertEqual(len(diagram.junctions), 1)
        self.assertEqual(diagram.bands, ())
        self.assertEqual((diagram.junctions[0].indegree, diagram.junctions[0].outdegree), (0, 0))

    def test_constant_plateau_keeps_every_original_sample(self):
        diagram = self.assert_round_trip(discrete_reeb_poset([3, 3, 3, 3], self.square_edges))
        self.assertEqual(diagram.junctions[0].members, (0, 1, 2, 3))
        self.assertEqual(diagram.class_of, (0, 0, 0, 0))
        self.assertEqual(diagram.bands, ())

    def test_v_and_inverted_v_keep_branch_junctions(self):
        for diagonal, expected in (((0, 3), ((0, 1), (0, 2))), ((1, 2), ((0, 1), (2, 1)))):
            with self.subTest(diagonal=diagonal):
                diagram = self.assert_round_trip(discrete_reeb_poset([0, 2, 2, 0], self.square_edges + (diagonal,)))
                self.assertEqual(len(diagram.junctions), 3)
                self.assertEqual(tuple((band.source, band.target) for band in diagram.bands), expected)

    def test_undirected_cycle_is_not_forced_into_a_tree(self):
        diagram = self.assert_round_trip(discrete_reeb_poset([0, 2, 2, 0], self.square_edges))
        self.assertEqual(len(diagram.junctions), 4)
        self.assertEqual(len(diagram.bands), 4)
        self.assertFalse(diagram.to_poset().cover_graph_is_tree)

    def test_nonplanar_k33_cover_graph_is_preserved(self):
        edges = [(low, high) for low in range(3) for high in range(3, 6)]
        diagram = self.assert_round_trip(discrete_reeb_poset([0, 0, 0, 1, 1, 1], edges))
        self.assertEqual(len(diagram.junctions), 6)
        self.assertEqual(len(diagram.bands), 9)
        self.assertFalse(diagram.to_poset().cover_graph_is_tree)

    def test_parallel_maximal_paths_preserve_distinct_internal_records(self):
        # A canonical height-compatible finite poset need not be the discrete
        # poset of its own Hasse adjacency.  This diamond tests the layout alone.
        order = ((0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 3), (2, 2), (2, 3), (3, 3))
        poset = FiniteReebPoset(
            classes=((0,), (1,), (2,), (3,)), heights=(0, 1, 2, 3),
            class_of=(0, 1, 2, 3), order_pairs=order,
            cover_relations=((0, 1), (0, 2), (1, 3), (2, 3)),
            quasiorder_pairs=order, cover_graph_is_tree=False,
        )
        diagram = self.assert_round_trip(poset)
        self.assertEqual(tuple(band.class_ids for band in diagram.bands), ((0, 1, 3), (0, 2, 3)))
        self.assertEqual(tuple((band.source, band.target) for band in diagram.bands), ((0, 3), (0, 3)))

    def test_collapsed_nonlevel_equivalence_preserves_provenance(self):
        diagram = self.assert_round_trip(discrete_reeb_poset([0, 1, 2, 1], [(0, 1), (1, 2), (2, 3), (3, 0)]))
        self.assertEqual(diagram.bands[0].members, ((0,), (1, 3), (2,)))
        self.assertEqual(diagram.bands[0].class_ids, (0, 1, 2))

    def test_cot_labels_and_cyclic_order_are_explicitly_unknown(self):
        diagram = self.assert_round_trip(discrete_reeb_poset([0, 2, 2, 0], self.square_edges))
        for node in diagram.junctions:
            self.assertIsNone(node.cot_type)
            self.assertIsNone(node.cyclic_order)
            self.assertIn((node.indegree, node.outdegree), ((0, 2), (2, 0)))
        self.assertTrue(all(band.cot_type is None for band in diagram.bands))

    def test_original_class_ids_are_not_sorted_by_height(self):
        diagram = self.assert_round_trip(discrete_reeb_poset([5, 3, 0], [(0, 1), (1, 2)]))
        self.assertEqual(tuple(node.class_id for node in diagram.junctions), (0, 2))
        self.assertEqual(diagram.bands[0].class_ids, (2, 1, 0))
        self.assertEqual(diagram.bands[0].heights, (0, 3, 5))


class IntervalDiagramExactJsonTests(unittest.TestCase):
    def test_large_integer_and_fraction_values_use_exact_string_tags(self):
        base = 10**100
        values = [base, Fraction(3 * base + 1, 3), base + 1]
        diagram = interval_diagram(discrete_reeb_poset(values, [(0, 1), (1, 2)]))
        data = diagram.to_json_dict()
        self.assertEqual(data["heights"][0], {"kind": "int", "value": str(base)})
        self.assertEqual(data["heights"][1], {"kind": "rational", "numerator": str(3 * base + 1), "denominator": "3"})
        restored = IntervalDiagram.from_json_dict(json.loads(json.dumps(data)))
        self.assertEqual(restored.heights, tuple(values))
        self.assertEqual(tuple(type(value) for value in restored.heights), (int, Fraction, int))

    def test_floats_preserve_hex_bits_and_signed_zero(self):
        values = [-0.0, math.nextafter(0.0, 1.0), 0.1]
        diagram = interval_diagram(discrete_reeb_poset(values, [(0, 1), (1, 2)]))
        restored = IntervalDiagram.from_json_dict(json.loads(json.dumps(diagram.to_json_dict())))
        self.assertEqual(tuple(value.hex() for value in restored.heights), tuple(value.hex() for value in values))

    def test_json_rejects_invented_intermediate_height(self):
        data = interval_diagram(discrete_reeb_poset([0, 2, 5], [(0, 1), (1, 2)])).to_json_dict()
        data["bands"][0]["heights"][1] = {"kind": "int", "value": "3"}
        with self.assertRaises(ValueError):
            IntervalDiagram.from_json_dict(data)

    def test_json_rejects_lost_internal_class(self):
        data = interval_diagram(discrete_reeb_poset([0, 2, 5], [(0, 1), (1, 2)])).to_json_dict()
        for field in ("class_ids", "heights", "members"):
            del data["bands"][0][field][1]
        with self.assertRaises(ValueError):
            IntervalDiagram.from_json_dict(data)

    def test_json_rejects_unsupported_annotation_and_incorrect_extent(self):
        data = interval_diagram(discrete_reeb_poset([0, 2], [(0, 1)])).to_json_dict()
        annotated = copy.deepcopy(data)
        annotated["junctions"][0]["cot_type"] = "center"
        with self.assertRaises(ValueError):
            IntervalDiagram.from_json_dict(annotated)
        incorrect = copy.deepcopy(data)
        incorrect["bands"][0]["extent"][1] = {"kind": "int", "value": "9"}
        with self.assertRaises(ValueError):
            IntervalDiagram.from_json_dict(incorrect)

    def test_json_rejects_inexact_or_noncanonical_numeric_encodings(self):
        data = interval_diagram(discrete_reeb_poset([1], [])).to_json_dict()
        for encoding in ({"kind": "int", "value": 1}, {"kind": "int", "value": "01"},
                         {"kind": "float", "hex": "nan"}, {"kind": "rational", "numerator": "1", "denominator": "0"}):
            altered = copy.deepcopy(data)
            altered["heights"][0] = encoding
            with self.subTest(encoding=encoding), self.assertRaises(ValueError):
                IntervalDiagram.from_json_dict(altered)

    def test_invalid_input_relations_are_not_silently_repaired(self):
        poset = discrete_reeb_poset([0, 1, 2], [(0, 1), (1, 2)])
        with self.assertRaises(ValueError):
            interval_diagram(replace(poset, quasiorder_pairs=((0, 0),)))
        with self.assertRaises(ValueError):
            interval_diagram(replace(poset, cover_relations=((0, 1), (0, 2), (1, 2))))


if __name__ == "__main__":
    unittest.main()
