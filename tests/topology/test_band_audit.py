"""Representative endpoint strata, exact certificates, and rank witnesses."""

import itertools
import unittest
from fractions import Fraction
from unittest.mock import patch

from vectorfield.topology.band_audit import (
    AuditFailure,
    audit_interleaving,
    find_rank_obstruction,
    representative_endpoints,
)
from vectorfield.topology.band_connectivity import (
    ComponentMap,
    OpenInterval,
    RawBandConnectivity,
    SameGraphInterleaving,
    identity_interleaving,
)


class RepresentativeEndpointTests(unittest.TestCase):
    def test_zero_radius_includes_each_value_and_two_points_per_gap(self):
        field = RawBandConnectivity((0, 3), ((0, 1),))
        self.assertEqual(representative_endpoints((field,), 0), tuple(map(Fraction, (-2, -1, 0, 1, 2, 3, 4, 5))))

    def test_all_shifts_and_open_gap_representatives_are_exact(self):
        field = RawBandConnectivity((0,), ())
        endpoints = representative_endpoints((field,), Fraction(1, 2))
        critical = (Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(1))
        for value in critical:
            self.assertIn(value, endpoints)
        for lower, upper in itertools.pairwise(critical):
            self.assertEqual(len([point for point in endpoints if lower < point < upper]), 2)
        self.assertEqual(len([point for point in endpoints if point < critical[0]]), 2)
        self.assertEqual(len([point for point in endpoints if point > critical[-1]]), 2)
        self.assertTrue(all(type(value) is Fraction for value in endpoints))

    def test_two_endpoints_in_one_gap_represent_empty_raw_but_nonempty_shifted_section(self):
        field = RawBandConnectivity((0,), ())
        endpoints = representative_endpoints((field,), 1)
        inside = [point for point in endpoints if 0 < point < 1]
        interval = OpenInterval(*inside)
        self.assertEqual(field.query(interval).components, ())
        self.assertEqual(field.query(interval.expanded(1)).components, ((0,),))

    def test_large_integer_translation_does_not_round_representatives(self):
        base = 10**100
        field = RawBandConnectivity((base, base + 1), ((0, 1),))
        endpoints = representative_endpoints((field,), Fraction(1, 10))
        self.assertIn(Fraction(base) + Fraction(1, 10), endpoints)
        self.assertIn(Fraction(base + 1) - Fraction(1, 5), endpoints)

    def test_rejects_empty_fields_and_negative_radius(self):
        field = RawBandConnectivity((0,), ())
        with self.assertRaises(ValueError):
            representative_endpoints((), 0)
        with self.assertRaises(ValueError):
            representative_endpoints((field,), -1)


class InterleavingAuditTests(unittest.TestCase):
    square_edges = ((0, 1), (0, 2), (1, 3), (2, 3))

    def test_identity_counts_every_interval_and_adjacent_inclusion(self):
        field = RawBandConnectivity((0,), ())
        report = audit_interleaving(identity_interleaving(field, field))
        self.assertTrue(report.passed)
        self.assertEqual(report.endpoint_count, 5)
        self.assertEqual(report.interval_count, 10)
        self.assertEqual(report.roundtrip_checks, 20)
        self.assertEqual(report.naturality_checks, 24)
        self.assertEqual(report.checks, 44)

    def test_cyclic_graph_ties_and_exact_error_bound(self):
        left = RawBandConnectivity((0, 2, 2, 0), self.square_edges)
        right = RawBandConnectivity((Fraction(1, 4), 2, Fraction(9, 4), 0), self.square_edges)
        certificate = identity_interleaving(left, right, epsilon=Fraction(1, 4))
        report = audit_interleaving(certificate)
        self.assertTrue(report.passed)
        self.assertEqual(report.epsilon, Fraction(1, 4))
        count = report.endpoint_count
        self.assertEqual(report.roundtrip_checks, count * (count - 1))
        self.assertEqual(report.naturality_checks, 2 * (count - 1) * (count - 2))

    def test_modulo_constant_alignment_is_used_in_the_audit(self):
        left = RawBandConnectivity((0, 1, 2), ((0, 1), (1, 2)))
        right = left.translated(Fraction(7, 3))
        certificate = identity_interleaving(left, right, mod_constant=True)
        report = audit_interleaving(certificate)
        self.assertTrue(report.passed)
        self.assertEqual(report.epsilon, 0)

    def test_open_endpoints_and_zero_width_are_not_confused(self):
        field = RawBandConnectivity((0, 1, 2), ((0, 1), (1, 2)))
        self.assertEqual(field.query(OpenInterval(0, 1)).components, ())
        self.assertEqual(field.query(OpenInterval(0, 2)).components, ((1,),))
        self.assertTrue(audit_interleaving(identity_interleaving(field, field)).passed)

    def test_incorrect_maps_fail_the_audit_explicitly(self):
        field = RawBandConnectivity((0, 2, 2, 0), self.square_edges)
        certificate = identity_interleaving(field, field)
        original = SameGraphInterleaving.forward

        def incorrect(self, interval):
            mapping = original(self, interval)
            if len(mapping.source.components) == 2 and len(mapping.target.components) == 2:
                return ComponentMap(mapping.source, mapping.target, (1, 0))
            return mapping

        with (
            patch.object(SameGraphInterleaving, "forward", incorrect),
            self.assertRaises(AuditFailure),
        ):
            audit_interleaving(certificate)

    def test_grid_guard_applies_before_expensive_audit(self):
        field = RawBandConnectivity((0, 1, 2), ((0, 1), (1, 2)))
        certificate = identity_interleaving(field, field)
        with self.assertRaisesRegex(ValueError, "exceeding max_intervals"):
            audit_interleaving(certificate, max_intervals=5)
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                audit_interleaving(certificate, max_intervals=limit)

    def test_self_consistent_but_wrong_section_offsets_fail(self):
        field = RawBandConnectivity((0,), ())
        certificate = identity_interleaving(field, field)
        original_forward = SameGraphInterleaving.forward
        original_backward = SameGraphInterleaving.backward

        def wrong_forward(self, interval):
            return original_forward(self, interval.expanded(1))

        def wrong_backward(self, interval):
            return original_backward(self, interval.expanded(1))

        with (
            patch.object(SameGraphInterleaving, "forward", wrong_forward),
            patch.object(SameGraphInterleaving, "backward", wrong_backward),
            self.assertRaisesRegex(AuditFailure, "section endpoints"),
        ):
            audit_interleaving(certificate)


class RankObstructionTests(unittest.TestCase):
    square_edges = ((0, 1), (0, 2), (1, 3), (2, 3))

    def test_distinct_graphs_have_a_recheckable_zero_radius_obstruction(self):
        boundary = RawBandConnectivity((0, 2, 2, 0), self.square_edges)
        diagonal = RawBandConnectivity((0, 2, 2, 0), self.square_edges + ((0, 3),))
        witness = find_rank_obstruction(boundary, diagonal, 0)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.direction, "left_to_right")
        self.assertEqual((witness.source_image_size, witness.target_count), (2, 1))
        self.assertEqual(boundary.inclusion(witness.interval, witness.interval.expanded(2 * witness.epsilon)).image_size,
                         witness.source_image_size)
        self.assertEqual(len(diagonal.query(witness.interval.expanded(witness.epsilon)).components), witness.target_count)

    def test_both_obstruction_directions_are_checked(self):
        boundary = RawBandConnectivity((0, 2, 2, 0), self.square_edges)
        diagonal = RawBandConnectivity((0, 2, 2, 0), self.square_edges + ((0, 3),))
        witness = find_rank_obstruction(diagonal, boundary, 0)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.direction, "right_to_left")

    def test_positive_radius_obstruction_survives_relevant_expansion(self):
        boundary = RawBandConnectivity((0, 2, 2, 0), self.square_edges)
        diagonal = RawBandConnectivity((0, 2, 2, 0), self.square_edges + ((0, 3),))
        witness = find_rank_obstruction(boundary, diagonal, Fraction(1, 4))
        self.assertIsNotNone(witness)
        self.assertGreater(witness.source_image_size, witness.target_count)
        self.assertEqual(witness.epsilon, Fraction(1, 4))

    def test_valid_identity_interleaving_has_no_rank_obstruction(self):
        left = RawBandConnectivity((0, 1, 2), ((0, 1), (1, 2)))
        right = RawBandConnectivity((Fraction(1, 4), 1, Fraction(7, 4)), left.edges)
        self.assertIsNone(find_rank_obstruction(left, right, Fraction(1, 4)))

    def test_relabeling_does_not_create_an_intrinsic_rank_obstruction(self):
        field = RawBandConnectivity((0, 2, 2, 0), self.square_edges)
        permutation = (2, 0, 3, 1)
        values = [None] * 4
        for vertex, image in enumerate(permutation):
            values[image] = field.values[vertex]
        edges = tuple((permutation[left], permutation[right]) for left, right in field.edges)
        relabeled = RawBandConnectivity(tuple(values), edges)
        self.assertIsNone(find_rank_obstruction(field, relabeled, 0))

    def test_different_vertex_counts_are_supported(self):
        singleton = RawBandConnectivity((0,), ())
        plateau = RawBandConnectivity((0, 0, 0), ((0, 1), (1, 2)))
        self.assertIsNone(find_rank_obstruction(singleton, plateau, 0))

    def test_rank_search_guard_and_negative_radius(self):
        field = RawBandConnectivity((0, 1), ((0, 1),))
        with self.assertRaisesRegex(ValueError, "exceeding max_intervals"):
            find_rank_obstruction(field, field, 0, max_intervals=5)
        with self.assertRaises(ValueError):
            find_rank_obstruction(field, field, -1)


if __name__ == "__main__":
    unittest.main()
