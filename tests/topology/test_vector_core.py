import unittest
from fractions import Fraction

import numpy as np

from vectorfield.topology.features.records import (
    ProfileVectorizer,
    _attachment_weights,
    disk_records,
    profile_records,
    same_pd_diagnostic,
)


class VectorCoreTests(unittest.TestCase):
    def test_endpoints_plateau_and_constant(self):
        for values in ([12], [5, 5, 5], [3, 2, 2, 1], [0, 3, 7]):
            record = profile_records(values)
            self.assertEqual(record.triples, ())
            self.assertEqual(record.essential_birth, min(values))
            self.assertEqual(record.maximum, max(values))
            self.assertEqual(record.heights, (min(values),))
        self.assertEqual(profile_records([2, 4, 4, 1]).triples, ((2, 4, 1),))
        tree = profile_records([3, 1, 7, 4, 5, 6])
        self.assertEqual(tree.triples, ((4, 7, 1),))
        self.assertEqual(profile_records([2, 4, 4, 1]).triples, profile_records([2, 4, 1]).triples)
        for bad in ([], [False, 0], [0, float("inf")], np.zeros((2, 2))):
            with self.assertRaises(ValueError):
                profile_records(bad)

    def test_distinguishes_exact_heights_and_preserves_weak_extrema(self):
        nearly = Fraction(10**50 - 1, 10**50)
        self.assertEqual(profile_records([0, 1, nearly]).triples, ((nearly, 1, 0),))
        huge = 2**63
        self.assertEqual(
            profile_records([huge, huge + 2, huge + 1]).triples, ((huge + 1, huge + 2, huge),)
        )
        self.assertEqual(profile_records(np.array([1, 2, 0], dtype=np.int64)).triples, ((1, 2, 0),))

    def test_simultaneous_multiway_merge_and_tied_births(self):
        a = profile_records([0, 5, 3, 5, 5, 0, 5, 1])
        self.assertEqual(a.n_multifurcations, 1)
        self.assertEqual(a.n_tied_merges, 1)
        self.assertEqual(a.triples, ((0, 5, 0), (1, 5, 0), (3, 5, 0)))
        # All three deaths attach directly to the simultaneous 4-child node.
        self.assertEqual(len(set(a.death_nodes)), 1)
        b = profile_records([1, 5, 0, 5, 3, 5, 0])
        vectorizer = ProfileVectorizer().fit([a])
        for data in vectorizer.transform_all([a, b]).values():
            np.testing.assert_array_equal(data[0], data[1])

    def test_same_diagram_and_order_independent_attachment_signal(self):
        a, b = same_pd_diagnostic()
        self.assertEqual(a.essential_birth, b.essential_birth)
        self.assertEqual(a.pairs, ((1, 6), (2, 5), (3, 4)))
        self.assertEqual(a.pairs, b.pairs)
        self.assertEqual(a.triples[-1], (3, 4, 2))
        self.assertEqual(b.triples[-1], (3, 4, 0))
        reverse_b = profile_records([2, 5, 1, 6, 3, 4, 0])
        model = ProfileVectorizer().fit([a, b])
        for name, arr in model.transform_all([a, b, reverse_b]).items():
            self.assertEqual(arr.shape, (3, model.dimensions[name]))
            np.testing.assert_array_equal(arr[1], arr[2])
            if name.startswith("attachment_"):
                self.assertGreater(np.linalg.norm(arr[0] - arr[1]), 0.001)
            else:
                np.testing.assert_array_equal(arr[0], arr[1])

    def test_sampling_gaussian_mass_and_tent_formula(self):
        from scipy.special import ndtr

        r = profile_records([0, 2, 1])
        model = ProfileVectorizer(resolution=4, layers=2, landscape_samples=5).fit([r])
        data = model.transform_all([r])
        finite = data["pi"].reshape(4, 4)
        # Both birth and lifetime equal 1/2 after dividing by the training span.
        mass = np.diff(ndtr((np.arange(5) / 4 - 0.5) / (1.5 / 4)))
        np.testing.assert_allclose(finite, 0.5 * np.outer(mass, mass))
        np.testing.assert_allclose(data["attachment_pi"], data["pi"] * 0.5)
        np.testing.assert_allclose(data["landscape"], [[0, 0, 0, 0.25, 0, 0, 0, 0, 0, 0]])
        np.testing.assert_allclose(data["attachment_landscape"], data["landscape"] * 0.5)
        for name, arr in data.items():
            np.testing.assert_array_equal(arr, model.transform([r], name))

    def test_window_damps_immediate_parent_switch(self):
        delta = Fraction(1, 10000)
        a = profile_records([0, 4 + delta, 1, 4, 2])
        b = profile_records([0, 4, 1, 4 + delta, 2])
        i = next(i for i, row in enumerate(a.triples) if row[0] == 2)
        j = next(i for i, row in enumerate(b.triples) if row[0] == 2)
        self.assertEqual((a.triples[i][2], b.triples[j][2]), (1, 0))
        diff = abs(_attachment_weights(a, 5.0)[i] - _attachment_weights(b, 5.0)[j])
        self.assertAlmostEqual(diff, float(delta) / ((5 / 8) * 5))

    def test_grid_fit_uses_training_only(self):
        train, _ = same_pd_diagnostic()
        heldout = profile_records([-100, 900, 0])
        model = ProfileVectorizer().fit([train])
        before = model.transform_all([train])
        together = model.transform_all([heldout, train])
        self.assertEqual((model.bounds_, model.scale_), ((0, 6), 6))
        for k in before:
            np.testing.assert_array_equal(before[k][0], together[k][1])
        with self.assertRaises(ValueError):
            ProfileVectorizer().transform([train])
        constant = profile_records([20, 20])
        flat = ProfileVectorizer().fit([constant])
        self.assertEqual(flat.scale_, 1)
        self.assertFalse(flat.transform([constant]).any())

    def test_128_well_inputs_agree_with_independent_legacy_encoder(self):
        from vectorfield.topology.branch_display import decompose_branches
        from vectorfield.topology.disk_pcot import DiskPCOT
        from vectorfield.topology.examples.complex_flow import make_complex_flow

        flow = make_complex_flow(128)
        tree = flow.tree
        disk = DiskPCOT(tree.heights, tree.edges, tree.boundary, tree.orientation)
        known = disk_records(disk)
        sampled = profile_records(flow.critical_heights)
        expected = sorted(
            (Fraction(row["birth"]), Fraction(row["death"]), Fraction(row["parent_birth"]))
            for row in decompose_branches(tree).to_numeric_atoms()["finite_atoms"]
        )
        self.assertEqual(len(expected), 127)
        self.assertEqual(known.triples, tuple(expected))
        self.assertEqual(sampled.triples, known.triples)
        self.assertEqual(sampled.maximum, known.maximum)
        for k, features in ProfileVectorizer().fit([known]).transform_all([known, sampled]).items():
            np.testing.assert_allclose(features[0], features[1], err_msg=k)
        self.assertEqual(sampled.as_orbit_tree(flow.cap).heights[-1], flow.cap)
        with self.assertRaises(ValueError):
            sampled.as_orbit_tree(sampled.maximum)

    def test_mixed_disk_is_rejected(self):
        from vectorfield.topology.disk_pcot import DiskPCOT
        from vectorfield.topology.examples.mixed_disk import mixed_disk_example

        with self.assertRaises(ValueError):
            disk_records(DiskPCOT.from_ribbon(mixed_disk_example().orbit))
