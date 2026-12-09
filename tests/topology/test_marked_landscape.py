import unittest
from dataclasses import replace
from fractions import Fraction as F

import numpy as np

from vectorfield.topology.features.marked import marked_barcodes, marked_landscape
from vectorfield.topology.features.records import profile_records, same_pd_diagnostic


class ProfileLandscapeTests(unittest.TestCase):
    def test_same_pd_comb_and_balanced_have_identical_radial_channels(self):
        a, b = same_pd_diagnostic()
        self.assertNotEqual(a.triples, b.triples)
        for anchor in (-2, 0, F(1, 2), 3, F(21, 4), 6, 7, 8):
            self.assertEqual(marked_barcodes(a, anchor, cap=7), marked_barcodes(b, anchor, cap=7))
        u = marked_landscape(a, [F(3, 2), 3], [0, 0.2, 1, 3, 5], layers=3, cap=7)
        v = marked_landscape(b, [F(3, 2), 3], [0, 0.2, 1, 3, 5], layers=3, cap=7)
        self.assertEqual(u.shape, (2, 2, 3, 5))
        np.testing.assert_array_equal(u, v)

    def test_shared_cap_radii_and_sampling_validation(self):
        tree = profile_records([7, 4, 1])
        for bad in (None, 7, 5):
            with self.assertRaises(ValueError):
                marked_barcodes(tree, 3, cap=bad)
        for anchors, radii, layers in (
            ([], [0], 1),
            ([0], [], 1),
            ([0], [-1], 1),
            ([float("nan")], [0], 1),
            ([1], [0], True),
        ):
            with self.assertRaises(ValueError):
                marked_landscape(tree, anchors, radii, layers=layers, cap=9)
        self.assertEqual(marked_barcodes(tree, 11, cap=9), (((2, None),), ()))

    def test_exact_small_ordinate_at_large_radial_coordinate(self):
        base = 10**25
        tree = profile_records([base, base + 1, base + F(1, 2)])
        sample = marked_landscape(tree, [0], [base + F(3, 4)], 2, cap=base + 2)
        self.assertEqual(sample[0, 0, 1, 0], 0.25)
        self.assertEqual(sample[1, 0, 1, 0], 0.25)


class MarkedDiskLandscapeTests(unittest.TestCase):
    def setUp(self):
        from vectorfield.topology.disk_pcot import DiskPCOT

        self.segment = DiskPCOT((0, 3), ((0, 1),), 1)
        self.arms = DiskPCOT((0, 0, -3, 3, -2, 2), ((0, 5), (4, 1), (2, 4), (5, 3), (4, 5)), 0)

    def test_segment_interior_crossing_and_essential_bar(self):
        # At r<1 the section exists entirely within the open band.
        self.assertEqual(marked_barcodes(self.segment, 1), (((0, None),), ((0, 2),)))
        data = marked_landscape(self.segment, [1], [0, F(1, 2), 1, F(3, 2), 2, 3])
        np.testing.assert_array_equal(data[0, 0, 0], [0, 0.5, 1, 1.5, 2, 3])
        np.testing.assert_array_equal(data[1, 0, 0], [0, 0.5, 1, 0.5, 0, 0])
        self.assertFalse(data[:, :, 1, :].any())
        self.assertEqual(marked_barcodes(self.segment, 4), (((1, None),), ()))
        self.assertEqual(marked_barcodes(self.segment, -1), (((1, None),), ((1, 4),)))
        with self.assertRaises(ValueError):
            marked_barcodes(self.segment, 1, cap=6)

    def test_mark_swap_reaches_the_exact_marked_distance(self):
        from vectorfield.topology.disk_distance import marked_distance

        other = replace(self.arms, boundary=1)
        self.assertEqual(marked_distance(self.arms, other), 2)
        a = marked_landscape(self.arms, [0, 1, 2], [0, F(1, 2), 1, 2, 3])
        b = marked_landscape(other, [0, 1, 2], [0, F(1, 2), 1, 2, 3])
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual((a[1, 2, 0, 3], b[1, 2, 0, 3]), (0, 2))
        self.assertEqual(np.max(np.abs(a - b)), 2)

    def test_mixed_disks_with_same_nonempty_sublevel_diagram(self):
        from vectorfield.topology.disk_distance import marked_distance
        from vectorfield.topology.disk_pcot import DiskPCOT

        edges = ((0, 2), (1, 2), (2, 3), (3, 4), (3, 5))
        left = DiskPCOT((0, F(1, 4), F(1, 2), 1, 2, 3), edges, 5)
        right = replace(left, heights=(0, F(1, 4), F(1, 2), F(3, 2), 2, 3))
        # With a=0 all energies are nonnegative and the ordinary barcode
        # is precisely the observed sublevel barcode of H.
        expect = ((F(1, 4), F(1, 2)), (0, None))
        self.assertEqual(marked_barcodes(left, 0)[0], expect)
        self.assertEqual(marked_barcodes(right, 0)[0], expect)
        a = marked_landscape(left, [2], [F(1, 2)], 2)
        b = marked_landscape(right, [2], [F(1, 2)], 2)
        np.testing.assert_array_equal(a[:, 0, 1, 0], [0.5, 0.5])
        np.testing.assert_array_equal(b[:, 0, 1, 0], [0, 0])
        self.assertEqual(np.max(np.abs(a - b)), marked_distance(left, right))

    def test_rank_against_open_sections_and_inclusions(self):
        from vectorfield.topology.band_connectivity import OpenInterval
        from vectorfield.topology.disk_sections import disk_section, inclusion_map

        for tree in (self.segment, self.arms, replace(self.arms, boundary=1)):
            for a in (-3, -1, 0, F(2, 3), 1, 2, F(9, 2)):
                ordinary, relative = marked_barcodes(tree, a)
                samples = (F(1, 9), F(1, 2), 1, F(5, 3), 2, 3, 7)
                for j, s in enumerate(samples):
                    src = OpenInterval(a - s, a + s)
                    mark_s = disk_section(tree, src).boundary_component
                    for t in samples[j:]:
                        dst = OpenInterval(a - t, a + t)
                        mark_t = disk_section(tree, dst).boundary_component
                        images = inclusion_map(tree, src, dst)
                        ranks = (
                            len(set(images)),
                            len({y for x, y in enumerate(images) if x != mark_s and y != mark_t}),
                        )
                        for bars, rank in zip((ordinary, relative), ranks):
                            # Strict opens have numerical interval support b < s <= t <= d.
                            self.assertEqual(
                                sum(b < s and (d is None or t <= d) for b, d in bars),
                                rank,
                                (a, s, t, bars),
                            )

    def test_subdivision_and_profile_fast_formula_match_full_graph(self):
        from vectorfield.topology.disk_pcot import DiskPCOT

        refined = DiskPCOT((3, 0, 1, F(7, 3)), ((2, 3), (1, 2), (3, 0)), 0)
        for a in (-5, 0, F(1, 3), 1, F(7, 3), 3, 4):
            self.assertEqual(marked_barcodes(self.segment, a), marked_barcodes(refined, a))
        for rec in (*same_pd_diagnostic(), profile_records([0.5, 0.75, 0.25])):
            tree = rec.as_orbit_tree(8)
            disk = DiskPCOT(tree.heights, tree.edges, tree.boundary)
            for a in (-2, 0, F(1, 4), 0.5, 0.75, 1, 3, 7, 8, 9):
                self.assertEqual(marked_barcodes(disk, a), marked_barcodes(rec, a, cap=8))
