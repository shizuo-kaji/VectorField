"""Compact marked trees versus geometric ribbons and independent cut words."""

import json
import unittest
from dataclasses import replace
from fractions import Fraction

from vectorfield.topology.disk_pcot import DiskPCOT
from vectorfield.topology.examples.mixed_disk import mixed_disk_example
from vectorfield.topology.examples.ribbon import doublewell_example, triplewell_example
from vectorfield.topology.ribbon_orbit import BandAttachment


class DiskPCOTTests(unittest.TestCase):
    def test_both_ribbon_sources_and_cuts(self):
        for orientation in (-1, 1):
            for source in (mixed_disk_example(orientation=orientation).orbit,
                           doublewell_example(orientation=orientation).orbit):
                tree = DiskPCOT.from_ribbon(source)
                payload = json.loads(json.dumps(tree.to_dict()))
                self.assertEqual(set(payload), {"schema", "heights", "edges", "boundary", "orientation"})
                self.assertEqual(payload["schema"], "disk-pcot-v1")
                restored = DiskPCOT.from_dict(payload)
                self.assertEqual(restored, tree)
                representative = restored.to_ribbon()
                self.assertEqual(DiskPCOT.from_ribbon(representative), restored)
                for band in range(len(tree.edges)):
                    self.assertEqual(restored.decode_cut_word(band), source.decode_cut_word(band))
                    self.assertEqual(representative.decode_cut_word(band), source.decode_cut_word(band))

    def test_opposite_rotations_and_degree_two_subdivision(self):
        # Split the saddle-to-cap edge of the tilted quartic at height 29/2.
        disk = DiskPCOT((-17, Fraction(57, 4), 15, 16, Fraction(29, 2)),
                        ((4, 3), (1, 2), (1, 4), (0, 1)), 3)
        boundary = "b_empty(b-+(sigma_-,sigma_+),beta_+{})"
        self.assertEqual(disk.decode_boundary_cut_word(), boundary)
        self.assertEqual([disk.decode_cut_word(i) for i in range(4)], [
            boundary,
            "b_empty(b-+(sigma_-,beta_+{}),sigma_+)",
            boundary,
            "b_empty(sigma_-,b++{beta_+{},sigma_+})",
        ])

    def test_representative_darts_and_singleton_swap_are_forgotten(self):
        source = mixed_disk_example().orbit
        fiber, = source.fibers
        # Dart 2 names the same double-dart walk as 0. The two one-dart
        # walks admit an orientation-preserving half turn of the bouquet.
        other = replace(fiber, attachments=(
            BandAttachment(0, 2), BandAttachment(1, 3), BandAttachment(2, 1),
        ))
        for f in (other, fiber.relabel_darts((2, 0, 3, 1))):
            encoded = replace(source, fibers=(f,))
            self.assertNotEqual(encoded.to_dict(), source.to_dict())
            self.assertEqual(DiskPCOT.from_ribbon(source), DiskPCOT.from_ribbon(encoded))

    def test_equal_height_saddles_in_separate_fibers(self):
        disk = DiskPCOT((0, 0, 0, 0, 1, 1, 2, 3),
                        ((0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6), (6, 7)), 7)
        pair = "b--{sigma_-,sigma_-}"
        self.assertEqual(disk.decode_boundary_cut_word(), f"b_empty(b--{{{pair},{pair}}},beta_+{{}})")

    def test_multiple_saddles_in_one_fiber_rejected(self):
        source = triplewell_example().orbit
        with self.assertRaisesRegex(ValueError, "single Morse saddle"):
            DiskPCOT.from_ribbon(source)
        with self.assertRaisesRegex(ValueError, "single Morse saddle"):
            DiskPCOT(source.tree.heights, source.tree.edges, source.tree.boundary)
        with self.assertRaises(ValueError):
            DiskPCOT.from_ribbon(source.tree)

    def test_compact_schema_and_structural_validation(self):
        tree = DiskPCOT((Fraction(-7, 4), 0), ((0, 1),), 0, -1)
        self.assertEqual(tree.to_dict()["heights"], ["-7/4", "0"])
        self.assertEqual(tree.decode_boundary_cut_word(), "b_empty(sigma_-,beta_+{})")
        self.assertEqual(tree.to_ribbon().fibers, ())
        for patch in ({"schema": "morse-disk-ribbon-v1"}, {"heights": ["-14/8", "0"]},
                      {"heights": [0.0, "0"]}, {"edges": [None]}, {"edges": [[1, 0]]},
                      {"boundary": True}, {"orientation": 0}, {"fibers": []}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                DiskPCOT.from_dict({**tree.to_dict(), **patch})
        for band in (-1, 1, False):
            with self.assertRaises(ValueError):
                tree.decode_cut_word(band)
        # Three higher or three lower ports can never alternate at a Morse saddle.
        for heights, edges in (((2, 0, 0, 0), ((1, 0), (2, 0), (3, 0))),
                               ((0, 2, 2, 2), ((0, 1), (0, 2), (0, 3)))):
            with self.assertRaises(ValueError):
                DiskPCOT(heights, edges, 3)
