"""Serialization, decoding and admissibility of single-boundary Morse disk carriers."""

import json
import unittest
from fractions import Fraction

from vectorfield.topology.disk_ribbon import MorseDiskRibbon
from vectorfield.topology.examples.ribbon import doublewell_example, interleaved_bouquet
from vectorfield.topology.ribbon_orbit import BandAttachment, CriticalRibbonFiber


class MorseDiskRibbonTests(unittest.TestCase):
    def setUp(self):
        example = doublewell_example().orbit
        self.heights = example.tree.heights
        self.edges = example.tree.edges
        self.fibers = example.fibers

    def test_matches_existing_disk_on_every_regular_band(self):
        for orientation in (-1, 1):
            legacy = doublewell_example(orientation=orientation).orbit
            disk = MorseDiskRibbon(legacy.tree.heights, legacy.tree.edges,
                                   legacy.tree.boundary, orientation, legacy.fibers)
            for band in range(len(legacy.tree.edges)):
                with self.subTest(orientation=orientation, band=band):
                    self.assertEqual(disk.decode_cut_word(band), legacy.decode_cut_word(band))
            boundary_band = legacy.tree.edges.index((2, 3))
            self.assertEqual(disk.decode_boundary_cut_word(), disk.decode_cut_word(boundary_band))

    def test_exact_roundtrip_and_no_cot_labels(self):
        saddle = Fraction(10**80 + 1, 10**80)
        disk = MorseDiskRibbon((0, 0, saddle, 2), self.edges, 3, 1, self.fibers)
        data = disk.to_dict()
        self.assertEqual(data["heights"], ["0", "0", str(saddle), "2"])
        encoded = json.dumps(data)
        for symbol in ("sigma_", "beta_", "b_empty", "b--"):
            self.assertNotIn(symbol, encoded)
        restored = MorseDiskRibbon.from_dict(json.loads(encoded))
        self.assertEqual(restored.to_dict(), data)
        self.assertEqual(restored.decode_boundary_cut_word(),
                         "b_empty(b--{sigma_-,sigma_-},beta_+{})")

    def test_noncanonical_serialized_heights_or_extra_labels_rejected(self):
        disk = MorseDiskRibbon(self.heights, self.edges, 3, 1, self.fibers)
        for invalid in (1, True, 0.25, "1.0", "2/8", " 1/4", "1/0"):
            data = disk.to_dict()
            data["heights"][2] = invalid
            with self.subTest(height=invalid), self.assertRaises(ValueError):
                MorseDiskRibbon.from_dict(data)
        data = disk.to_dict()
        data["cot_word"] = disk.decode_boundary_cut_word()
        with self.assertRaises(ValueError):
            MorseDiskRibbon.from_dict(data)

    def test_low_boundary_and_maximum_with_monotone_subdivision(self):
        # The disk has a center at its unique maximum; the boundary is lower.
        for orientation, expected in ((1, "b_empty(beta_-{},sigma_+)"),
                                      (-1, "b_empty(sigma_-,beta_+{})")):
            disk = MorseDiskRibbon((3, 1, 2), ((1, 2), (2, 0)), 1, orientation, ())
            self.assertEqual(disk.decode_boundary_cut_word(), expected)
            for band in (0, 1):
                with self.subTest(orientation=orientation, band=band):
                    self.assertEqual(disk.decode_cut_word(band), expected)

    def test_reordering_bands_transports_attachments_and_preserves_cut_words(self):
        original = MorseDiskRibbon(self.heights, self.edges, 3, 1, self.fibers)
        new_edges = self.edges[::-1]
        new_index = [new_edges.index(edge) for edge in self.edges]
        original_fiber, = self.fibers
        fiber = CriticalRibbonFiber(original_fiber.vertex, original_fiber.ribbon, tuple(
            BandAttachment(new_index[a.band], a.boundary_dart) for a in original_fiber.attachments
        ))
        reordered = MorseDiskRibbon(self.heights, new_edges, 3, 1, (fiber,))
        self.assertEqual(reordered.edges, new_edges)
        restored = MorseDiskRibbon.from_dict(json.loads(json.dumps(reordered.to_dict())))
        self.assertEqual(restored.edges, new_edges)
        for old_band, new_band in enumerate(new_index):
            with self.subTest(band=old_band):
                self.assertEqual(restored.decode_cut_word(new_band), original.decode_cut_word(old_band))
        # Reversing this particular edge list exchanges an upper and a lower walk.
        with self.assertRaises(ValueError):
            MorseDiskRibbon(self.heights, new_edges, 3, 1, self.fibers)

    def test_invalid_global_incidence_is_rejected(self):
        cases = (
            ("boundary is regular subdivision", (0, 1, 2), ((0, 1), (1, 2)), 1),
            ("interior degree two at extremum", (0, 1, 2), ((0, 2), (1, 2)), 0),
            ("cycle and isolated vertex", (0, 1, 2, 3), ((0, 1), (0, 2), (1, 2)), 3),
            ("two disconnected paths", (0, 1, 0, 1), ((0, 1), (2, 3)), 3),
            ("equal band endpoints", (0, 0), ((0, 1),), 1),
            ("edge points down", (1, 0), ((0, 1),), 1),
            ("duplicate band", (0, 1), ((0, 1), (0, 1)), 1),
            ("boolean vertex", (0, 1), ((False, 1),), 1),
            ("boolean boundary", (0, 1), ((0, 1),), True),
        )
        for name, heights, edges, boundary in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                MorseDiskRibbon(heights, edges, boundary, 1, ())

    def test_each_trivalent_vertex_needs_one_compatible_fiber(self):
        fiber, = self.fibers
        alternate = (BandAttachment(0, 0), BandAttachment(1, 3), BandAttachment(2, 1))
        missing_walk = (BandAttachment(0, 1), BandAttachment(1, 1), BandAttachment(2, 0))
        cases = (
            (),
            (fiber, fiber),
            (CriticalRibbonFiber(0, fiber.ribbon, fiber.attachments),),
            (CriticalRibbonFiber(2, fiber.ribbon, alternate),),
            (CriticalRibbonFiber(2, fiber.ribbon, missing_walk),),
            (CriticalRibbonFiber(2, interleaved_bouquet(), fiber.attachments),),
        )
        for fibers in cases:
            with self.subTest(fibers=fibers), self.assertRaises(ValueError):
                MorseDiskRibbon(self.heights, self.edges, 3, 1, fibers)


if __name__ == "__main__":
    unittest.main()
