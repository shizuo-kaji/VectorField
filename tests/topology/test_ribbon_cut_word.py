"""Rooted COT words from a cut through a regular band of a known disk flow."""

import unittest

from vectorfield.topology.examples.ribbon import doublewell_example, triplewell_example
from vectorfield.topology.orbit_tree import OrbitTree
from vectorfield.topology.ribbon_orbit import BandAttachment, CriticalRibbonFiber, RibbonOrbitTree


class RibbonCutWordTests(unittest.TestCase):
    def test_each_duffing_cut_and_time_orientation(self):
        for orientation, outer, inner in (
            (1, "b_empty(b--{sigma_-,sigma_-},beta_+{})",
             "b_empty(sigma_-,b+-(beta_+{},sigma_-))"),
            (-1, "b_empty(beta_-{},b++{sigma_+,sigma_+})",
             "b_empty(b-+(beta_-{},sigma_+),sigma_+)"),
        ):
            orbit = doublewell_example(orientation=orientation).orbit
            restored = RibbonOrbitTree.from_dict(orbit.to_dict())
            for edge, expected in (((2, 3), outer), ((0, 2), inner), ((1, 2), inner)):
                with self.subTest(orientation=orientation, edge=edge):
                    self.assertEqual(restored.decode_cut_word(restored.tree.edges.index(edge)), expected)

    def test_vertex_dart_and_band_ids_and_walk_representative(self):
        original = doublewell_example().orbit
        fiber, = original.fibers
        # Use the other dart in the outer boundary walk, and reverse record order.
        fiber = CriticalRibbonFiber(2, fiber.ribbon, (
            BandAttachment(2, 2), BandAttachment(1, 3), BandAttachment(0, 1),
        )).relabel_darts((1, 3, 0, 2))
        renamed = (3, 2, 0, 1)
        tree = original.tree.relabel(renamed)
        bands = [tree.edges.index((renamed[low], renamed[high]))
                 for low, high in original.tree.edges]
        changed = RibbonOrbitTree(tree, (CriticalRibbonFiber(
            renamed[2], fiber.ribbon,
            tuple(BandAttachment(bands[a.band], a.boundary_dart) for a in fiber.attachments),
        ),))
        for old_band, new_band in enumerate(bands):
            with self.subTest(band=old_band):
                self.assertEqual(changed.decode_cut_word(new_band), original.decode_cut_word(old_band))

    def test_center_and_physical_boundary_are_distinct_terminals(self):
        for orientation, expected in ((1, "b_empty(sigma_-,beta_+{})"),
                                      (-1, "b_empty(beta_-{},sigma_+)")):
            tree = OrbitTree((0, 1), ((0, 1),), boundary=1, orientation=orientation)
            with self.subTest(orientation=orientation):
                self.assertEqual(RibbonOrbitTree(tree, ()).decode_cut_word(0), expected)

    def test_subdivision_of_an_inner_band_preserves_its_cut_word(self):
        original = doublewell_example().orbit
        # ID 4 is a regular point inside the former band (0,2).
        tree = OrbitTree((0, 0, 2, 3, 1), ((0, 4), (4, 2), (1, 2), (2, 3)), 3)
        ribbon = original.fibers[0].ribbon
        fiber = CriticalRibbonFiber(2, ribbon, tuple(
            BandAttachment(tree.edges.index(edge), dart)
            for edge, dart in (((4, 2), 1), ((1, 2), 3), ((2, 3), 0))
        ))
        refined = RibbonOrbitTree(tree, (fiber,))
        for edge, old_edge in (((0, 4), (0, 2)), ((4, 2), (0, 2)),
                               ((1, 2), (1, 2)), ((2, 3), (2, 3))):
            with self.subTest(edge=edge):
                self.assertEqual(refined.decode_cut_word(tree.edges.index(edge)),
                                 original.decode_cut_word(original.tree.edges.index(old_edge)))

    def test_two_separate_saddle_fibers_on_one_root_to_center_path(self):
        ribbon = doublewell_example().ribbon
        tree = OrbitTree((0, 0, 1, 0, 2, 3), ((0, 2), (1, 2), (2, 4), (3, 4), (4, 5)), 5)
        lower = CriticalRibbonFiber(2, ribbon, (
            BandAttachment(0, 1), BandAttachment(1, 3), BandAttachment(2, 0),
        ))
        upper = CriticalRibbonFiber(4, ribbon, (
            BandAttachment(2, 1), BandAttachment(3, 3), BandAttachment(4, 0),
        ))
        orbit = RibbonOrbitTree(tree, (upper, lower))
        self.assertEqual(orbit.decode_cut_word(0), "b_empty(sigma_-,b+-(b+-(beta_+{},sigma_-),sigma_-))")
        self.assertEqual(orbit.decode_cut_word(2), "b_empty(b--{sigma_-,sigma_-},b+-(beta_+{},sigma_-))")
        self.assertEqual(orbit.decode_cut_word(4), "b_empty(b--{b--{sigma_-,sigma_-},sigma_-},beta_+{})")

    def test_cut_index_is_checked(self):
        orbit = doublewell_example().orbit
        for invalid in (-1, len(orbit.tree.edges), False, True, 1.0, "1", (0, 2)):
            with self.subTest(band=invalid), self.assertRaises(ValueError):
                orbit.decode_cut_word(invalid)

    def test_changing_cut_cannot_resolve_a_simultaneous_saddle_fiber(self):
        orbit = triplewell_example().orbit
        for cut in range(len(orbit.tree.edges)):
            with self.subTest(band=cut), self.assertRaises(ValueError):
                orbit.decode_cut_word(cut)


if __name__ == "__main__":
    unittest.main()
