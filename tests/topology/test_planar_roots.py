import unittest

from vectorfield.topology.disk_pcot import DiskPCOT
from vectorfield.topology.examples.mixed_disk import mixed_disk_example
from vectorfield.topology.planar_cot import PlanarNode, parse_planar_word
from vectorfield.topology.planar_roots import disk_word, expand_root
from vectorfield.topology.planar_transition import transitions


class PlanarRootTests(unittest.TestCase):
    def test_figure_eight_both_signs_preserve_regions_and_boundary_cycle(self):
        pairs = (
            ("b_empty+(b++)", "b_empty(b++,sigma-)"),
            ("b_empty-(b-+)", "b_empty(sigma+,b-+)"),
            ("beta_empty+(b--,{c+·c+(beta+{})·c+(b++)})",
             "b_empty(beta+{c+·c+(beta+{})·c+(b++)},b--)"),
            ("beta_empty-(sigma+,{c-·c-(b-+)})",
             "b_empty(sigma+,beta-{c-·c-(b-+)})"),
        )
        for special, general in pairs:
            with self.subTest(special=special):
                self.assertEqual(expand_root(parse_planar_word(special)), parse_planar_word(general))
        for text in ("a_empty(a+)", "b_empty(b++,b--)"):
            word = parse_planar_word(text)
            self.assertIs(expand_root(word), word)
        with self.assertRaises(ValueError):
            expand_root(PlanarNode("sigma+"))

    def test_physical_boundary_and_every_cut_of_oppositely_rotating_vortices(self):
        for orientation in (-1, 1):
            ribbon = mixed_disk_example(orientation=orientation).orbit
            disk = DiskPCOT.from_ribbon(ribbon)
            outer = disk_word(disk)
            self.assertEqual(outer.symbol, "beta_empty+" if orientation == 1 else "beta_empty-")
            self.assertEqual(outer.slots[1], ())
            self.assertEqual(expand_root(outer), parse_planar_word(ribbon.decode_boundary_cut_word()))
            for band in range(len(disk.edges)):
                with self.subTest(orientation=orientation, band=band):
                    self.assertEqual(disk_word(disk, band), parse_planar_word(ribbon.decode_cut_word(band)))
            with self.assertRaises(ValueError):
                disk_word(disk, False)

    def test_single_center_and_regular_subdivision_give_same_root(self):
        plain = DiskPCOT((0, 2), ((0, 1),), boundary=0)
        divided = DiskPCOT((0, 1, 2), ((0, 1), (1, 2)), boundary=0)
        self.assertEqual(disk_word(plain), parse_planar_word("beta_empty-(sigma+,{})"))
        self.assertEqual(disk_word(plain), disk_word(divided))

    def test_boundary_pinching_exposes_general_cut_but_interior_edits_keep_root(self):
        closed = parse_planar_word("beta_empty+(b--{b--,sigma-},{c+})")
        pinched = parse_planar_word("b_empty(b++{beta+{},sigma+},b--{b--,sigma-})")
        self.assertEqual([result.word for result in transitions(closed, "P01")], [pinched])
        self.assertIn(expand_root(closed),
                      [result.word for result in transitions(pinched, "P01", reverse=True)])
        inside = transitions(closed, "H01")
        self.assertTrue(inside)
        self.assertEqual({result.word.symbol for result in inside}, {"beta_empty+"})


if __name__ == "__main__":
    unittest.main()
