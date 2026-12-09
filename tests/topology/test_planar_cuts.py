import unittest

from vectorfield.topology.disk_pcot import DiskPCOT
from vectorfield.topology.examples.mixed_disk import mixed_disk_example
from vectorfield.topology.examples.ribbon import doublewell_example
from vectorfield.topology.planar_cot import parse_planar_word
from vectorfield.topology.planar_cuts import equivalent_cuts
from vectorfield.topology.planar_transition import transitions, transitions_at_all_cuts


class PlanarCutTests(unittest.TestCase):
    def test_all_cuts_match_known_orbit_bands_in_both_orientations(self):
        for orientation in (1, -1):
            for example in (doublewell_example, mixed_disk_example):
                disk = DiskPCOT.from_ribbon(example(orientation=orientation).orbit)
                expected = {parse_planar_word(disk.decode_cut_word(i)) for i in range(len(disk.edges))}
                for original in expected:
                    with self.subTest(example=example.__name__, orientation=orientation):
                        cuts = equivalent_cuts(original)
                        self.assertEqual(cuts[0], original)
                        self.assertEqual(set(cuts), expected)
                        self.assertEqual(len(cuts), len(expected))

    def test_beta_transposition_exposes_nested_c_and_preserves_linear_order(self):
        source = parse_planar_word("b_empty(beta+{c+·c+(b++,c-(beta-{}))·c+(b+-)},sigma-)")
        # Select the middle c+; the old cycle remainder starts at b+-.
        by_middle = parse_planar_word("b_empty(b++,beta-{c-(sigma-,c+(b+-)·c+)·c-(beta-{})})")
        by_nested = parse_planar_word("b_empty(beta+{c+(b++,c-(sigma-,c+(b+-)·c+))},beta-{})")
        wrong = parse_planar_word("b_empty(b++,beta-{c-(sigma-,c+·c+(b+-))·c-(beta-{})})")
        states = set(equivalent_cuts(source))
        self.assertIn(by_middle, states)
        self.assertIn(by_nested, states)
        self.assertNotIn(wrong, states)
        self.assertEqual(set(equivalent_cuts(by_nested)), states)

    def test_indexed_two_boundary_rule_from_a_cut_between_the_boundaries(self):
        # Fig. 46 at n=2. Odd numbered sectors carry sigma+ and b++, even
        # sectors carry b-- and beta-{}. At this cut, both beta cycles are
        # explicit and each of the four B subtrees can be followed separately.
        before = parse_planar_word(
            "b_empty(beta+{c+(sigma+,c-)·c+(b++)},"
            "beta-{c-(b--,c+(beta+{}))·c-(beta-{},c+(b++))})"
        )
        after = parse_planar_word(
            "b_empty(beta+{c+(beta+{})·c+(b++)·c+(b++)·c+},"
            "beta-{c-(b--)·c-·c-(beta-{})})"
        )
        # Move to sector 0 before applying the local rule, then return to
        # the separating annulus. The two labelled walls have exchanged roles.
        sector_zero = parse_planar_word(
            "b_empty(beta+{c+(beta+{})·c+(beta+{c+(sigma+,c-)·c+(b++)},c-(beta-{},c+(b++)))},b--)"
        )
        self.assertIn(sector_zero, equivalent_cuts(before))
        reached = {cut for t in transitions(sector_zero, "H16") if t.n == 2
                   for cut in equivalent_cuts(t.word)}
        self.assertIn(after, reached)

    def test_only_the_two_sided_cut_has_these_moves(self):
        self.assertEqual(equivalent_cuts(parse_planar_word("b_empty(sigma+,beta-{})")),
                         (parse_planar_word("b_empty(sigma+,beta-{})"),))
        for term in ("a_empty()", "b_empty+(sigma+)", "beta_empty-(sigma+,[])"):
            with self.assertRaises(ValueError):
                equivalent_cuts(parse_planar_word(term))

    def test_transition_crossing_the_initial_cut_has_one_output_class(self):
        between = parse_planar_word("b_empty(b+-,b-+)")
        self.assertEqual(transitions(between, "H02"), ())
        expected = parse_planar_word("b_empty(b++,b--)")
        for cut in equivalent_cuts(between):
            results = transitions_at_all_cuts(cut, "H02")
            self.assertEqual([step.word for step in results], [expected])
