"""The 2021 guide's signed ports, Figure 10 and order-sensitive substitutions."""

import json
import unittest

from vectorfield.topology.planar_cot import PlanarNode, figure10, parse_planar_word


class PlanarGrammarTests(unittest.TestCase):
    def check_round_trip(self, source):
        root = parse_planar_word(source)
        for short in (False, True):
            self.assertEqual(parse_planar_word(root.word(abbreviated=short)), root)
        self.assertEqual(PlanarNode.from_dict(json.loads(json.dumps(root.to_dict()))), root)
        return root

    def test_figure_10_matches_labeled_tree_in_figure(self):
        root = self.check_round_trip("a∅(a2(c−(b−−(σ−,σ−),c+(σ+)))·a+(σ+))")
        self.assertEqual(root, figure10())
        self.assertEqual(root.word(abbreviated=True), "a2(c-(b--,c+))·a+")
        boundary, upper = root.slots[0]
        self.assertEqual(upper.symbol, "a+")
        self.assertEqual(boundary.slots[0], ())
        loop, = boundary.slots[1]
        self.assertEqual(loop.symbol, "c-")
        self.assertEqual(tuple(slot[0].symbol for slot in loop.slots), ("b--", "c+"))

    def test_each_constructor_with_empty_and_populated_ports(self):
        for source in (
            "a_empty()", "a2", "a-(b-+(b--,sigma+))",
            "a2([c+·c+(b+-,[c-])],[c-])·a+(b++{sigma+,beta+{}})",
            "b_empty(sigma+,beta-{c-})",
            "b_empty+(beta+{c+})", "sigma∅+(sigma-)",
            "beta_empty+(b--,{c+·c+(beta+{})})",
            "beta_empty-(b++,{c-})",
        ):
            with self.subTest(source=source):
                self.check_round_trip(source)

    def test_signed_disk_root_aliases_and_existing_disk_cut_order(self):
        self.assertEqual(parse_planar_word("σ∅−(σ+)"), parse_planar_word("b_empty+(sigma+)"))
        self.assertEqual(parse_planar_word("σ∅+(σ−)"), parse_planar_word("b_empty-(sigma-)"))
        for sign, opposite in (("+", "-"), ("-", "+")):
            root = self.check_round_trip("b_empty" + sign)
            self.assertEqual(root, parse_planar_word("σ∅" + opposite))
            self.assertEqual(root.word(), f"b_empty{sign}(sigma{sign})")
            self.assertEqual(root.word(abbreviated=True), "b_empty" + sign)
            self.assertEqual(parse_planar_word(f"b_empty{sign}(β{sign})"),
                             parse_planar_word(f"b_empty{sign}(beta{sign}{{}})"))
        self.assertEqual(parse_planar_word("b_empty(b-+(sigma_-,sigma_+),beta_+{})"),
                         parse_planar_word("b∅(β+{},b−+)"))

    def test_figure_two_partial_omission_preserves_the_surviving_signed_branch(self):
        for short, full in (
            ("b++{b++}", "b++{b++,sigma+}"), ("b++{b+-}", "b++{sigma+,b+-}"),
            ("b+-(b++)", "b+-(b++,sigma-)"), ("b+-(b-+)", "b+-(sigma+,b-+)"),
            ("b+-(b+-)", "b+-(b+-,sigma-)"), ("b+-(b--)", "b+-(sigma+,b--)"),
            ("b--{b--}", "b--{sigma-,b--}"), ("b-+(b++)", "b-+(sigma-,b++)"),
        ):
            with self.subTest(short=short):
                frame = "b_empty" + short[1] + "({})"
                word = self.check_round_trip(frame.format(full))
                self.assertEqual(word, parse_planar_word(frame.format(short)))
                self.assertEqual(word.word(abbreviated=True), frame.format(short))

    def test_cyclic_rotation_is_the_only_equivalence_on_boundary_order(self):
        a, b, c = "c+", "c+(b++)", "c+(beta+{})"
        for frame in ("b_empty+(beta+{%s})", "beta_empty+(sigma-,{%s})"):
            with self.subTest(frame=frame):
                def ring(*children, frame=frame):
                    return self.check_round_trip(frame % "·".join(children))

                self.assertEqual(ring(a, b, c, b), ring(c, b, a, b))
                self.assertEqual(ring(a, b, c), ring(c, a, b))
                self.assertNotEqual(ring(a, b, c), ring(c, b, a))
                self.assertNotEqual(ring(a, a, b), ring(a, b))
        self.assertEqual(parse_planar_word("a+(b++{sigma+,beta+{}})"),
                         parse_planar_word("a+(b++{beta+{},sigma+})"))

    def test_linear_lists_keep_the_first_item_and_the_order(self):
        for left, right in (
            ("a+·a-", "a-·a+"),
            ("a2([c+·c+(b++)],[])", "a2([c+(b++)·c+],[])"),
            ("a2([],[c-·c-(b--)])", "a2([],[c-(b--)·c-])"),
            ("a2(c-(b--,c+·c+(b++)))", "a2(c-(b--,c+(b++)·c+))"),
        ):
            self.assertNotEqual(self.check_round_trip(left), self.check_round_trip(right))

    def test_invalid_ports_and_partial_words_are_rejected(self):
        for word in (
            "", "b_empty(sigma+,sigma+)", "sigma-", "c-", "b++", "a_empty(a+,sigma+)",
            "a_empty(beta-{})", "a+(b+-(sigma-,sigma+))", "a2([c-],[c+])",
            "b_empty+(sigma-)", "b_empty-(beta-{c+})", "a2(c-(sigma-,c-))",
            "a+(b++{})", "a+(b++{sigma+,sigma+,sigma+})",
            "a+(b++{sigma+,sigma-})", "a2(c-(sigma+))", "a2·", "a+ garbage",
            "beta_empty-(sigma-)", "a_empty(a+]", "a2{c+}", "c+()", "a+(a_empty())",
        ):
            with self.subTest(word=word), self.assertRaises(ValueError):
                parse_planar_word(word)
        with self.assertRaises(ValueError):
            PlanarNode("a+", ((PlanarNode("sigma-"),),))

    def test_incomplete_and_malformed_documents_are_rejected(self):
        for data in (
            {}, {"schema": "other", "root": {}},
            {"schema": "planar-cot-v1", "root": {"symbol": "sigma+", "slots": []}},
            {"schema": "planar-cot-v1", "root": {"symbol": "a2", "slots": [[], False]}},
            {"schema": "planar-cot-v1", "root": {"symbol": [], "slots": []}},
            {"schema": "planar-cot-v1", "root": {"symbol": "a_empty"}},
            {"schema": "planar-cot-v1", "root": {"symbol": "a_empty", "slots": [[0]]}},
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                PlanarNode.from_dict(data)
        with self.assertRaises(ValueError):
            PlanarNode("sigma+").to_dict()


if __name__ == "__main__":
    unittest.main()
