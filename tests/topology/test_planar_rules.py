"""Concrete stable words on the two sides of the guide's fixed transitions."""

import unittest

from vectorfield.topology.planar_cot import PlanarNode, parse_planar_word
from vectorfield.topology.planar_rules import fixed_rules
from vectorfield.topology.planar_transition import transitions

# Abbreviations follow Fig. 10. Opposite signs below also exercise clockwise
# and counterclockwise C lists. Different leaves (sigma and beta) distinguish
# the incident regions where an interchange is the point of the rule.
BOUNDED = {
    "H01": ("b++{sigma+,b++{beta+{},beta+{}}}", "b++{b++{sigma+,beta+{}},beta+{}}"),
    "H02": ("b++{sigma+,b+-}", "b+-(b++,sigma-)"),
    "H03": ("b+-(b+-(sigma+,sigma-),beta-{})", "b+-(b+-(sigma+,beta-{}),sigma-)"),
    "H04": ("b+-(b+-,beta-{})", "b+-(sigma+,b--{sigma-,beta-{}})"),
    "H05": ("b+-(sigma+,b-+)", "b+-(b++,sigma-)"),
    "H06": ("b+-(b++,sigma-)", "b+-(b++,sigma-)"),
    "H07": ("b++{beta+{c+},sigma+}", "beta+{c+(b++)}"),
    "H08": ("b+-(beta+{c+},sigma-)", "beta+{c+(b+-)}"),
    "H09": ("b+-(sigma+,beta-{c-})", "b+-(beta+{c+},sigma-)"),
    "H10": ("beta+{c+(beta+{c+},c-)}", "beta+{c+(beta+{c+(sigma+,c-)})}"),
    "H11": ("beta+{c+(b+-,c-)}", "beta+{c+(sigma+,c-(b--))}"),
    "H12": ("beta+{c+(b++,c-)}", "beta+{c+(sigma+,c-(b-+))}"),
    "H13": ("beta+{c+(sigma+,c-(beta-{c-}))}", "beta+{c+(beta+{c+},c-)}"),
    "H14": ("b+-(beta+{c+·c+},sigma-)", "beta+{c+(b++,c-)}"),
    "H15": ("beta+{c+(b++,c-·c-)}", "beta+{c+(sigma+,c-(b--,c+))}"),
    "P01": ("beta+{c+}", "b++{beta+{},sigma+}"),
    "P02": ("beta+{c+(sigma+,c-)}", "b+-(sigma+,beta-{c-})"),
    "P03": ("beta+{c+(sigma+,c-)}", "beta+{c+(b+-)}"),
    "P04": ("beta+{c+(b++)}", "beta+{c+·c+}"),
    "P05": ("beta+{c+(sigma+,c-(beta-{})·c-)}",
            "b+-(beta+{c+(sigma+,c-(beta-{}))},sigma-)"),
    "P06": ("beta+{c+(sigma+,c-(beta-{})·c-)}",
            "b+-(beta+{c+(sigma+,c-)},beta-{})"),
    "P07": ("beta+{c+(sigma+,c-(sigma-,c+(beta+{})·c+))}",
            "beta+{c+(b++,c-(sigma-,c+(beta+{})))}"),
    "P08": ("beta+{c+(sigma+,c-(sigma-,c+(beta+{})·c+))}",
            "beta+{c+(b++{sigma+,beta+{}},c-(sigma-,c+))}"),
}

EXTERIOR = {
    "H18": ("a+·a+(beta+{})", "a+(beta+{})·a+"),
    "H19": ("a+·a-", "a-·a+"),
    "H20": ("a-·a+", "a-·a+"),
    "H21": ("a+·a+", "a+(b++)"),
    "H22": ("a-·a+", "a+(b+-)"),
    "H23": ("a-·a2(c+)", "a2(c-)·a+"),
    "H24": ("a2(c+)·a2(c-)", "a2(c-)·a2(c+)"),
    "H25": ("a+·a2(c-)", "a2(c-)·a+"),
    "H26": ("a+·a2(c-)", "a2(c-)·a+"),
    "H27": ("a-·a2", "a-(beta-{c-})"),
    "H28": ("a2(c-)·a-", "a2(c-(b--))"),
    "H29": ("a-·a2(c+)", "a2(c+(b+-))"),
    "H30": ("a2(c+)·a2(c+)", "a2(c+(beta+{c+·c+}))"),
    "H31": ("a2(c-·c-)·a+", "a2(c-(b--,c+))"),
    "P09": ("a2(c-)", "a-(beta-{c-})"),
    "P10": ("a2(c+·c+(b++))", "a+·a2(c+(b++))"),
    "P11": ("a2(c+(b++)·c+)", "a2(c+(b++))·a+"),
    "P12": ("a2(c+(b++)·c+)", "a2(c+)·a+(b++)"),
    "P13": ("a2(c+(sigma+,c-(beta-{})·c-))", "a-·a2(c+(sigma+,c-(beta-{})))"),
    "P14": ("a2(c+(sigma+,c-(beta-{})·c-))", "a-(beta-{})·a2(c+(sigma+,c-))"),
}


class FixedPlanarRuleTests(unittest.TestCase):
    def assert_transition(self, family, left_text, right_text):
        left = parse_planar_word(left_text)
        right = parse_planar_word(right_text)
        self.assertIn(right, [t.word for t in transitions(left, family)])
        self.assertIn(left, [t.word for t in transitions(right, family, reverse=True)])

    def test_substitution_and_inverse_in_every_fixed_family(self):
        self.assertEqual(set(BOUNDED) | set(EXTERIOR), {row[0] for row in fixed_rules()})
        for family, (left, right) in BOUNDED.items():
            for sign in "+-":
                with self.subTest(family=family, sign=sign):
                    source, target = f"b_empty+({left})", f"b_empty+({right})"
                    if sign == "-":
                        flip = str.maketrans("+-", "-+")
                        source, target = source.translate(flip), target.translate(flip)
                    self.assert_transition(family, source, target)
        for family, words in EXTERIOR.items():
            with self.subTest(family=family):
                self.assert_transition(family, *words)

    def test_both_resolutions_in_figure_45_transport_all_four_arcs(self):
        # S2 and S5 have different lengths. Distinct B subtrees identify
        # which negative arcs in the output came from S4 and S6.
        left = "a-·a2([c+(sigma+,c-(b--))·c+(b++)],[c-(beta-{})])"
        upper = "a2([],[c-(b--)·c-(sigma-,c+(b++))·c-(beta-{})])·a+"
        lower = "a2([c+(b++)],[c-(beta-{})·c-·c-(b--)])·a+"
        self.assert_transition("H23", left, upper)
        self.assert_transition("H23", left, lower)

    def test_p04_splits_a_linear_port_at_each_real_cut(self):
        source = parse_planar_word("a2(c+(b++{sigma+,beta+{}},c-·c-(beta-{})))")
        outputs = {t.word for t in transitions(source, "P04")}
        self.assertEqual(len(outputs), 6)  # three cut positions and two lobe assignments
        self.assertIn(parse_planar_word("a2(c+(sigma+,c-)·c+(beta+{},c-(beta-{})))"), outputs)
        self.assertNotIn(parse_planar_word("a2(c+(sigma+,c-(beta-{}))·c+(beta+{},c-))"), outputs)

    def test_a_saddles_must_be_adjacent_and_correctly_oriented(self):
        for term in ("a-·a2·a+", "a+·a-"):
            with self.subTest(term=term):
                self.assertEqual(transitions(parse_planar_word(term), "H22"), ())

    def test_figure_two_three_center_graph(self):
        # Generate all stable disk words with no holes and up to three centers.
        def trees(sign, centers):
            if centers == 1:
                return {PlanarNode("sigma" + sign)}
            result = set()
            other = "-" if sign == "+" else "+"
            for size in range(1, centers):
                remaining = centers - size
                for first in trees(sign, size):
                    for second in trees(sign, remaining):
                        result.add(PlanarNode("b" + sign + sign, ((first, second),)))
                    for second in trees(other, remaining):
                        result.add(PlanarNode("b" + sign + other, ((first,), (second,))))
            return result

        # The first three black states have 1 or 2 centers. The last six
        # have 3. Expand every suppressed argument before comparing edges.
        labels = ("sigma+", "b++", "b+-", "b++{b++,sigma+}", "b++{b+-,sigma+}",
                  "b+-(b++,sigma-)", "b+-(b+-,sigma-)", "b+-(sigma+,b-+)",
                  "b+-(sigma+,b--)")
        words = [parse_planar_word(f"b_empty+({label})") for label in labels]
        self.assertEqual(set(words), {PlanarNode("b_empty+", ((tree,),))
                                      for n in (1, 2, 3) for tree in trees("+", n)})
        # Red edges are undirected; repeated stable words give actual loops.
        # For H06 we use the formula on p. 8, confirmed by author Fig. 37.
        edges = {(3, "H01", 3), (4, "H02", 5), (6, "H03", 6),
                 (6, "H04", 8), (5, "H05", 7), (5, "H06", 5)}
        indices = {word: i for i, word in enumerate(words)}
        for i, word in enumerate(words):
            actual = set()
            for reverse in (False, True):
                for event in transitions(word, reverse=reverse):
                    j = indices[event.word]
                    actual.add((min(i, j), event.family, max(i, j)))
            self.assertEqual(actual, {edge for edge in edges if i in (edge[0], edge[2])}, labels[i])


if __name__ == "__main__":
    unittest.main()
