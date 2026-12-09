import re
import unittest
from collections import Counter

from vectorfield.topology.planar_cot import parse_planar_word
from vectorfield.topology.planar_repeated_rules import repeated_rules
from vectorfield.topology.planar_transition import transitions


class IndexedPlanarRuleTests(unittest.TestCase):
    def test_every_attachment_is_used_once_on_each_side(self):
        for n in (1, 2, 5, 12):
            rows = list(repeated_rules(n))
            self.assertEqual(Counter(r[0] for r in rows), {"H16": 2, "H17": 2, "H32": 2, "H33": 1})
            for family, left, right in rows:
                with self.subTest(n=n, family=family):
                    variables = r"\*?[A-Z][0-9]*"
                    lb, rb = Counter(re.findall(variables, left)), Counter(re.findall(variables, right))
                    self.assertEqual(lb, rb)
                    self.assertEqual(set(lb.values()), {1})
                    self.assertGreaterEqual(min(len(re.findall(r"c[+-]\(", s))
                                                for s in (left, right)), 2 * n - 1)
        for n in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                tuple(repeated_rules(n))

    def test_n_one_reduces_to_independently_drawn_fixed_rules(self):
        examples = [
            ("H16", "H10", False, "b_empty+(beta+{c+(beta+{c+},c-)})"),
            ("H17", "H13", False, "b_empty+(beta+{c+(sigma+,c-(beta-{c-}))})"),
            ("H32", "H30", True, "a2(c+(beta+{c+·c+}))"),
            ("H32", "H30", True, "a2(c-(beta-{c-(b--)·c-}))"),
        ]
        for family, fixed, reverse, source in examples:
            with self.subTest(family=family, source=source):
                word = parse_planar_word(source)
                states = {t.word for t in transitions(word, family) if t.n == 1}
                self.assertTrue(states)
                self.assertEqual(states, {t.word for t in transitions(word, fixed, reverse=reverse)})

    def test_both_resolutions_at_n_two(self):
        # Nonempty side lists in H16 distinguish a list that moves inside c
        # from one which becomes exposed. The outermost sign stays fixed.
        bounded = [
            ("H16",
             "b_empty+(beta+{c+(beta+{})·c+(beta+{c+(sigma+,c-)·c+(b++)},c-(beta-{},c+(b++)))})",
             "b_empty+(beta+{c+(beta+{c+(beta+{})·c+(b++)·c+(b++)·c+},c-·c-(beta-{}))})"),
            ("H17",
             "b_empty+(beta+{c+(b++,c-(beta-{c-(b--)·c-(beta-{})},c+(beta+{})))})",
             "b_empty+(beta+{c+(beta+{c+(b++)·c+(beta+{})},c-(beta-{})·c-(b--))})"),
        ]
        rows = list(bounded)
        swap = str.maketrans("+-", "-+")
        rows.extend((family, left.translate(swap), right.translate(swap)) for family, left, right in bounded)
        rows.extend([
            ("H32", "a2(c-(beta-{c-(beta-{})·c-(b--)},c+(beta+{})))",
             "a2(c-(b--)·c-(beta-{}))·a2(c+(beta+{}))"),
            ("H32", "a2(c+(beta+{c+(b++)·c+(beta+{})},c-(beta-{})))",
             "a2(c-(beta-{}))·a2(c+(beta+{})·c+(b++))"),
            ("H33", "a2(c-(b--)·c-(beta-{}))·a2(c+(beta+{})·c+(b++))",
             "a2(c-(beta-{})·c-(b--))·a2(c+(b++)·c+(beta+{}))"),
        ])
        for family, source, target in rows:
            with self.subTest(family=family, source=source):
                left, right = parse_planar_word(source), parse_planar_word(target)
                self.assertIn(right, {t.word for t in transitions(left, family) if t.n == 2})
                self.assertIn(left, {t.word for t in transitions(right, family, reverse=True) if t.n == 2})

    def test_index_inferred_from_large_enough_local_match(self):
        negative = ["c-(b--)", "c-(beta-{})", "c-", "c-(b-+)"]
        positive = ["c+(b++)", "c+(beta+{})", "c+", "c+(b+-)"]
        def plane_word(minus, plus):
            return parse_planar_word(f"a2({'·'.join(minus)})·a2({'·'.join(plus)})")

        left = plane_word(negative, positive)
        right = plane_word(reversed(negative), reversed(positive))
        matches = transitions(left, "H33")
        self.assertIn(right, {t.word for t in matches if t.n == 4})
        self.assertFalse(any(t.n > 4 for t in matches))
