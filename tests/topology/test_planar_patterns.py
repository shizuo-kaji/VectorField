"""Every labelled box in a transition retains its sort and multiplicity."""

import unittest
from collections import Counter

from vectorfield.topology.planar_cot import slot_types
from vectorfield.topology.planar_transition import _Call, _ports, _rules, _Var


def pattern_type(pattern):
    if isinstance(pattern, tuple):
        return pattern_type(pattern[0]) + "*"
    name = pattern.symbol
    if name.startswith("a"):
        return "A"
    if name.startswith("c"):
        return "C" + name[-1]
    return "B" + next(ch for ch in name if ch in "+-")


class TypedPatternTests(unittest.TestCase):
    def bindings(self, expr, expected):
        if isinstance(expr, _Var):
            self.assertEqual(expr.sequence, expected.endswith("*"))
            return Counter([(expr.name, expected)])
        if isinstance(expr, tuple):
            self.assertTrue(expected.endswith("*"))
            result = Counter()
            for item in expr:
                kind = expected if isinstance(item, _Var) and item.sequence else expected[:-1]
                result.update(self.bindings(item, kind))
            return result
        self.assertIsInstance(expr, _Call)
        self.assertEqual(pattern_type(expr), expected)
        result = Counter()
        for (kind, order), (_, arg) in zip(slot_types(expr.symbol), _ports(expr)):
            if order == "pair":
                self.assertEqual(len(arg), 2)
            result.update(self.bindings(arg, kind if order == "one" else kind + "*"))
        return result

    def test_signed_and_indexed_rules_preserve_each_typed_attachment(self):
        for n in (None, 1, 2, 7):
            for rule in _rules(n):
                with self.subTest(family=rule.family, n=n, source=rule.source):
                    kind = pattern_type(rule.source)
                    lhs = self.bindings(rule.source, kind)
                    rhs = self.bindings(rule.target, kind)
                    self.assertTrue(lhs)
                    self.assertEqual(set(lhs.values()), {1})
                    self.assertEqual(lhs, rhs)
