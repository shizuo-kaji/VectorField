"""Check the finite implication search against independent Cartesian enumeration."""

import unittest
from itertools import product
from random import Random

from vectorfield.topology._disk_constraints import solve_implications


def satisfies(witness, rules):
    return all(witness[x] != a or witness[y] == b for x, a, y, b in rules)


class DiskConstraintTests(unittest.TestCase):
    def test_empty_singleton_and_self_implications(self):
        self.assertEqual(solve_implications([], set()), ())
        self.assertIsNone(solve_implications([1, 0], set()))
        self.assertEqual(solve_implications([5], {(0, 0, 0, 2), (0, 2, 0, 2)}), (2,))
        self.assertIsNone(solve_implications([4], {(0, 2, 0, 0)}))
        self.assertEqual(solve_implications([5, 1], {(0, 0, 1, 7), (1, 1, 0, 9)}), (2, 0))

    def test_conflicting_conclusions_and_rollback(self):
        rules = {(0, 0, 1, 0), (0, 0, 1, 1), (0, 1, 1, 0), (0, 1, 1, 1), (0, 2, 1, 1)}
        domains = [7, 3]
        self.assertEqual(solve_implications(domains, rules), (2, 1))
        self.assertEqual(domains, [7, 3])
        # Equalities with alternating binary values along a cycle of odd length.
        odd = {(i, a, (i + 1) % 3, 1 - a) for i in range(3) for a in (0, 1)}
        self.assertIsNone(solve_implications([3] * 3, odd))

    def test_search_and_propagation_beyond_python_call_depth(self):
        n = 1200
        # Every free binary choice mentions the final singleton.
        domains = [3] * n + [1]
        always_true = {(i, 0, n, 0) for i in range(n)}
        witness = solve_implications(domains, always_true)
        self.assertEqual(len(witness), n + 1)
        self.assertTrue(satisfies(witness, always_true))
        # An impossible conclusion removes one value backwards along the chain.
        chain = {(i, 0, i + 1, 0) for i in range(n)}
        self.assertEqual(solve_implications([3] * n + [2], chain), (1,) * (n + 1))

    def test_random_small_instances_agree_with_enumeration(self):
        random = Random(10781)
        for _ in range(600):
            n = random.randrange(1, 5)
            domains = [random.randrange(1, 16) for _ in range(n)]
            rules = {(random.randrange(n), random.randrange(5),
                      random.randrange(n), random.randrange(5)) for _ in range(random.randrange(25))}
            values = [[a for a in range(4) if mask & (1 << a)] for mask in domains]
            exists = any(satisfies(w, rules) for w in product(*values))
            got = solve_implications(domains, rules)
            with self.subTest(domains=domains, rules=rules):
                self.assertEqual(got is not None, exists)
                if got is not None:
                    self.assertEqual(len(got), n)
                    self.assertTrue(all(a in allowed for a, allowed in zip(got, values)))
                    self.assertTrue(satisfies(got, rules))
