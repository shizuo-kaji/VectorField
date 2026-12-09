"""Independent leaf-tuple oracle for multi-component fork margins."""

import unittest
from fractions import Fraction
from itertools import combinations

import numpy as np

from vectorfield.topology.features.fork import fork_coordinates, fork_landscape
from vectorfield.topology.features.records import (
    profile_records,
    records_from_tree,
    same_pd_diagnostic,
)


def brute(record, grid, orders):
    levels = tuple(combinations(grid, 3))
    result = np.zeros((len(orders), len(levels)))
    leaves = set(range(len(record.parents))) - set(record.parents)
    lineage = {}
    for leaf in leaves:
        path, v = set(), leaf
        while v != -1:
            path.add(v)
            v = record.parents[v]
        lineage[leaf] = path

    def lca_height(group):
        common = set.intersection(*(lineage[v] for v in group))
        return min(record.heights[v] for v in common)

    for row, k in enumerate(orders):
        for group in combinations(sorted(leaves), k):
            latest_birth = max(record.heights[v] for v in group)
            first_shared = min((lca_height(pair) for pair in combinations(group, 2)), default=np.inf)
            final_shared = lca_height(group)
            for col, (b, s, t) in enumerate(levels):
                result[row, col] = max(
                    result[row, col], min(b - latest_birth, first_shared - s, t - final_shared)
                )
    return result


class ForkLandscapeTests(unittest.TestCase):
    def test_same_pd_separation_without_changing_the_two_leaf_margin(self):
        a, b = same_pd_diagnostic()
        self.assertEqual(a.pairs, b.pairs)
        np.testing.assert_array_equal(fork_landscape(a, (3.25, 3.5, 5.5))[:, 0], [0.5, 0.25, 0])
        np.testing.assert_array_equal(fork_landscape(b, (3.25, 3.5, 5.5))[:, 0], [0.5, 0, 0])

    def test_random_tied_paths_against_independent_leaf_tuple_oracle(self):
        rng = np.random.default_rng(20261204)
        levels = [-3, -0.5, 0.25, 2, 2.125, 5, 8]
        orders = (4, 5, 2, 3, 2, 6)
        for _ in range(50):
            path = rng.integers(-4, 5, size=14)
            rec = profile_records(path)
            np.testing.assert_allclose(
                fork_landscape(rec, levels, orders), brute(rec, levels, orders), rtol=0, atol=1e-14
            )
            mirrored = profile_records(path[::-1])
            np.testing.assert_array_equal(
                fork_landscape(mirrored, levels, orders), fork_landscape(rec, levels, orders)
            )

    def test_multifurcation_unary_subdivision_and_arbitrary_node_ids(self):
        multi = profile_records([0, 5, 0, 5, 2, 5, 1])
        self.assertEqual(multi.n_multifurcations, 1)
        # V0 is the root; V4 at H=3 subdivides one arm.
        sub = records_from_tree((5, 0, 2, 1, 3, 0), ((1, 4, 3, 5), (), (), (), (2,), ()), 0, 0, 12)
        for levels in ((3, 4, 6), (0.5, 1, 2, 4.5, 5, 7), (-2, 8, 9, 10)):
            orders = (2, 3, 4, 5)
            expected = brute(multi, levels, orders)
            np.testing.assert_array_equal(fork_landscape(sub, levels, orders), expected)
            np.testing.assert_array_equal(fork_landscape(multi, levels, orders), expected)

    def test_value_perturbations_even_when_old_saddle_order_changes(self):
        rng = np.random.default_rng(15)
        levels = np.linspace(-2, 3, 10)
        for _ in range(35):
            before = rng.integers(-2, 4, size=25).astype(float)
            after = before + rng.uniform(-0.2, 0.2, size=before.size)
            red = fork_landscape(profile_records(before), levels)
            blue = fork_landscape(profile_records(after), levels)
            self.assertLessEqual(np.abs(red - blue).max(), np.max(np.abs(after - before)) + 1e-14)

    def test_exact_large_offsets_and_finite_grid_arithmetic(self):
        origin = 10**100
        unit = Fraction(1, 2**90)
        heights = tuple(origin + unit * i for i in (0, 6, 1, 5, 2, 4, 3))
        grid = tuple(origin + unit * x for x in (Fraction(13, 4), Fraction(7, 2), Fraction(11, 2)))
        feature = fork_landscape(profile_records(heights), grid, orders=(3,))
        self.assertEqual(float(unit / 4), feature.item())

    def test_arbitrary_banks_keep_grid_order_subset_and_repetitions(self):
        rec = same_pd_diagnostic()[0]
        levels = [-1, 1, 2, 3.25, 3.5, 5.5, 8]
        bank = list(combinations(levels, 3))
        grid = fork_landscape(rec, levels, (2, 3, 4))
        np.testing.assert_array_equal(fork_coordinates(rec, bank), grid)
        indices = [24, 0, 15, 24, 2]
        selected = (bank[i] for i in indices)
        np.testing.assert_array_equal(fork_coordinates(rec, selected), grid[:, indices])
        self.assertEqual(fork_coordinates(rec, [], (3,)).shape, (1, 0))
        for bad in ([(1, 2)], [(1, 3, 2)], [(1, 1, 3)], [(1, np.nan, 5)], [1, 2, 3], [(True, 3, 5)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fork_coordinates(rec, bad)

    def test_order_two_is_determined_by_finite_persistence_pairs(self):
        rng = np.random.default_rng(3)
        for _ in range(30):
            rec = profile_records(rng.integers(-3, 6, size=25))
            bank = np.sort(rng.uniform(-4, 7, size=(35, 3)), axis=1)
            obtained = fork_coordinates(rec, bank, orders=(2,))[0]
            expected = [
                max([0] + [min(b - u, d - s, t - d) for u, d in rec.pairs]) for b, s, t in bank
            ]
            np.testing.assert_allclose(obtained, expected, rtol=0, atol=1e-14)

    def test_selective_narrow_witness_and_mixed_exact_inputs(self):
        # The shared endpoint is exactly representable in binary64; adding
        # these margins to it in binary64 before subtracting loses every gap.
        base, unit = 2**70, Fraction(1, 2**100)
        rec = profile_records([float(base), base + 4 * unit, base + unit])
        bank = [
            (base + 2 * unit, base + 3 * unit, base + 5 * unit),
            (base + 2 * unit, base + 4 * unit, base + 5 * unit),
        ]
        self.assertEqual(fork_coordinates(rec, bank, orders=(2,)).tolist(), [[float(unit), 0.0]])

    def test_constant_path_grid_order_and_impossible_orders(self):
        rec = profile_records([2, 2, 2, 2])
        self.assertEqual(fork_landscape(rec, (0, 1)).shape, (3, 0))
        self.assertEqual(fork_landscape(rec, (1, 2, 3, 4), ()).shape, (0, 4))
        np.testing.assert_array_equal(
            fork_landscape(rec, (1, 2, 4, 5), (2, 3, 10**8)),
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        )
        for grid in ((1, 1, 2), (1, 3, 2), (0, 1, np.nan), (0, 1, np.inf)):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                fork_landscape(rec, grid)
        for k in (0, 1, 0.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                fork_landscape(rec, (0, 1, 2), (k,))


if __name__ == "__main__":
    unittest.main()
