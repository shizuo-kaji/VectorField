import math
import unittest
from fractions import Fraction
from itertools import permutations

from vectorfield.topology.orbit_tree import OrbitTree
from vectorfield.topology.tree_view_features import (
    cophenetic_matrix,
    leaf_order,
    persistence_image,
)


def balanced():
    # Merge (birth 0, birth 3) at 4; merge (birth 1, birth 2) at 5.
    return OrbitTree(tuple(range(8)),
                     ((0, 4), (3, 4), (1, 5), (2, 5),
                      (4, 6), (5, 6), (6, 7)), 7)


class TreeMatrixTests(unittest.TestCase):
    def test_four_leaf_exact_matrix(self):
        order, matrix = cophenetic_matrix(balanced())
        self.assertEqual(order, (0, 3, 1, 2))
        self.assertEqual(matrix, ((0, 4, 6, 6), (4, 3, 6, 6),
                                  (6, 6, 1, 5), (6, 6, 5, 2)))
        self.assertTrue(all(type(value) is Fraction for row in matrix for value in row))

    def test_relabeling_preserves_matrix_and_transports_order(self):
        tree = balanced()
        order, matrix = cophenetic_matrix(tree)
        # Permute leaf labels exhaustively, and include arbitrary global maps.
        maps = [tuple(p) + (4, 5, 6, 7) for p in permutations(range(4))]
        maps += [(7, 6, 5, 4, 3, 2, 1, 0), (4, 0, 7, 2, 1, 6, 3, 5)]
        for mapping in maps:
            new_order, new_matrix = cophenetic_matrix(tree.relabel(mapping))
            self.assertEqual(new_order, tuple(mapping[v] for v in order))
            self.assertEqual(new_matrix, matrix)

    def test_regular_vertices_do_not_change_matrix(self):
        tree = OrbitTree((0, 1, 2, 3, Fraction(1, 2)),
                         ((0, 4), (4, 2), (1, 2), (2, 3)), 3)
        self.assertEqual(cophenetic_matrix(tree), ((0, 1), ((0, 2), (2, 1))))

    def test_single_leaf_and_multifurcation(self):
        single = OrbitTree((Fraction(1, 3), 2), ((0, 1),), 1)
        self.assertEqual(cophenetic_matrix(single), ((0,), ((Fraction(1, 3),),)))
        star = OrbitTree((0, 1, 2, 3, 4), ((0, 3), (1, 3), (2, 3), (3, 4)), 4)
        self.assertEqual(cophenetic_matrix(star)[1], ((0, 3, 3), (3, 1, 3), (3, 3, 2)))

    def test_tied_births_are_rejected(self):
        tree = OrbitTree((0, 0, 1, 2), ((0, 2), (1, 2), (2, 3)), 3)
        for function in (leaf_order, cophenetic_matrix):
            with self.assertRaisesRegex(ValueError, "distinct"):
                function(tree)


class PersistenceImageTests(unittest.TestCase):
    def test_mass_matches_gaussian_rectangle_integral(self):
        birth, death, sigma, weight_scale = .3, 1.0, .2, 2
        bounds = (-.2, 1.1, -.1, 1.4)
        grid = persistence_image([(birth, death)], bounds=bounds,
                                 resolution=17, sigma=sigma, weight_scale=weight_scale)
        def probability(low, high, center):
            return (math.erf((high-center)/(math.sqrt(2)*sigma))
                    - math.erf((low-center)/(math.sqrt(2)*sigma))) / 2
        expected = ((death-birth)/weight_scale
                    * probability(bounds[0], bounds[1], birth)
                    * probability(bounds[2], bounds[3], death-birth))
        self.assertAlmostEqual(sum(map(sum, grid)), expected, places=14)
        self.assertEqual((len(grid), len(grid[0])), (17, 17))
        self.assertTrue(all(value >= 0 for row in grid for value in row))

    def test_orientation_and_weight_saturation(self):
        grid = persistence_image([(Fraction(1, 4), 1)], bounds=(0, 1, 0, 1),
                                 resolution=4, sigma=.01, weight_scale=.1)
        # Birth=.25 is at a column boundary; lifetime=.75 at a row boundary.
        self.assertAlmostEqual(grid[2][0], .25)
        self.assertAlmostEqual(grid[3][1], .25)
        self.assertAlmostEqual(sum(map(sum, grid)), 1)
        self.assertEqual(grid[0], [0] * 4)

    def test_empty_zero_lifetime_and_additivity(self):
        kwargs = {"bounds": (0, 3, 0, 3), "resolution": 5}
        self.assertEqual(persistence_image([], **kwargs), [[0] * 5 for _ in range(5)])
        self.assertEqual(persistence_image([(1, 1)], **kwargs), [[0] * 5 for _ in range(5)])
        a = persistence_image([(0, 1)], **kwargs)
        b = persistence_image([(1, 3)], **kwargs)
        total = persistence_image([(0, 1), (1, 3)], **kwargs)
        self.assertEqual(total, [[x+y for x, y in zip(ar, br)] for ar, br in zip(a, b)])

    def test_bad_parameters_and_nonfinite_pairs(self):
        base = {"bounds": (0, 1, 0, 1)}
        bad_kwargs = (
            {"resolution": 0}, {"resolution": True}, {"resolution": 1.5},
            {"sigma": 0}, {"sigma": -1}, {"sigma": float("nan")},
            {"weight_scale": 0}, {"weight_scale": float("inf")},
            {"bounds": (1, 0, 0, 1)}, {"bounds": (0, 1, 0)},
            {"bounds": (0, 1, 0, float("inf"))}, {"bounds": (False, 1, 0, 1)},
        )
        for changes in bad_kwargs:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                persistence_image([], **(base | changes))
        for pair in ((1, 0), (0, float("inf")), (float("nan"), 1),
                     (True, 1), (0,), (0, 1, 2), ("0", 1), (0, 10**1000)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                persistence_image([pair], **base)


if __name__ == "__main__":
    unittest.main()
