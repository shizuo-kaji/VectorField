import unittest

from vectorfield.topology.metrics import bottleneck_distance, scalar_distance_mod_constant


class MetricTests(unittest.TestCase):
    def test_gauge_optimum(self):
        result = scalar_distance_mod_constant((0, 7, 2), (3, 4, 5))
        self.assertEqual(result.value, 3)
        self.assertEqual(result.shift, 0)
        translated = scalar_distance_mod_constant((10, 17, 12), (3, 4, 5))
        self.assertEqual(translated.value, result.value)
        self.assertEqual(translated.shift, 10)

    def test_diagonal_matching_and_multiplicities(self):
        self.assertEqual(bottleneck_distance([], []), 0)
        self.assertEqual(bottleneck_distance([(0, 4)], []), 2)
        self.assertEqual(bottleneck_distance([(0, 4)], [(1, 5)]), 1)
        self.assertEqual(bottleneck_distance([(0, 2), (0, 2)], [(0, 2)]), 1)
        self.assertEqual(bottleneck_distance([(0, 1)], [(100, 101)]), 0.5)
        self.assertEqual(bottleneck_distance([(3, 3)], []), 0)

    def test_bottleneck_three_examples_triangle(self):
        diagrams = [[], [(0, 3)], [(0, 4), (1, 2)], [(2, 5)], [(0, 3), (0, 3)]]
        for a in diagrams:
            for b in diagrams:
                self.assertEqual(bottleneck_distance(a, b), bottleneck_distance(b, a))
                for c in diagrams:
                    self.assertLessEqual(bottleneck_distance(a, c),
                                         bottleneck_distance(a, b)+bottleneck_distance(b, c))

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            scalar_distance_mod_constant([], [])
        with self.assertRaises(ValueError):
            scalar_distance_mod_constant((0,), (float("inf"),))
        with self.assertRaises(ValueError):
            bottleneck_distance([(2, 1)], [])
        with self.assertRaises(ValueError):
            bottleneck_distance([(0, float("inf"))], [])

    def test_shift_alignment_before_diagram_comparison(self):
        from vectorfield.topology.persistence import lower_star_h0
        h, g = (0, 3, 1), (100, 103, 101)
        edges = ((0, 1), (1, 2))
        distance = scalar_distance_mod_constant(h, g)
        self.assertEqual(distance.value, 0)
        a, b = (lower_star_h0(v, edges) for v in (h, g))
        da = [(p.birth, p.death) for p in a.finite_pairs]
        db = [(p.birth+distance.shift, p.death+distance.shift) for p in b.finite_pairs]
        self.assertEqual(bottleneck_distance(da, db), 0)
