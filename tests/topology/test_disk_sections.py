"""Component queries of continuous known orbit bands and their inclusion maps."""

import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import combinations

from vectorfield.topology.band_connectivity import OpenInterval
from vectorfield.topology.disk_pcot import DiskPCOT
from vectorfield.topology.disk_sections import disk_section, inclusion_map


class ContinuousDiskSectionTests(unittest.TestCase):
    def test_open_band_interior_without_either_endpoint(self):
        tree = DiskPCOT((0, 1), ((0, 1),), boundary=1)
        step = Fraction(1, 10**80)
        for interval in (OpenInterval(step, 2 * step), OpenInterval(0, 1)):
            result = disk_section(tree, interval)
            self.assertEqual(result.interval, interval)
            self.assertEqual(result.components, ((0,),))
            self.assertIsNone(result.boundary_component)
            with self.assertRaises(FrozenInstanceError):
                result.components = ()
        for interval in (OpenInterval(-1, 0), OpenInterval(1, 1 + step)):
            result = disk_section(tree, interval)
            self.assertEqual(result.components, ())
            self.assertIsNone(result.boundary_component)

    def test_join_and_split_have_strict_saddle_endpoints(self):
        epsilon = Fraction(1, 10**60)
        saddle = 2 + epsilon
        merge = DiskPCOT((0, 0, saddle, 4), ((0, 2), (1, 2), (2, 3)), 3)
        split = DiskPCOT((4, 4, saddle, 0), ((2, 0), (2, 1), (3, 2)), 3)
        below = OpenInterval(saddle - epsilon, saddle)
        above = OpenInterval(saddle, saddle + epsilon)
        across = OpenInterval(below.lower, above.upper)
        for tree, two_side, one_side in ((merge, below, above), (split, above, below)):
            with self.subTest(tree=tree):
                self.assertEqual(disk_section(tree, two_side).components, ((0,), (1,)))
                self.assertEqual(disk_section(tree, one_side).components, ((2,),))
                self.assertEqual(disk_section(tree, across).components, ((0, 1, 2),))
                self.assertEqual(inclusion_map(tree, two_side, across), (0, 0))
                self.assertEqual(inclusion_map(tree, one_side, across), (0,))

    def test_identity_composition_and_transport_of_a_boundary_mark(self):
        tree = DiskPCOT((1, 0, 3, 5), ((0, 2), (1, 2), (2, 3)), boundary=1)
        empty, small, middle, large = (
            OpenInterval(-1, 0), OpenInterval(-1, 1), OpenInterval(-1, 2), OpenInterval(-1, 4)
        )
        self.assertEqual(disk_section(tree, small).components, ((1,),))
        self.assertEqual(disk_section(tree, middle).components, ((0,), (1,)))
        self.assertEqual([disk_section(tree, i).boundary_component for i in (small, middle, large)],
                         [0, 1, 0])
        self.assertEqual(inclusion_map(tree, empty, small), ())
        first = inclusion_map(tree, small, middle)
        second = inclusion_map(tree, middle, large)
        self.assertEqual(first, (1,))
        self.assertEqual(second, (0, 0))
        self.assertEqual(tuple(second[index] for index in first), inclusion_map(tree, small, large))
        self.assertEqual(inclusion_map(tree, middle, middle), (0, 1))
        self.assertIsNone(disk_section(tree, OpenInterval(0, 2)).boundary_component)

    def test_monotone_subdivision_gives_natural_component_bijections(self):
        tree = DiskPCOT((0, 0, 2, 4), ((0, 2), (1, 2), (2, 3)), 3)
        refined = DiskPCOT((0, 0, 2, 4, 1), ((0, 4), (1, 2), (2, 3), (4, 2)), 3)
        original_band = (0, 1, 2, 0)
        intervals = [OpenInterval(a, b) for a, b in combinations((-1, 0, 1, 2, 3, 4, 5), 2)]
        bijections = {}
        for interval in intervals:
            coarse = disk_section(tree, interval)
            fine = disk_section(refined, interval)
            image = tuple(coarse.components.index(tuple(sorted({original_band[e] for e in group})))
                          for group in fine.components)
            self.assertEqual(sorted(image), list(range(len(coarse.components))))
            coarse_mark = None if fine.boundary_component is None else image[fine.boundary_component]
            self.assertEqual(coarse_mark, coarse.boundary_component)
            bijections[interval] = image
        for small in intervals:
            for large in intervals:
                if small.is_subset_of(large):
                    coarse_map = inclusion_map(tree, small, large)
                    fine_map = inclusion_map(refined, small, large)
                    with self.subTest(small=small, large=large):
                        self.assertEqual(tuple(coarse_map[i] for i in bijections[small]),
                                         tuple(bijections[large][j] for j in fine_map))

    def test_inclusion_requires_nested_open_intervals(self):
        tree = DiskPCOT((0, 1), ((0, 1),), 1)
        with self.assertRaises(ValueError):
            inclusion_map(tree, OpenInterval(0, 2), OpenInterval(1, 3))
        with self.assertRaises(ValueError):
            inclusion_map(tree, OpenInterval(0, 2), OpenInterval(0, 1))
        with self.assertRaises(TypeError):
            disk_section(tree, (0, 2))
        with self.assertRaises(TypeError):
            inclusion_map(tree, OpenInterval(0, 2), (0, 3))


if __name__ == "__main__":
    unittest.main()
