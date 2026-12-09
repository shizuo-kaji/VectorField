"""Small mathematical examples for the overview baseline."""

import unittest

from vectorfield.topology.examples.intervals import hierarchy_examples
from vectorfield.topology.overview_landscape import atlas, landscape_slice


class OverviewLandscapeTests(unittest.TestCase):
    def test_invalid_radius_is_not_reported_as_zero_landscape(self):
        for radius in (-1, float("nan"), float("inf"), True):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                landscape_slice((0, 2, 0), ((0, 1), (1, 2)), 0, (radius,), (1,))

    def test_iterators_preserve_all_query_axes(self):
        args = ((0, 2, 0), ((0, 1), (1, 2)), (0, 1), (0, 1, 2), (1, 2))
        self.assertEqual(atlas(*args), atlas(*(iter(arg) for arg in args)))

    def test_known_two_minima_tent_and_essential_birth(self):
        layers, essential = landscape_slice((0, 2, 0), ((0, 1), (1, 2)), 0,
                                            (0, 0.5, 1, 1.5, 2), (1, 2))
        self.assertEqual(layers, [[0, 0.5, 1, 0.5, 0], [0, 0, 0, 0, 0]])
        self.assertEqual(list(essential), [0])

    def test_closed_band_does_not_insert_edge_interior(self):
        layers, essential = landscape_slice((-1, 1), ((0, 1),), 0, (0, 0.5, 1), (1,))
        self.assertEqual(layers, [[0, 0, 0]])
        # A PL extension of h would have a new height-zero point inside the edge.
        self.assertEqual(list(essential), [1])

    def test_shift_of_energy_axis_and_disconnected_essential_classes(self):
        values, edges = (0, 2, 0, 7), ((0, 1), (1, 2))
        left = atlas(values, edges, (0, 1, 3), (0, 0.5, 1, 2), (1, 2))
        right = atlas(tuple(h+5 for h in values), edges, (5, 6, 8), (0, 0.5, 1, 2), (1, 2))
        self.assertEqual(left["landscapes"], right["landscapes"])
        self.assertEqual(left["essential_births"], right["essential_births"])
        self.assertEqual(list(left["essential_births"][0]), [0, 7])

    def test_same_ordinary_h0_hierarchy_is_distinguished(self):
        left, right = hierarchy_examples()
        left_layers, _ = landscape_slice(left.values, left.edges, 3.5, (2.0,), (1, 2))
        right_layers, _ = landscape_slice(right.values, right.edges, 3.5, (2.0,), (1, 2))
        self.assertEqual(left_layers, [[0.5], [0.5]])
        self.assertEqual(right_layers, [[0.5], [0.0]])


if __name__ == "__main__":
    unittest.main()
