"""Independent geometric examples and open-interval checks for marked interleavings."""

import unittest
from dataclasses import replace
from fractions import Fraction

from vectorfield.topology.band_connectivity import OpenInterval
from vectorfield.topology.disk_distance import (
    decide_interleaving,
    marked_distance,
    reference_distances,
)
from vectorfield.topology.disk_pcot import DiskPCOT
from vectorfield.topology.disk_sections import disk_section, inclusion_map


def segment(low=0, high=3):
    return DiskPCOT((low, high), ((0, 1),), 1)


def twig():
    # The second lower branch runs from 1 to its join at 2.
    return DiskPCOT((0, 1, 2, 3), ((0, 2), (1, 2), (2, 3)), 3)


class MarkedDistanceTests(unittest.TestCase):
    def test_reference_features_obey_the_distance_bound(self):
        a, b = twig(), segment()
        c = replace(a, boundary=0)
        anchors = (b, c, a)
        distance = marked_distance(a, b)
        va, vb = reference_distances(a, anchors), reference_distances(b, iter(anchors))
        self.assertEqual(va, (distance, marked_distance(a, c), 0))
        self.assertEqual(vb, (0, marked_distance(b, c), distance))
        self.assertEqual(max(abs(x - y) for x, y in zip(va, vb)), distance)
        self.assertEqual(reference_distances(a, ()), ())

    def test_identity_and_rational_translation(self):
        tree = twig()
        self.assertEqual(marked_distance(tree, tree), 0)
        step = Fraction(1, 11)
        translated = replace(tree, heights=tuple(h - step for h in tree.heights))
        # Identity of underlying points has height error step. The marked
        # boundary values already differ by step, so no smaller radius works.
        for left, right in ((tree, translated), (translated, tree)):
            self.assertIsNone(decide_interleaving(left, right, step - Fraction(1, 10**40)))
            distance = marked_distance(left, right)
            self.assertIsInstance(distance, Fraction)
            self.assertEqual(distance, step)
            self.assertTrue(decide_interleaving(left, right, step).verify())

    def test_subdivision_and_arbitrary_band_and_vertex_ids(self):
        # Original vertices 0,1,2,3 become 4,0,3,1; split the first band at 2/3.
        tree = twig()
        refined = DiskPCOT((1, 3, Fraction(2, 3), 2, 0),
                           ((3, 1), (0, 3), (2, 3), (4, 2)), 1)
        self.assertEqual(marked_distance(tree, refined), 0)
        witness = decide_interleaving(tree, refined, 0)
        self.assertTrue(witness.verify())
        # A height just above 1 sees both lower bands in opposite component order.
        query = OpenInterval(Fraction(16, 15), Fraction(15, 13))
        self.assertEqual(witness.images("forward", query), (1, 0))
        self.assertEqual(witness.images("backward", query), (1, 0))

    def test_half_length_of_unmarked_twig_and_its_height_reflection(self):
        # Project the extra branch onto the main trunk at the same height.
        # A return trip of width 2e reaches the join from EVERY open
        # neighborhood of the short tip exactly when 2e >= 2-1. Below
        # that radius the two branches remain distinct on a small query,
        # while the unbranched tree can carry only a single component.
        for branched, line in (
            (twig(), segment()),
            (DiskPCOT((3, 2, 1, 0), ((2, 0), (2, 1), (3, 2)), 3),
             DiskPCOT((3, 0), ((1, 0),), 1)),
        ):
            with self.subTest(branched=branched):
                half = Fraction(1, 2)
                self.assertIsNone(decide_interleaving(branched, line, half - Fraction(1, 10**45)))
                self.assertEqual(marked_distance(branched, line), half)
                self.assertEqual(marked_distance(line, branched), half)
                self.assertTrue(decide_interleaving(branched, line, half).verify())

    def test_same_geometric_interval_with_oppositely_marked_ends(self):
        upper = segment()
        lower = replace(upper, boundary=0)
        # Marked-point height difference is 3, and radius 3 covers
        # the entire common carrier from either marked end.
        self.assertIsNone(decide_interleaving(upper, lower, Fraction(299, 100)))
        self.assertEqual(marked_distance(upper, lower), 3)
        self.assertTrue(decide_interleaving(upper, lower, 3).verify())

    def test_equal_marked_heights_on_inequivalent_arms(self):
        # Both marks have height 0. Mark 0 lies on an ascending arm and
        # mark 1 on a descending arm whose first junction is at -2.
        tree = DiskPCOT((0, 0, -3, 3, -2, 2),
                        ((0, 5), (4, 1), (2, 4), (5, 3), (4, 5)), 0)
        other = replace(tree, boundary=1)
        # At e < 2 choose J=(-delta,2), 0 < delta < 2-e. Its marked
        # image stays on arm 1 since J^e misses its junction at -2.
        # The subquery (e,2) on arm 0 expands to (0,2+e), disjoint from
        # arm 1. At e=2 ordinary inclusion sends the marks to the same
        # component: every expanded marked section contains [-2,2].
        for e in (0, 2 - Fraction(1, 10**20)):
            self.assertIsNone(decide_interleaving(tree, other, e))
        self.assertEqual(marked_distance(tree, other), 2)
        self.assertTrue(decide_interleaving(tree, other, 2).verify())

    def test_certificate_naturality_and_roundtrips_on_arbitrary_queries(self):
        left, right = twig(), segment()
        e = Fraction(1, 2)
        witness = decide_interleaving(left, right, e)
        self.assertTrue(witness.verify())
        # Test some strict endpoint ties as well as unrelated rationals,
        # empty tail sections, a marked section, and a very small query.
        d = Fraction(1, 10**28)
        intervals = [OpenInterval(a, b) for a, b in (
            (-5, -4), (-2, Fraction(13, 11)), (-1, 1), (1 - d, 1 + d),
            (1, Fraction(17, 11)), (Fraction(13, 11), Fraction(17, 12)),
            (Fraction(5, 4), 2), (Fraction(7, 4), 2 + d),
            (2, 3), (3 - d, 3 + d), (3, 4), (-5, 5),
        )]

        for source, target, direction, reverse in (
            (left, right, "forward", "backward"), (right, left, "backward", "forward")
        ):
            for small in intervals:
                with self.subTest(direction=direction, small=small):
                    indices = witness.images(direction, small)
                    a = disk_section(source, small)
                    b = disk_section(target, small.expanded(e))
                    self.assertIsInstance(indices, tuple)
                    self.assertEqual(len(a.components), len(indices))
                    self.assertTrue(all(type(i) is int and 0 <= i < len(b.components)
                                        for i in indices))
                    if a.boundary_component is not None:
                        self.assertEqual(indices[a.boundary_component], b.boundary_component)
                    back = witness.images(reverse, small.expanded(e))
                    self.assertEqual(tuple(back[j] for j in indices),
                                     inclusion_map(source, small, small.expanded(2 * e)))
                    for large in intervals:
                        if not small.is_subset_of(large):
                            continue
                        top = inclusion_map(source, small, large)
                        bottom = inclusion_map(target, small.expanded(e), large.expanded(e))
                        large_images = witness.images(direction, large)
                        self.assertEqual(tuple(large_images[i] for i in top),
                                         tuple(bottom[j] for j in indices))

    def test_tampered_witness_rejected(self):
        tree = twig()
        witness = decide_interleaving(tree, tree, 0)
        self.assertTrue(witness.verify())
        self.assertFalse(replace(witness, right=replace(tree, orientation=-1)).verify())
        self.assertFalse(replace(witness, epsilon=Fraction(-1, 10**20)).verify())

        tables = dict(witness._tables)
        cell = next(key for key, (forward, _) in tables.items() if len(forward) == 2)
        forward, backward = tables[cell]
        # Both entries still index real components. Collapsing two source
        # components in this cell violates the required inverse at radius 0.
        tables[cell] = ((forward[0], forward[0]), backward)
        self.assertFalse(replace(witness, _tables=tables).verify())
        del tables[cell]
        self.assertFalse(replace(witness, _tables=tables).verify())

    def test_orientation_and_invalid_radii(self):
        tree = twig()
        opposite = replace(tree, orientation=-1)
        for operation in (lambda: marked_distance(tree, opposite),
                          lambda: decide_interleaving(tree, opposite, 20)):
            with self.assertRaises(ValueError):
                operation()
        for radius in (-1, Fraction(-1, 10**60), True, "0"):
            with self.subTest(radius=radius), self.assertRaises((TypeError, ValueError)):
                decide_interleaving(tree, tree, radius)


if __name__ == "__main__":
    unittest.main()
