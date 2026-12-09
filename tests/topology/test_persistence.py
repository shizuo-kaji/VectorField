"""Hand-computed and independent connectivity checks for lower-star H0."""

import itertools
import math
import unittest

from vectorfield.topology.persistence import MergeEvent, PersistencePair, lower_star_h0


class LowerStarH0Tests(unittest.TestCase):
    def test_hand_computed_path(self):
        result = lower_star_h0([0, 3, 1, 4, 2], [(0, 1), (1, 2), (2, 3), (3, 4)])
        self.assertEqual(result.finite_pairs, (
            PersistencePair(1, 3, 2, 1), PersistencePair(2, 4, 4, 3),
        ))
        self.assertEqual(result.merge_events, (
            MergeEvent(3, 0, (0, 2), 1), MergeEvent(4, 0, (0, 4), 3),
        ))
        self.assertEqual(result.essential_births, (0,))
        self.assertEqual(result.essential_birth_vertices, (0,))
        self.assertEqual(tuple(pair.persistence for pair in result.finite_pairs), (2, 2))

    def test_disconnected_plateau_bridges_form_one_multiway_event(self):
        # Vertices 3 and 4 have no edge between them. They become connected
        # through predecessor 1 and must nevertheless produce one merge.
        values = [0, 1, 2, 3, 3]
        edges = [(0, 3), (1, 3), (1, 4), (2, 4)]
        result = lower_star_h0(values, edges)
        self.assertEqual(result.merge_events, (MergeEvent(3, 0, (0, 1, 2), 3),))
        self.assertEqual(result.finite_pairs, (
            PersistencePair(1, 3, 1, 3), PersistencePair(2, 3, 2, 3),
        ))
        for permutation in itertools.permutations(edges):
            self.assertEqual(lower_star_h0(values, permutation), result)
            self.assertEqual(lower_star_h0(values, ((b, a) for a, b in permutation)), result)

    def test_new_plateau_components_do_not_add_zero_bars_or_children(self):
        result = lower_star_h0([0, 1, 1, 1], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(result.finite_pairs, ())
        self.assertEqual(result.merge_events, ())
        self.assertEqual(result.essential_birth_vertices, (0,))

    def test_equal_births_use_smallest_vertex_survivor(self):
        result = lower_star_h0([0, 0, 0, 1, 1], [(0, 3), (1, 3), (1, 4), (2, 4)])
        self.assertEqual(result.merge_events, (MergeEvent(1, 0, (0, 1, 2), 3),))
        self.assertEqual(result.finite_pairs, (
            PersistencePair(0, 1, 1, 3), PersistencePair(0, 1, 2, 3),
        ))

    def test_two_independent_merges_at_one_height_stay_separate(self):
        result = lower_star_h0([0, 0, 0, 0, 1, 1], [(0, 4), (1, 4), (2, 5), (3, 5)])
        self.assertEqual(result.merge_events, (
            MergeEvent(1, 0, (0, 1), 4), MergeEvent(1, 2, (2, 3), 5),
        ))
        self.assertEqual(result.essential_birth_vertices, (0, 2))

    def test_empty_isolated_and_disconnected_plateaus(self):
        empty = lower_star_h0([], [])
        self.assertEqual(empty.finite_pairs, ())
        self.assertEqual(empty.essential_births, ())
        self.assertEqual(empty.merge_events, ())
        isolated = lower_star_h0([2, -1, 2], [])
        self.assertEqual(isolated.essential_births, (-1, 2, 2))
        self.assertEqual(isolated.essential_birth_vertices, (1, 0, 2))
        plateaus = lower_star_h0([1, 1, 1, 1], [(0, 1), (2, 3)])
        self.assertEqual(plateaus.essential_birth_vertices, (0, 2))
        self.assertEqual(plateaus.finite_pairs, ())
        self.assertEqual(plateaus.merge_events, ())

    def test_duplicate_edges_are_harmless(self):
        self.assertEqual(
            lower_star_h0([0, 2, 0], [(0, 1), (1, 2)]),
            lower_star_h0([0, 2, 0], [(0, 1), (1, 0), (1, 2), (2, 1), (0, 1)]),
        )

    def test_translation_preserves_lengths_and_combinatorial_data(self):
        values, edges, shift = [0, 3, 1, 4, 2], [(0, 1), (1, 2), (2, 3), (3, 4)], 7.5
        original = lower_star_h0(values, edges)
        shifted = lower_star_h0([value + shift for value in values], edges)
        for left, right in zip(original.finite_pairs, shifted.finite_pairs, strict=True):
            self.assertEqual((right.birth, right.death), (left.birth + shift, left.death + shift))
            self.assertEqual(right.persistence, left.persistence)
            self.assertEqual((right.birth_vertex, right.death_vertex), (left.birth_vertex, left.death_vertex))
        self.assertEqual(shifted.essential_births, tuple(birth + shift for birth in original.essential_births))
        for left, right in zip(original.merge_events, shifted.merge_events, strict=True):
            self.assertEqual(right.height, left.height + shift)
            self.assertEqual(right.child_birth_vertices, left.child_birth_vertices)
            self.assertEqual(right.surviving_birth_vertex, left.surviving_birth_vertex)

    def test_rejects_invalid_values(self):
        for value in [math.nan, math.inf, -math.inf, 10**1000]:
            with self.subTest(value_type=type(value)), self.assertRaises(ValueError):
                lower_star_h0([value], [])
        for value in [True, "1", None, 1j]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                lower_star_h0([value], [])

    def test_rejects_invalid_edges(self):
        for edge in [(0, 0), (0, 2), (-1, 0), (), (0,), (0, 1, 2)]:
            with self.subTest(edge=edge), self.assertRaises(ValueError):
                lower_star_h0([0, 1], [edge])
        for edge in [(0.0, 1), (False, 1), ("0", 1), None, 3]:
            with self.subTest(edge=edge), self.assertRaises(TypeError):
                lower_star_h0([0, 1], [edge])

    def test_barcode_matches_independent_sublevel_connectivity(self):
        # Exhaust all simple graphs on four vertices and all binary heights.
        # The oracle traverses actual sublevel graphs, independently of the
        # union-find persistence algorithm and its merge-event conventions.
        candidate_edges = list(itertools.combinations(range(4), 2))
        for mask in range(1 << len(candidate_edges)):
            edges = [edge for bit, edge in enumerate(candidate_edges) if mask & (1 << bit)]
            for values in itertools.product([0, 1], repeat=4):
                result = lower_star_h0(values, edges)
                for level in [-1, 0, 0.5, 1, 2]:
                    remaining = {vertex for vertex, value in enumerate(values) if value <= level}
                    components = 0
                    while remaining:
                        components += 1
                        frontier = [remaining.pop()]
                        while frontier:
                            vertex = frontier.pop()
                            neighbors = {
                                b if a == vertex else a
                                for a, b in edges if a == vertex or b == vertex
                            }
                            unseen = remaining & neighbors
                            remaining -= unseen
                            frontier.extend(unseen)
                    alive = sum(pair.birth <= level < pair.death for pair in result.finite_pairs)
                    alive += sum(birth <= level for birth in result.essential_births)
                    self.assertEqual(alive, components, (values, edges, level))


if __name__ == "__main__":
    unittest.main()
