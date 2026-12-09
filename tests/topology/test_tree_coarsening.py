import unittest
from dataclasses import replace
from fractions import Fraction as F
from itertools import pairwise, permutations

from vectorfield.topology.examples.analytic import get_example, visual_examples
from vectorfield.topology.metrics import bottleneck_distance
from vectorfield.topology.orbit_tree import OrbitTree, from_visual_example
from vectorfield.topology.persistence import lower_star_h0
from vectorfield.topology.tree_coarsening import (
    coarsen,
    coarsen_more,
    coarsening_hierarchy,
    refinement_map,
)


def signature(tree):
    forms = {}
    for v in sorted(range(len(tree.heights)), key=tree.heights.__getitem__):
        forms[v] = (tree.heights[v], tuple(sorted(forms[c] for c in tree.children[v])))
    return forms[tree.boundary], tree.orientation


class TreeCoarseningTests(unittest.TestCase):
    def test_identity_keeps_exact_primary_and_decoder(self):
        for example in visual_examples():
            tree = from_visual_example(example)
            result = coarsen(tree, 0)
            self.assertEqual(result.tree, tree)
            self.assertEqual(result.vertex_map, tuple(range(len(tree.heights))))
            self.assertTrue(result.verify(tree))
            if example.id != 'triple_equal':
                self.assertEqual(result.decode_exact_interior(), tree.decode_interior_word())

    def test_collapse_certificate_and_boundary(self):
        tree = OrbitTree((0, F(1, 10), 1, 2), ((0, 2), (1, 2), (2, 3)), 3)
        result = coarsen(tree, 2)
        self.assertEqual(len(result.tree.heights), 2)
        self.assertEqual(result.blocks[0].source_ids, (0, 1, 2))
        self.assertEqual(result.actual_error, F(1, 2))
        self.assertEqual(result.tree.heights, (F(1, 2), F(2)))
        self.assertEqual(result.edge_sources, (((2, 3),),))
        with self.assertRaises(ValueError):
            result.decode_exact_interior()

    def test_short_edge_chain_cannot_accumulate_error(self):
        tree = OrbitTree(tuple(F(i, 10) for i in range(11)), tuple((i, i+1) for i in range(10)), 10)
        result = coarsen(tree, F(1, 20))
        self.assertGreater(len(result.blocks), 2)
        self.assertTrue(result.verify(tree))
        self.assertTrue(all(b.high-b.low <= F(1, 10) for b in result.blocks))

    def test_dyadic_composition_matches_direct_and_maps_commute(self):
        for example in visual_examples():
            tree = from_visual_example(example)
            levels = coarsening_hierarchy(tree, (0, F(1, 8), F(1, 4), F(1, 2), 1, 2))
            for level in levels:
                self.assertEqual(level, coarsen(tree, level.epsilon))
            for fine, coarse in pairwise(levels):
                q = refinement_map(fine, coarse)
                self.assertEqual(tuple(q[v] for v in fine.vertex_map), coarse.vertex_map)

    def test_singletons_do_not_move(self):
        tree = from_visual_example(get_example('double_equal'))
        coarse = coarsen(tree, F(1, 100))
        self.assertEqual(coarse.tree, tree)
        self.assertEqual(coarse.actual_error, 0)

    def test_bin_partition_respects_edges_even_with_wide_branch_ranges(self):
        tree = OrbitTree((0, 5, 6, 8), ((0, 2), (1, 2), (2, 3)), 3)
        for eps in (F(1, 2), 1, 2, 3, 4):
            result = coarsen(tree, eps)
            self.assertTrue(result.verify(tree))
            self.assertTrue(all(result.tree.heights[a] < result.tree.heights[b] for a,b in result.tree.edges))

    def test_relabeling_does_not_change_coarse_structure(self):
        tree = from_visual_example(get_example('triple_nested'))
        reference = coarsen(tree, F(1, 4))
        for p in permutations(range(len(tree.heights))):
            changed = coarsen(tree.relabel(p), F(1, 4))
            self.assertEqual(signature(changed.tree), signature(reference.tree))
            expected = {frozenset(p[v] for v in b.source_ids) for b in reference.blocks}
            self.assertEqual({frozenset(b.source_ids) for b in changed.blocks}, expected)

    def test_energy_shift_equivariance_and_large_rationals(self):
        tree = from_visual_example(get_example('triple_nested'))
        offset = F(10**300)
        shifted = OrbitTree(tuple(h+offset for h in tree.heights), tree.edges, tree.boundary)
        a, b = coarsen(tree, F(1, 4)), coarsen(shifted, F(1, 4))
        self.assertEqual(a.vertex_map, b.vertex_map)
        self.assertEqual(a.actual_error, b.actual_error)
        self.assertEqual(tuple(h+offset for h in a.tree.heights), b.tree.heights)

    def test_tampered_certificate_is_rejected(self):
        tree = from_visual_example(get_example('triple_nested'))
        result = coarsen(tree, F(1, 2))
        for bad in (replace(result, actual_error=F(99)), replace(result, epsilon=F(0)),
                    replace(result, source_fingerprint='wrong')):
            with self.assertRaises(ValueError):
                bad.verify(tree)

    def test_bad_budgets_and_non_nested_step(self):
        tree = from_visual_example(get_example('double_equal'))
        for eps in (-1, True, .1, float('nan')):
            with self.assertRaises(ValueError):
                coarsen(tree, eps)
        result = coarsen(tree, F(1, 4))
        for eps in (0, F(1, 8), F(3, 4)):
            with self.assertRaises(ValueError):
                coarsen_more(result, eps)

    def test_graph_ml_input_comes_from_quotient(self):
        result = coarsen(from_visual_example(get_example('triple_nested')), F(1, 2))
        payload = result.to_ml_graph()
        self.assertEqual(len(payload['x']), len(result.tree.heights))
        self.assertEqual(tuple(zip(*payload['edge_index'])), result.tree.edges)
        self.assertEqual(sum(row[4] for row in payload['x']), 1)
        self.assertNotIn('id', payload['feature_names'])
        self.assertNotIn('cot_type', payload['feature_names'])

    def test_invalid_certificate_scalar_types_are_rejected(self):
        tree = OrbitTree((0, 1, 2), ((0, 1), (1, 2)), 2)
        result = coarsen(tree, 2)
        for value in (float('inf'), float('nan'), True, 2.0, -1):
            for key in ('epsilon', 'actual_error'):
                bad = replace(result, **{key: value})
                with self.assertRaises(ValueError):
                    bad.verify(tree)
                with self.assertRaises(ValueError):
                    bad.to_ml_graph()

    def test_ml_export_rejects_overflow_in_nodes_and_graph_scalars(self):
        large = 10**1000
        tree = OrbitTree((large, large+1), ((0, 1),), 1)
        exact = coarsen(tree, 0)
        self.assertTrue(exact.verify(tree))
        with self.assertRaises(ValueError):
            exact.to_ml_graph()
        small = OrbitTree((0, 1, 2), ((0, 1), (1, 2)), 2)
        exact = coarsen(small, large)
        self.assertTrue(exact.verify(small))
        with self.assertRaises(ValueError):
            exact.to_ml_graph()

    def test_hard_bin_coarsening_is_not_an_input_stable_map(self):
        # Keep this FAILURE OF THE DESIGN as a regression: bounded individual
        # approximation is not continuity/Lipschitz stability of the reducer.
        edges = ((0, 2), (1, 2), (2, 3))
        original = OrbitTree((0, F(1, 2), 1, 2), edges, 3)
        coarse = coarsen(original, F(1, 2))
        self.assertEqual(lower_star_h0(coarse.tree.heights, coarse.tree.edges).finite_pairs, ())
        for delta in (F(1, 16), F(1, 256), F(1, 4096)):
            moved = OrbitTree((0, F(1, 2), 1+delta, 2), edges, 3)
            other = coarsen(moved, F(1, 2))
            pairs = lower_star_h0(other.tree.heights, other.tree.edges).finite_pairs
            diagram = [(p.birth, p.death) for p in pairs]
            self.assertEqual(diagram, [(0.5, float(1+delta))])
            self.assertEqual(bottleneck_distance([], diagram), float(F(1, 4)+delta/2))
