"""Independent topological expectations for oriented ribbon graphs and patches."""

import json
import unittest
from itertools import permutations

from vectorfield.topology.ribbon_graph import RibbonGraph


def from_cycles(alpha, cycles):
    sigma = list(range(len(alpha)))
    for cycle in cycles:
        for a, b in zip(cycle, cycle[1:] + cycle[:1]):
            sigma[a] = b
    return RibbonGraph(tuple(alpha), tuple(sigma))


class RibbonTopologyTests(unittest.TestCase):
    def test_same_bouquet_incidence_different_rotation_gives_different_surface(self):
        planar = from_cycles((1, 0, 3, 2), ((0, 1, 2, 3),))
        interleaved = from_cycles((1, 0, 3, 2), ((0, 2, 1, 3),))
        for graph, expected in ((planar, (0, 3)), (interleaved, (1, 1))):
            component, = graph.surface_components()
            self.assertEqual((component.genus, component.boundary_count), expected)
            self.assertEqual(component.euler_characteristic, -1)
            self.assertEqual(component.vertex_count, 1)
            self.assertEqual(component.edge_count, 2)
        self.assertNotEqual(planar.canonical_signature(), interleaved.canonical_signature())

    def test_theta_has_pair_of_pants_or_punctured_torus_thickening(self):
        alpha = (1, 0, 3, 2, 5, 4)
        pants = from_cycles(alpha, ((0, 2, 4), (1, 5, 3)))
        torus = from_cycles(alpha, ((0, 2, 4), (1, 3, 5)))
        self.assertEqual((pants.surface_components()[0].genus, len(pants.boundary_cycles())), (0, 3))
        self.assertEqual((torus.surface_components()[0].genus, len(torus.boundary_cycles())), (1, 1))

    def test_tree_thickens_to_a_disk(self):
        graph = from_cycles((1, 0, 3, 2, 5, 4), ((0,), (1, 2, 4), (3,), (5,)))
        component, = graph.surface_components()
        self.assertEqual((component.vertex_count, component.edge_count, component.boundary_count,
                          component.genus, component.euler_characteristic), (4, 3, 1, 0, 1))

    def test_boundary_walk_partition_and_euler_for_all_six_dart_orders(self):
        alpha = (1, 0, 3, 2, 5, 4)
        for sigma in permutations(range(6)):
            graph = RibbonGraph(alpha, sigma)
            self.assertEqual(sorted(d for c in graph.boundary_cycles() for d in c), list(range(6)))
            for component in graph.surface_components():
                self.assertEqual(component.euler_characteristic,
                                 2 - 2 * component.genus - component.boundary_count)

    def test_empty_and_disconnected_graphs(self):
        empty = RibbonGraph((), ())
        self.assertEqual(empty.surface_components(), ())
        self.assertEqual(empty.canonical_signature(), ())
        # An edge (disk) and a one-loop bouquet (annulus).
        graph = from_cycles((1, 0, 3, 2), ((0,), (1,), (2, 3)))
        self.assertEqual([(c.genus, c.boundary_count) for c in graph.surface_components()], [(0, 1), (0, 2)])


class RibbonIdentityTests(unittest.TestCase):
    def test_reflection_is_not_automatically_identified(self):
        # A chiral map: one degree-seven vertex and one leaf. The mirror has
        # the same graph and surface invariants, but opposite cyclic order.
        graph = RibbonGraph((1, 0, 3, 2, 5, 4, 7, 6), (4, 3, 5, 0, 6, 1, 2, 7))
        inverse_sigma = tuple(graph.sigma.index(i) for i in range(8))
        mirror = RibbonGraph(graph.alpha, inverse_sigma)
        self.assertEqual([(c.genus, c.boundary_count) for c in graph.surface_components()],
                         [(c.genus, c.boundary_count) for c in mirror.surface_components()])
        self.assertNotEqual(graph.canonical_signature(), mirror.canonical_signature())

    def test_every_small_relabel_has_same_oriented_signature(self):
        graph = from_cycles((1, 0, 3, 2, 5, 4), ((0, 2, 4), (1,), (3, 5)))
        signature = graph.canonical_signature()
        for mapping in permutations(range(6)):
            renamed = graph.relabel(mapping)
            self.assertEqual(renamed.canonical_signature(), signature)
            inverse = tuple(mapping.index(i) for i in range(6))
            self.assertEqual(renamed.relabel(inverse), graph)

    def test_json_roundtrip_and_bad_schema(self):
        graph = from_cycles((1, 0, 3, 2), ((0, 2, 1, 3),))
        self.assertEqual(RibbonGraph.from_dict(json.loads(json.dumps(graph.to_dict()))), graph)
        for bad in ({}, {**graph.to_dict(), "cot": "b"}, {**graph.to_dict(), "schema": "other"}):
            with self.assertRaises(ValueError):
                RibbonGraph.from_dict(bad)

    def test_invalid_permutations_fail_without_coercion(self):
        for alpha, sigma in (((0,), (0,)), ((1, 2, 0), (0, 1, 2)), ((1, 0), (0, 0)),
                             ((1, 0), (0,)), ((True, 0), (0, 1)), ((1, 0), (0.0, 1))):
            with self.subTest(alpha=alpha, sigma=sigma), self.assertRaises(ValueError):
                RibbonGraph(alpha, sigma)
        with self.assertRaises(ValueError):
            RibbonGraph((1, 0), (0, 1)).relabel((0, 0))


class RibbonPatchTests(unittest.TestCase):
    def test_tree_patch_splices_external_port_order(self):
        # Two adjacent three-valent vertices, each with two external leaves.
        graph = from_cycles((1, 0, 3, 2, 5, 4, 7, 6, 9, 8),
                            ((0, 2, 4), (1, 6, 8), (3,), (5,), (7,), (9,)))
        patch = graph.summarize_patch((0, 1))
        self.assertEqual(patch.internal_edges, ((0, 1),))
        self.assertEqual(patch.external_ports, ((2, 3), (4, 5), (6, 7), (8, 9)))
        self.assertEqual(patch.boundary_ports, ((6, 8, 2, 4),))
        self.assertTrue(patch.can_contract_to_vertex)
        self.assertEqual((patch.components[0].genus, patch.components[0].boundary_count), (0, 1))

    def test_loop_patch_retains_empty_inner_boundary(self):
        # One loop plus one port, whose outside endpoint is a leaf.
        graph = from_cycles((1, 0, 3, 2), ((0, 1, 2), (3,)))
        patch = graph.summarize_patch((0,))
        self.assertEqual(patch.boundary_ports, ((2,), ()))
        self.assertFalse(patch.can_contract_to_vertex)
        self.assertEqual((patch.components[0].genus, patch.components[0].boundary_count), (0, 2))

    def test_handle_patch_cannot_become_an_ordinary_vertex(self):
        graph = from_cycles((1, 0, 3, 2, 5, 4), ((0, 2, 1, 3, 4), (5,)))
        patch = graph.summarize_patch((0,))
        self.assertEqual(patch.boundary_ports, ((4,),))
        self.assertEqual((patch.components[0].genus, patch.components[0].boundary_count), (1, 1))
        self.assertFalse(patch.can_contract_to_vertex)

    def test_whole_graph_patch_preserves_all_surface_components(self):
        graph = from_cycles((1, 0, 3, 2, 5, 4), ((0, 1, 2, 3), (4,), (5,)))
        patch = graph.summarize_patch(range(len(graph.vertex_cycles())))
        self.assertEqual(patch.components, graph.surface_components())
        self.assertEqual(patch.external_ports, ())
        self.assertEqual(patch.boundary_ports, ((), (), (), ()))
        self.assertFalse(patch.can_contract_to_vertex)
        self.assertEqual(len(json.loads(json.dumps(patch.to_dict()))["components"]), 2)

    def test_invalid_patch_selection_rejected(self):
        graph = RibbonGraph((1, 0), (0, 1))
        for ids in ((), (0, 0), (-1,), (2,), (True,), (0.0,)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                graph.summarize_patch(ids)


if __name__ == "__main__":
    unittest.main()
