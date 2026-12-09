import unittest

from vectorfield.topology.examples.scalar_fields import (
    equal_diagram_different_hierarchy,
    saddle_center_patch,
    saddle_swap,
    well_strip,
)
from vectorfield.topology.metrics import bottleneck_distance, scalar_distance_mod_constant
from vectorfield.topology.persistence import lower_star_h0
from vectorfield.topology.robustness import anchored_connectivity_radius


def diagram(field):
    return sorted((p.birth, p.death) for p in lower_star_h0(field.values, field.mesh.edges).finite_pairs)


def merge_cluster_sizes(field):
    result = lower_star_h0(field.values, field.mesh.edges)
    clusters = {}
    sizes = []
    for event in result.merge_events:
        merged = set()
        for child in event.child_birth_vertices:
            merged.update(clusters.pop(child, {child}))
        clusters[event.surviving_birth_vertex] = merged
        sizes.append(len(merged))
    return sizes


class ExampleTests(unittest.TestCase):
    def test_strip_preserves_path_persistence(self):
        levels = (8, 0, 4, 1, 5, 3, 6, 2, 8)
        path = lower_star_h0(levels, tuple((i, i+1) for i in range(len(levels)-1)))
        expected = sorted((p.birth, p.death) for p in path.finite_pairs)
        for ny in (3, 9, 17):
            self.assertEqual(diagram(well_strip(levels, ny)), expected)

    def test_identical_diagrams_different_hierarchies(self):
        chain, balanced = equal_diagram_different_hierarchy()
        self.assertEqual(diagram(chain), [(1, 4), (2, 6), (3, 5)])
        self.assertEqual(diagram(chain), diagram(balanced))
        self.assertEqual(bottleneck_distance(diagram(chain), diagram(balanced)), 0)
        self.assertEqual(merge_cluster_sizes(chain), [2, 3, 4])
        self.assertEqual(merge_cluster_sizes(balanced), [2, 2, 4])

    def test_saddle_swap_small_input_long_bars(self):
        for delta in (0.1, 0.01, 0.001):
            a, b = saddle_swap(delta)
            distance = scalar_distance_mod_constant(a.values, b.values).value
            self.assertAlmostEqual(distance, 2*delta)
            self.assertGreater(min(d-birth for birth, d in diagram(a)), 1.8)
            self.assertLessEqual(bottleneck_distance(diagram(a), diagram(b)), distance+1e-12)
            events_a = lower_star_h0(a.values, a.mesh.edges).merge_events
            events_b = lower_star_h0(b.values, b.mesh.edges).merge_events
            self.assertNotEqual(events_a[0].child_birth_vertices, events_b[0].child_birth_vertices)

    def test_normal_form_known_sampled_critical_values(self):
        # sqrt(t)=1/2 and y=0 are mesh vertices, so the local pair is sampled exactly.
        field = saddle_center_patch(0.25, 33, 17)
        result = lower_star_h0(field.values, field.mesh.edges)
        pair = max(result.finite_pairs, key=lambda p: p.persistence)
        self.assertAlmostEqual(pair.persistence, 4*0.25**1.5/3)
        self.assertEqual(field.mesh.boundary_semantics, "cropped")

    def test_stable_anchored_feature_distinguishes_equal_diagrams(self):
        edges = tuple((i, i+1) for i in range(6)) + ((0, 7),)
        chain = (0, 4, 1, 5, 3, 6, 2, 5.5)
        balanced = (0, 4, 1, 6, 2, 5, 3, 5.5)
        a, b = (lower_star_h0(v, edges) for v in (chain, balanced))
        self.assertEqual(sorted((p.birth, p.death) for p in a.finite_pairs),
                         sorted((p.birth, p.death) for p in b.finite_pairs))
        self.assertEqual(anchored_connectivity_radius(chain, edges, 0, 4, 7), 0.25)
        self.assertEqual(anchored_connectivity_radius(balanced, edges, 0, 4, 7), 0)
