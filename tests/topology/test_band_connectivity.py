import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import combinations

from vectorfield.topology.band_connectivity import (
    BandQuery,
    ComponentMap,
    OpenInterval,
    RawBandConnectivity,
    exact_scalar,
    identity_interleaving,
    vertex_induced_map,
)
from vectorfield.topology.examples.intervals import hierarchy_examples, saddle_swap_examples
from vectorfield.topology.reeb_order import discrete_reeb_poset


class BandConnectivityTests(unittest.TestCase):
    def test_exact_scalars_and_open_endpoints(self):
        large = 2**100
        graph = RawBandConnectivity((large, large+1, large+1, large+2), ((0, 1), (1, 2), (2, 3)))
        interval = OpenInterval(large, large+2)
        section = graph.query(interval)
        self.assertEqual(section.components, ((1, 2),))
        self.assertEqual(section.component_of, (-1, 0, 0, -1))
        self.assertEqual(exact_scalar(0.1), Fraction.from_float(0.1))
        self.assertNotEqual(exact_scalar(0.1), Fraction(1, 10))
        self.assertEqual(exact_scalar(Fraction(1, 7)), Fraction(1, 7))
        self.assertTrue(all(type(value) is Fraction for value in graph.values))
        for value in (True, None, "1"):
            with self.assertRaises(TypeError):
                exact_scalar(value)
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                exact_scalar(value)

    def test_empty_section_and_invalid_empty_interval(self):
        graph = RawBandConnectivity((0, 1), ((0, 1),))
        empty = graph.query(OpenInterval(Fraction(1, 4), Fraction(3, 4)))
        self.assertEqual(empty.components, ())
        self.assertEqual(empty.component_of, (-1, -1))
        mapping = graph.inclusion(empty.interval, OpenInterval(-1, 2))
        self.assertEqual(mapping.images, ())
        self.assertEqual(mapping.image_size, 0)
        self.assertTrue(mapping.is_injective)
        for lower, upper in ((0, 0), (2, 1)):
            with self.assertRaises(ValueError):
                OpenInterval(lower, upper)
        with self.assertRaises(ValueError):
            graph.thicken(-1)
        with self.assertRaises(ValueError):
            OpenInterval(0, 1).expanded(-1)

    def test_components_merge_under_inclusion(self):
        graph = RawBandConnectivity((0, 2, 0), ((0, 1), (1, 2)))
        small, large = OpenInterval(-1, 1), OpenInterval(-1, 3)
        mapping = graph.inclusion(small, large)
        self.assertEqual(mapping.source.components, ((0,), (2,)))
        self.assertEqual(mapping.target.components, ((0, 1, 2),))
        self.assertEqual(mapping.images, (0, 0))
        self.assertEqual(mapping.image_size, 1)
        self.assertFalse(mapping.is_injective)
        with self.assertRaises(ValueError):
            graph.inclusion(large, small)

    def test_functor_identity_and_composition(self):
        graph = RawBandConnectivity((0, 3, 1, 2), ((0, 1), (1, 2), (2, 3)))
        intervals = [OpenInterval(a, b) for a, b in combinations((-1, 0, 1, 2, 3, 4), 2)]
        for interval in intervals:
            identity = graph.inclusion(interval, interval)
            self.assertEqual(identity.images, tuple(range(len(identity.source.components))))
        for first in intervals:
            for middle in intervals:
                if not first.is_subset_of(middle):
                    continue
                for last in intervals:
                    if middle.is_subset_of(last):
                        self.assertEqual(graph.inclusion(first, middle).then(graph.inclusion(middle, last)),
                                         graph.inclusion(first, last))

    def test_thickening_strict_semigroup_on_queries_and_maps(self):
        graph = RawBandConnectivity((0, Fraction(1, 2), 1), ((0, 1), (1, 2)))
        epsilon, eta = Fraction(1, 10), Fraction(1, 3)
        first = graph.thicken(epsilon).thicken(eta)
        second = graph.thicken(epsilon+eta)
        self.assertEqual(first, second)
        small, large = OpenInterval(Fraction(2, 5), Fraction(3, 5)), OpenInterval(0, 1)
        self.assertEqual(first.query(small), second.query(small))
        self.assertEqual(first.inclusion(small, large), second.inclusion(small, large))
        self.assertEqual(graph.thicken(0).query(small), graph.query(small))
        self.assertEqual(graph.thicken(0).inclusion(small, large), graph.inclusion(small, large))

    def test_interleaving_naturality_and_roundtrips(self):
        edges = ((0, 1), (1, 2), (1, 3))
        left = RawBandConnectivity((0, 1, 2, 1), edges)
        right = RawBandConnectivity((0, 1, 2, Fraction(15, 16)), edges)
        certificate = identity_interleaving(left, right)
        self.assertEqual(certificate.epsilon, Fraction(1, 16))
        endpoints = (-1, 0, Fraction(15, 16), 1, Fraction(17, 16), 2, 3)
        intervals = [OpenInterval(a, b) for a, b in combinations(endpoints, 2)]
        for interval in intervals:
            expanded = interval.expanded(certificate.epsilon)
            twice = interval.expanded(2*certificate.epsilon)
            self.assertEqual(certificate.forward(interval).then(certificate.backward(expanded)),
                             left.inclusion(interval, twice))
            self.assertEqual(certificate.backward(interval).then(certificate.forward(expanded)),
                             certificate.right_aligned.inclusion(interval, twice))
            for larger in intervals:
                if interval.is_subset_of(larger):
                    self.assertEqual(
                        left.inclusion(interval, larger).then(certificate.forward(larger)),
                        certificate.forward(interval).then(certificate.right_aligned.inclusion(
                            expanded, larger.expanded(certificate.epsilon))),
                    )
                    self.assertEqual(
                        certificate.right_aligned.inclusion(interval, larger).then(certificate.backward(larger)),
                        certificate.backward(interval).then(left.inclusion(
                            expanded, larger.expanded(certificate.epsilon))),
                    )

    def test_gauge_alignment_is_exact_and_has_correct_sign(self):
        edges = ((0, 1), (1, 2), (1, 3))
        left = RawBandConnectivity((0, 1, 2, 1), edges)
        epsilon = Fraction(1, 2**60)
        right = RawBandConnectivity((0, 1, 2, 1-epsilon), edges)
        certificate = identity_interleaving(left, right, mod_constant=True)
        self.assertEqual(certificate.right_shift, epsilon/2)
        self.assertEqual(certificate.epsilon, epsilon/2)
        self.assertEqual(certificate.right_aligned.values,
                         tuple(value+epsilon/2 for value in right.values))
        translated = identity_interleaving(left, left.translated(123), mod_constant=True)
        self.assertEqual(translated.right_shift, -123)
        self.assertEqual(translated.epsilon, 0)
        interval = OpenInterval(-1, 3)
        self.assertEqual(translated.forward(interval), left.inclusion(interval, interval))

    def test_same_graph_and_radius_validation(self):
        left = RawBandConnectivity((0, 1), ((0, 1),))
        right = RawBandConnectivity((0, 2), ((0, 1),))
        with self.assertRaises(ValueError):
            identity_interleaving(left, right, epsilon=Fraction(1, 2))
        self.assertEqual(identity_interleaving(left, right, epsilon=2).epsilon, 2)
        with self.assertRaises(ValueError):
            identity_interleaving(left, RawBandConnectivity((0, 1), ()))
        with self.assertRaises(ValueError):
            identity_interleaving(left, RawBandConnectivity((0,), ()))

    def test_graph_validation_and_disconnected_inputs(self):
        graph = RawBandConnectivity((0, 1, 0), ((1, 0), (0, 1)))
        self.assertEqual(graph.edges, ((0, 1),))
        self.assertEqual(graph.query(OpenInterval(-1, 2)).components, ((0, 1), (2,)))
        self.assertEqual(graph, RawBandConnectivity((0, 1, 0), ((0, 1),)))
        with self.assertRaises(FrozenInstanceError):
            graph.values = (Fraction(0),)
        with self.assertRaises(ValueError):
            RawBandConnectivity((), ())
        for edges in (((0, 0),), ((0, 2),), ((False, 1),), ((0, 1, 2),)):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                RawBandConnectivity((0, 1), edges)

    def test_vertex_induced_map_rejects_missing_or_split_component(self):
        interval = OpenInterval(-1, 2)
        connected = RawBandConnectivity((0, 1), ((0, 1),)).query(interval)
        split = RawBandConnectivity((0, 1), ()).query(interval)
        missing = RawBandConnectivity((0, 3), ((0, 1),)).query(interval)
        with self.assertRaises(ValueError):
            vertex_induced_map(connected, split)
        with self.assertRaises(ValueError):
            vertex_induced_map(connected, missing)
        merge = vertex_induced_map(split, connected)
        self.assertEqual(merge.images, (0, 0))
        with self.assertRaises(ValueError):
            merge.then(merge)
        with self.assertRaises(ValueError):
            ComponentMap(split, connected, (0,))
        with self.assertRaises(ValueError):
            BandQuery(interval, ((0,),), (0, 0))

    def test_raw_functor_is_not_silently_replaced_by_reeb_quotient(self):
        values, edges = (0, 1, 2, 1), ((0, 1), (1, 2), (2, 3), (3, 0))
        poset = discrete_reeb_poset(values, edges)
        self.assertEqual(poset.class_of[1], poset.class_of[3])
        query = RawBandConnectivity(values, edges).query(OpenInterval(Fraction(1, 2), Fraction(3, 2)))
        self.assertEqual(query.components, ((1,), (3,)))

    def test_raw_induced_graph_does_not_satisfy_general_cosheaf_gluing(self):
        graph = RawBandConnectivity((0, 2), ((0, 1),))
        left = graph.query(OpenInterval(-1, Fraction(5, 4)))
        right = graph.query(OpenInterval(Fraction(3, 4), 3))
        overlap = graph.query(OpenInterval(Fraction(3, 4), Fraction(5, 4)))
        whole = graph.query(OpenInterval(-1, 3))
        self.assertEqual((len(left.components), len(right.components), len(overlap.components)), (1, 1, 0))
        self.assertEqual(len(whole.components), 1)
        # The pushout over the empty overlap has two elements, not one.

    def test_hierarchy_has_band_information_beyond_same_h0_diagram(self):
        chain, balanced = hierarchy_examples()
        interval = OpenInterval(Fraction(3, 2), Fraction(11, 2))
        left = RawBandConnectivity(chain.values, chain.edges)
        right = RawBandConnectivity(balanced.values, balanced.edges)
        self.assertEqual(len(left.query(interval).components), 3)
        self.assertEqual(len(right.query(interval).components), 2)

    def test_saddle_swap_certificate_tracks_exact_small_change(self):
        delta = Fraction(1, 100)
        examples = saddle_swap_examples(delta)
        left, right = (RawBandConnectivity(example.values, example.edges) for example in examples)
        certificate = identity_interleaving(left, right)
        self.assertEqual(certificate.epsilon, 2*delta)
        interval = OpenInterval(Fraction(7, 2), Fraction(9, 2))
        self.assertEqual(certificate.forward(interval).then(
            certificate.backward(interval.expanded(certificate.epsilon))),
            left.inclusion(interval, interval.expanded(2*certificate.epsilon)))


if __name__ == "__main__":
    unittest.main()
