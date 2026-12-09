import unittest
from fractions import Fraction

from vectorfield.topology.domain import RectilinearMesh
from vectorfield.topology.persistence import lower_star_h0
from vectorfield.topology.sampling_audit import diagonal_ambiguities


class SamplingAuditTests(unittest.TestCase):
    def setUp(self):
        self.mesh = RectilinearMesh((0, 1), (0, 1))

    def test_checkerboard_interval_and_two_diagonals(self):
        values = (0, 2, 2, 0)
        found = diagonal_ambiguities(values, self.mesh.cells)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].low_vertices, (0, 3))
        self.assertEqual((found[0].threshold_start, found[0].threshold_stop), (0, 2))
        diagrams = [tuple((p.birth, p.death) for p in
                         lower_star_h0(values, self.mesh.pl_edges(diagonal)).finite_pairs)
                    for diagonal in ("main", "anti")]
        self.assertEqual(diagrams, [(), ((0.0, 2.0),)])

    def test_other_low_diagonal(self):
        found = diagonal_ambiguities((3, 1, 0, 4), self.mesh.cells)
        self.assertEqual(found[0].low_vertices, (1, 2))
        self.assertEqual((found[0].threshold_start, found[0].threshold_stop), (1, 3))

    def test_flat_monotone_and_zero_width_not_flagged(self):
        for values in ((0, 0, 0, 0), (0, 1, 1, 2), (0, 1, 2, 1)):
            self.assertEqual(diagonal_ambiguities(values, self.mesh.cells), ())

    def test_exact_large_integer_and_rational_comparisons(self):
        large = 2**60
        found = diagonal_ambiguities((large, large+1, large+1, large), self.mesh.cells)
        self.assertEqual(found[0].threshold_stop-found[0].threshold_start, 1)
        tiny = Fraction(1, 10**100)
        found = diagonal_ambiguities((0, tiny, tiny, 0), self.mesh.cells)
        self.assertEqual(found[0].threshold_stop, tiny)

    def test_no_epsilon_collapsing_adjacent_float_values(self):
        next_float = 1.0000000000000002
        found = diagonal_ambiguities((1.0, next_float, next_float, 1.0), self.mesh.cells)
        self.assertEqual(found[0].threshold_start, 1.0)
        self.assertEqual(found[0].threshold_stop, next_float)

    def test_local_flag_is_not_global_difference_certificate(self):
        # Outside vertex 4 at height 0 already connects the low corners.
        values = (0, 2, 2, 0, 0)
        external = ((0, 4), (3, 4))
        self.assertEqual(len(diagonal_ambiguities(values, self.mesh.cells)), 1)
        a = lower_star_h0(values, self.mesh.pl_edges("main")+external)
        b = lower_star_h0(values, self.mesh.pl_edges("anti")+external)
        self.assertEqual(a.finite_pairs, b.finite_pairs)

    def test_invalid_samples_and_cells(self):
        for values in ((0, float("nan"), 1, 0), (0, float("inf"), 1, 0)):
            with self.assertRaises(ValueError):
                diagonal_ambiguities(values, self.mesh.cells)
        with self.assertRaises(TypeError):
            diagonal_ambiguities((False, 0, 1, 1), self.mesh.cells)
        with self.assertRaises(ValueError):
            diagonal_ambiguities((0, 1, 2, 3), ((0, 1, 2, 2),))
