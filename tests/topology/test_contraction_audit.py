import unittest
from fractions import Fraction

from vectorfield.topology.contraction_audit import audit_event_block
from vectorfield.topology.reeb_order import FiniteReebPoset, discrete_reeb_poset


class EventBlockAuditTests(unittest.TestCase):
    def test_short_edges_do_not_justify_long_chain_collapse(self):
        values = tuple(Fraction(i, 10) for i in range(11))
        poset = discrete_reeb_poset(values, tuple((i, i+1) for i in range(10)))
        epsilon = Fraction(1, 20)
        for edge in poset.cover_relations:
            self.assertTrue(audit_event_block(poset, edge, epsilon).height_compatible)
        whole = audit_event_block(poset, range(11), epsilon)
        self.assertEqual(whole.minimum_flattening_radius, Fraction(1, 2))
        self.assertFalse(whole.height_compatible)
        self.assertTrue(whole.connected)
        self.assertEqual(poset.heights, values)  # audit does not perform contraction

    def test_saddle_pair_exact_collision_budget(self):
        d = Fraction(1, 10)
        poset = discrete_reeb_poset((0, 4-d, 4+d, 8), ((0, 1), (1, 2), (2, 3)))
        below = audit_event_block(poset, (1, 2), d/2)
        at = audit_event_block(poset, (1, 2), d)
        above = audit_event_block(poset, (1, 2), 2*d)
        self.assertFalse(below.height_compatible)
        self.assertEqual(at.feasible_height_window, (Fraction(4), Fraction(4)))
        self.assertEqual(above.feasible_height_window, (4-d, 4+d))
        self.assertEqual(at.external_ports, ((0, 1), (2, 3)))

    def test_height_feasibility_does_not_imply_connected_block(self):
        poset = discrete_reeb_poset((0, 1, 2), ((0, 1), (1, 2)))
        audit = audit_event_block(poset, (0, 2), 1)
        self.assertTrue(audit.height_compatible)
        self.assertFalse(audit.connected)
        self.assertFalse(audit.order_convex)
        self.assertEqual(audit.missing_order_intermediates, (1,))

    def test_connected_block_can_fail_order_convexity(self):
        # Abstract diamond poset: omitting the other middle class makes a
        # connected proposed fiber whose collapse would introduce a cycle.
        order = ((0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 3),
                 (2, 2), (2, 3), (3, 3))
        poset = FiniteReebPoset(
            classes=((0,), (1,), (2,), (3,)), heights=(0, 1, 1, 2),
            class_of=(0, 1, 2, 3), order_pairs=order,
            cover_relations=((0, 1), (0, 2), (1, 3), (2, 3)),
            quasiorder_pairs=order, cover_graph_is_tree=False,
        )
        audit = audit_event_block(poset, (0, 1, 3), 1)
        self.assertTrue(audit.connected)
        self.assertTrue(audit.height_compatible)
        self.assertFalse(audit.order_convex)
        self.assertEqual(audit.missing_order_intermediates, (2,))

    def test_cycle_information_is_not_silently_lost(self):
        poset = discrete_reeb_poset((0, 2, 2, 0), ((0, 1), (0, 2), (1, 3), (2, 3)))
        audit = audit_event_block(poset, range(4), 1)
        self.assertTrue(audit.connected)
        self.assertTrue(audit.height_compatible)
        self.assertEqual(audit.internal_cycle_rank, 1)

    def test_exact_arithmetic_and_validation(self):
        n = 10**1000
        poset = discrete_reeb_poset((n, n+1), ((0, 1),))
        audit = audit_event_block(poset, (0, 1), Fraction(1, 2))
        self.assertEqual(audit.minimum_flattening_radius, Fraction(1, 2))
        self.assertEqual(audit.feasible_height_window, (Fraction(2*n+1, 2),)*2)
        for ids, epsilon in (((), 0), ((0, 0), 0), ((2,), 0), ((0,), -1), ((0,), float("nan"))):
            with self.assertRaises(ValueError):
                audit_event_block(poset, ids, epsilon)
