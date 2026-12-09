"""Checks of periodic component merges with hand-derived and threshold oracles."""

import unittest

import numpy as np

from vectorfield.topology.features.periodic import periodic_records


def tuples(records):
    return sorted(map(tuple, records))


def component_count(field, threshold):
    """Independent flood fill in 2-D index coordinates."""
    rows, columns = field.shape
    remaining = set(map(tuple, np.argwhere(field <= threshold)))
    count = 0
    while remaining:
        count += 1
        frontier = [remaining.pop()]
        while frontier:
            i, j = frontier.pop()
            for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                point = (int((i + di) % rows), int((j + dj) % columns))
                if point in remaining:
                    remaining.remove(point)
                    frontier.append(point)
    return count


class PeriodicRecordsTests(unittest.TestCase):
    def test_both_seams_join_before_the_barrier_height(self):
        # The four corners form one low plateau only when both axes wrap.
        a = np.full((4, 5), 8)
        a[0, 0] = a[-1, 0] = a[0, -1] = a[-1, -1] = 0
        out = periodic_records(a)
        self.assertEqual(tuples(out.pairs), [])
        self.assertEqual(out.essential_birth, 0)

    def test_multifurcation_reports_the_oldest_premerge_parent_in_every_row(self):
        # The three disconnected vertical strips, born separately at 0, 1,
        # and 2, merge at exactly 3 even though the barrier strips are disjoint.
        a = np.tile([0, 3, 2, 3, 1, 3], (3, 1))
        out = periodic_records(a)
        self.assertEqual(tuples(out.pairs), [(1, 3), (2, 3)])
        self.assertEqual(tuples(out.triples), [(1, 3, 0), (2, 3, 0)])
        self.assertEqual(out.n_multifurcations, 1)

    def test_diagonal_sites_have_no_edge_and_equal_births_stay_symmetric(self):
        a = np.full((4, 4), 2)
        a[0, 0] = a[1, 1] = -1
        self.assertEqual(tuples(periodic_records(a).triples), [(-1, 2, -1)])

    def test_cyclic_shifts_rotations_and_direct_sublevel_counts(self):
        a = np.array([[0, 4, 1, 4, 0], [3, 2, 4, 2, 4], [4, 1, 4, 0, 4], [2, 4, 3, 4, 1]])
        base = periodic_records(a)
        for field in (np.roll(a, (2, 3), axis=(0, 1)), np.rot90(a), a.T, np.asfortranarray(a)):
            out = periodic_records(field)
            self.assertEqual(tuples(out.triples), tuples(base.triples))
            self.assertEqual(out.essential_birth, base.essential_birth)
        for h in (-1, 0, 0.5, 1, 2, 3, 4, 5):
            count = int(base.essential_birth <= h) + sum(b <= h < d for b, d in base.pairs)
            self.assertEqual(count, component_count(a, h))

    def test_equal_finite_pairs_can_retain_different_attachment_births(self):
        a = np.tile([0, 5, 1, 9, 2, 6, 3, 10], (3, 1))
        b = np.tile([1, 5, 0, 6, 3, 9, 2, 10], (3, 1))
        left, right = periodic_records(a), periodic_records(b)
        self.assertEqual(tuples(left.pairs), [(1, 5), (2, 9), (3, 6)])
        self.assertEqual(tuples(left.pairs), tuples(right.pairs))
        self.assertIn((3, 6, 2), tuples(left.triples))
        self.assertIn((3, 6, 0), tuples(right.triples))

    def test_small_periods_and_input_validation(self):
        for a in (np.array([[5]]), np.array([[1, 2]]), np.array([[0], [3], [1], [3]])):
            out = periodic_records(a)
            for h in np.unique(a):
                count = int(out.essential_birth <= h) + sum(b <= h < d for b, d in out.pairs)
                self.assertEqual(count, component_count(a, h))
        for a in ([1, 2], np.empty((0, 2)), [[float("nan")]], [[float("inf")]], [[1j]]):
            with self.subTest(array=a), self.assertRaises(ValueError):
                periodic_records(a)


if __name__ == "__main__":
    unittest.main()
