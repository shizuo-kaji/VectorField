"""Exact geometric and rooted COT checks for the tilted-quartic disk."""

import unittest
from fractions import Fraction

from vectorfield.topology.examples.mixed_disk import mixed_disk_example


class MixedDiskExampleTests(unittest.TestCase):
    def test_critical_points_and_types(self):
        example = mixed_disk_example()
        self.assertEqual(example.orbit.heights, (-17, Fraction(57, 4), 15, 16))
        for x, height in zip((-3, 2, 1), example.orbit.heights):
            self.assertEqual(example.hamiltonian(x, 0), height)
            self.assertEqual(example.vector_field(x, 0), (0, 0))
        step = Fraction(1, 8)
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            self.assertGreater(example.hamiltonian(-3 + dx, dy), -17)
            self.assertLess(example.hamiltonian(1 + dx, dy), 15)
        for sign in (-1, 1):
            self.assertGreater(example.hamiltonian(2 + sign * step, 0), Fraction(57, 4))
            self.assertLess(example.hamiltonian(2, sign * step), Fraction(57, 4))

    def test_field_directions_and_time_reversal(self):
        forward, reverse = mixed_disk_example(), mixed_disk_example(orientation=-1)
        for x, sign in ((Fraction(-23, 8), -1), (Fraction(9, 8), 1)):
            self.assertGreater(sign * forward.vector_field(x, 0)[1], 0)
        point = (Fraction(2, 3), Fraction(3, 4))
        u, v = forward.vector_field(*point)
        self.assertEqual(reverse.vector_field(*point), (-u, -v))
        self.assertEqual(forward.orbit.fibers, reverse.orbit.fibers)

    def test_nested_separatrices_and_attachment(self):
        example = mixed_disk_example()
        for x in (-5, -2, 0, 1, 2, 3):
            self.assertEqual(4 * example.hamiltonian(x, 0) - 57,
                             (x - 2) ** 2 * (x * x + 4 * x - 2))
        fiber, = example.orbit.fibers
        walk_at = {d: walk for walk in fiber.ribbon.boundary_cycles() for d in walk}
        bands = {example.orbit.edges[a.band]: walk_at[a.boundary_dart]
                 for a in fiber.attachments}
        self.assertEqual(bands, {(0, 1): (0, 2), (1, 2): (1,), (1, 3): (3,)})

    def test_each_cut_of_the_same_disk(self):
        orbit = mixed_disk_example().orbit
        self.assertEqual(orbit.decode_cut_word(0),
                         "b_empty(sigma_-,b++{beta_+{},sigma_+})")
        self.assertEqual(orbit.decode_cut_word(1),
                         "b_empty(b-+(sigma_-,beta_+{}),sigma_+)")
        self.assertEqual(orbit.decode_cut_word(2),
                         "b_empty(b-+(sigma_-,sigma_+),beta_+{})")
        self.assertEqual(orbit.decode_boundary_cut_word(), orbit.decode_cut_word(2))

    def test_each_cut_in_reversed_time(self):
        orbit = mixed_disk_example(orientation=-1).orbit
        self.assertEqual(orbit.decode_cut_word(0),
                         "b_empty(b--{beta_-{},sigma_-},sigma_+)")
        self.assertEqual(orbit.decode_cut_word(1),
                         "b_empty(sigma_-,b+-(sigma_+,beta_-{}))")
        self.assertEqual(orbit.decode_boundary_cut_word(),
                         "b_empty(beta_-{},b+-(sigma_+,sigma_-))")
        self.assertEqual(orbit.decode_boundary_cut_word(), orbit.decode_cut_word(2))
