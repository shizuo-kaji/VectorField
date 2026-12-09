"""A regular enclosure uses extremal values along the whole crop boundary."""

import unittest
from fractions import Fraction
from math import nextafter

from vectorfield.topology.domain import RectilinearMesh
from vectorfield.topology.enclosing_band import enclosing_band
from vectorfield.topology.planar_diagram import decode_planar_diagram
from vectorfield.topology.separatrix import extract_saddle_connections
from vectorfield.topology.separatrix_diagram import planar_diagram_from_connections
from vectorfield.topology.velocity_data import velocity_example, velocity_grid_from_dict
from vectorfield.topology.velocity_grid import VelocityGrid


class EnclosingBandTests(unittest.TestCase):
    def test_velocity_only_duffing_both_orientations(self):
        for reverse, rotation in ((False, "-"), (True, "+")):
            grid = velocity_grid_from_dict(velocity_example("duffing", reverse))
            traces = extract_saddle_connections(grid)
            band = enclosing_band(grid, traces.equilibria)
            direction = 1 if reverse else -1
            self.assertEqual(band.level, direction * Fraction(1383, 512))
            self.assertEqual(band.critical_extreme, direction * Fraction(201, 64))
            self.assertEqual(band.boundary_extreme, direction * Fraction(579, 256))
            self.assertEqual(band.kind, "superlevel" if reverse else "sublevel")
            word = decode_planar_diagram(planar_diagram_from_connections(grid, traces))
            self.assertEqual(word.word(abbreviated=True), f"b_empty{rotation}(b{rotation*2})")

    def test_nondiagonal_quadratic_with_unaligned_center(self):
        # H=(x^2+xy+y^2)/2. Choose a grid on which (0,0) is off all lines.
        mesh = RectilinearMesh((-2, -0.5, 1, 2), (-2, -1, 0.25, 2))
        grid = VelocityGrid(mesh, tuple(y+x/2 for x, y in mesh.vertices),
                            tuple(-x-y/2 for x, y in mesh.vertices))
        band = enclosing_band(grid, grid.equilibria())
        # H(-2,-2)=6 in the analytic gauge. Minimum rim value is 3/2,
        # at (±1,∓2) / (±2,∓1), including interior points of crop edges.
        self.assertEqual(band.critical_extreme, -6)
        self.assertEqual(band.boundary_extreme, Fraction(-9, 2))
        self.assertEqual(band.level, Fraction(-21, 4))

    def test_boundary_values_dip_below_saddle_between_edge_samples(self):
        # On the two horizontal walls, every vertex has H >= 25/32.
        # H drops to 9/32 between vertices at the well positions x=±2.
        # The saddle is at H=1/2 and both vertical walls have H >= 3/2.
        xs = (-4, -3, -1, 1, 3, 4)
        derivative = dict(zip(xs, (-2, -1, 1, -1, 1, 2)))
        mesh = RectilinearMesh(xs, (-1.25, 0, 1.25))
        grid = VelocityGrid(mesh, tuple(y for _, y in mesh.vertices),
                            tuple(-derivative[x] for x, _ in mesh.vertices))
        self.assertEqual([p.kind for p in grid.equilibria()], ["center", "saddle", "center"])
        with self.assertRaisesRegex(ValueError, "no regular-level gap"):
            enclosing_band(grid, grid.equilibria())

    def test_roundoff_solenoidal_does_not_force_exact_enclosure(self):
        mesh = RectilinearMesh((-2, -1, 1, 2), (-2, -1, 1, 2))
        sample = [y + x/2 for x, y in mesh.vertices]
        sample[0] = nextafter(sample[0], -4)
        grid = VelocityGrid(mesh, tuple(sample), tuple(-x - y/2 for x, y in mesh.vertices))
        self.assertTrue(grid.incompressible)
        traces = extract_saddle_connections(grid)
        with self.assertRaisesRegex(ValueError, "exact Hamiltonian"):
            planar_diagram_from_connections(grid, traces)
        root = planar_diagram_from_connections(grid, traces, domain="open_disk")
        self.assertEqual(decode_planar_diagram(root).word(abbreviated=True), "b_empty-")
