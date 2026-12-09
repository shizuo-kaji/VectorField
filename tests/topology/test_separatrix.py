"""Connections inferred from nodal velocities with known separatrices."""

import math
import unittest

from vectorfield.topology.domain import RectilinearMesh, linspace
from vectorfield.topology.examples.ribbon import doublewell_example, triplewell_example
from vectorfield.topology.separatrix import extract_saddle_connections
from vectorfield.topology.velocity_grid import VelocityGrid


def sampled(mesh, function):
    velocities = [function(x, y) for x, y in mesh.vertices]
    return VelocityGrid(mesh, *(tuple(part) for part in zip(*velocities)))


class SeparatrixTests(unittest.TestCase):
    def test_linear_saddle_four_rays_leave_crop_at_exact_edges(self):
        mesh = RectilinearMesh((-1, 0, 2), (-3, 0, 4))
        grid = sampled(mesh, lambda x, y: (x - .3, .7 - y))
        result = extract_saddle_connections(grid)
        self.assertEqual(len(result.branches), 4)
        self.assertFalse(result.connections)
        self.assertEqual({b.status for b in result.branches}, {"boundary"})
        ends = {(round(b.points[-1][0], 8), round(b.points[-1][1], 8)) for b in result.branches}
        self.assertEqual(ends, {(-1, .7), (2, .7), (.3, -3), (.3, 4)})

    def test_doublewell_pairs_two_distinct_homoclinic_lobes_at_any_speed_scale(self):
        mesh = RectilinearMesh(linspace(-2, 2, 41), linspace(-1.5, 1.5, 31))
        field = doublewell_example().vector_field
        for factor in (1e-8, -10.0):
            with self.subTest(factor=factor):
                grid = sampled(mesh, lambda x, y, factor=factor: tuple(factor*s for s in field(x, y)))
                result = extract_saddle_connections(grid)
                self.assertEqual([e.kind for e in result.connections], ["homoclinic"]*2)
                self.assertEqual({b.status for b in result.branches}, {"connected"})
                lobes = set()
                for edge in result.connections:
                    self.assertEqual(edge.points[0], edge.points[-1])
                    self.assertEqual(edge.winding, (0, 0))
                    farthest = max(edge.points, key=lambda p: abs(p[0]))
                    self.assertAlmostEqual(abs(farthest[0]), math.sqrt(2), delta=.02)
                    lobes.add(farthest[0] > 0)
                self.assertEqual(lobes, {False, True})

    def test_triplewell_keeps_both_directed_heteroclinics(self):
        mesh = RectilinearMesh(linspace(-2.3, 2.3, 47), linspace(-1.5, 1.5, 31))
        result = extract_saddle_connections(sampled(mesh, triplewell_example().vector_field))
        loops = [e for e in result.connections if e.kind == "homoclinic"]
        links = [e for e in result.connections if e.kind == "heteroclinic"]
        self.assertEqual((len(loops), len(links)), (2, 2))
        self.assertEqual((links[0].source, links[0].target), (links[1].target, links[1].source))
        for edge in links:
            mid = min(edge.points, key=lambda p: abs(p[0]))
            direction = edge.points[-1][0] - edge.points[0][0]
            self.assertGreater(direction * mid[1], 0)
        self.assertEqual(len(result.branches), 8)

    def test_nearby_manifolds_do_not_form_a_connection(self):
        mesh = RectilinearMesh(linspace(-1.5, 1.5, 31), linspace(-1, 1, 21))
        def velocity(epsilon):
            return sampled(mesh, lambda x, y: (1 - x*x, 2*x*y + epsilon))

        options = {"capture_radius": .08, "match_tolerance": 2e-5, "max_length": 8}
        true_edge = extract_saddle_connections(velocity(0), **options)
        self.assertEqual(len(true_edge.connections), 1)
        broken = extract_saddle_connections(velocity(.00015), **options)
        self.assertEqual(broken.connections, ())
        # Both curves approach the opposite saddle within the capture disk;
        # matching the actual forward and backward paths detects the offset.
        self.assertTrue(any(b.reason == "path_mismatch" for b in broken.branches))

    def test_periodic_pendulum_retains_lift_and_signed_winding(self):
        mesh = RectilinearMesh(linspace(0, 2*math.pi, 32, endpoint=False),
                               linspace(-3, 3, 33), (True, False), (2*math.pi, None))
        def pendulum(x, y):
            return y, 0.0 if x in (0, math.pi) else -math.sin(x)

        result = extract_saddle_connections(sampled(mesh, pendulum))
        report = result.to_dict()
        self.assertEqual(report["domain"]["shape"], (33, 32))
        self.assertEqual(report["domain"]["bounds"], ((0, 2*math.pi), (-3, 3)))
        self.assertEqual(report["domain"]["periods"], (2*math.pi, None))
        self.assertEqual(report["domain"]["boundary_semantics"], "cropped")
        self.assertEqual({e.winding for e in result.connections}, {(-1, 0), (1, 0)})
        for edge in result.connections:
            self.assertEqual(edge.kind, "homoclinic")
            self.assertAlmostEqual(edge.points[-1][0] - edge.points[0][0],
                                   edge.winding[0] * 2*math.pi)

    def test_no_flux_wall_and_corner_separatrices_include_interior_crossing(self):
        mesh = RectilinearMesh(linspace(0, math.pi, 33), linspace(0, math.pi, 17),
                               boundary_semantics="no_flux")

        def exact_zero(v):
            return 0.0 if abs(v) < 1e-14 else v

        def cellular(x, y):
            return (exact_zero(math.sin(2*x)) * exact_zero(math.cos(y)),
                    -2 * exact_zero(math.cos(2*x)) * exact_zero(math.sin(y)))

        result = extract_saddle_connections(sampled(mesh, cellular))
        corners_and_wall = [p for p in result.equilibria if p.kind == "boundary_saddle"]
        self.assertEqual(len(corners_and_wall), 6)
        self.assertEqual(len(result.connections), 7)
        crossing = [(edge.points[0], edge.points[-1]) for edge in result.connections
                    if edge.points[0][0] == edge.points[-1][0] == math.pi / 2]
        self.assertEqual(crossing, [((math.pi / 2, 0.0), (math.pi / 2, math.pi))])
        self.assertEqual({b.status for b in result.branches}, {"connected"})

    def test_limits_report_unresolved_and_options_are_validated(self):
        mesh = RectilinearMesh((-1, 0, 1), (-1, 0, 1))
        grid = sampled(mesh, lambda x, y: (x, -y))
        result = extract_saddle_connections(grid, max_steps=1)
        self.assertEqual([b.reason for b in result.branches], ["step_limit"] * 4)
        for option in ({"step": 0}, {"max_length": float("nan")}, {"capture_radius": -1},
                       {"match_tolerance": False}, {"max_steps": 1.1}, {"max_steps": 0}):
            with self.subTest(option=option), self.assertRaises(ValueError):
                extract_saddle_connections(grid, **option)

    def test_length_budget_includes_last_segment_from_capture_to_saddle(self):
        mesh = RectilinearMesh(linspace(-1.5, 1.5, 31), linspace(-1, 1, 21))
        grid = sampled(mesh, lambda x, y: (1 - x*x, 2*x*y))
        result = extract_saddle_connections(grid, capture_radius=.1, max_length=1.98)
        self.assertFalse(result.connections)
        approaches = [b for b in result.branches if b.target is not None]
        self.assertEqual(len(approaches), 2)
        self.assertEqual({b.reason for b in approaches}, {"length_limit"})
