import math
import unittest
from unittest.mock import patch

import numpy as np

from vectorfield.topology.domain import RectilinearMesh
from vectorfield.topology.velocity_grid import VelocityGrid, _divergence, _solenoidal


def sample(mesh, field):
    values = [field(x, y) for x, y in mesh.vertices]
    return VelocityGrid(mesh, tuple(p[0] for p in values), tuple(p[1] for p in values))


class VelocityGridTests(unittest.TestCase):
    def test_prepared_components_are_immutable_snapshots_of_strided_input(self):
        mesh = RectilinearMesh((0, 1), (0, 1))
        packed = np.array([[1., 0.], [2., 0.], [3., 0.], [4., 0.]])
        grid = VelocityGrid(mesh, packed[:, 0], iter(packed[:, 1]))
        packed[:] = 0
        self.assertEqual(grid.velocity(.5, .5), (2.5, 0.0))
        with self.assertRaises(ValueError):
            grid.u.setflags(write=True)

    def test_batched_scans_match_cellwise_reference_including_seams(self):
        rng = np.random.default_rng(2187)
        x, y = (0, .25, 2, 4, 6), (1, 1.75, 3.5, 4)
        u, v = rng.normal(size=(2, len(x) * len(y)))
        u[0], v[0] = -0.0, 0.0
        for xp, yp in ((False, False), (False, True), (True, False), (True, True)):
            mesh = RectilinearMesh(x, y, (xp, yp), (8 if xp else None, 5 if yp else None),
                                   "none" if xp and yp else "cropped")
            grid = VelocityGrid(mesh, u, v)
            candidates, solenoidal = [], True
            lo, hi = math.inf, -math.inf
            for cell_number, corners in enumerate(mesh.cells):
                j, i = divmod(cell_number, len(x) if xp else len(x) - 1)
                us, vs = (tuple(component[k] for k in corners) for component in (grid.u, grid.v))
                if min(us) <= 0 <= max(us) and min(vs) <= 0 <= max(vs):
                    candidates.append((i, j))
                bounds = _divergence(us, vs, grid._axes[0][i+1] - x[i], grid._axes[1][j+1] - y[j])
                lower, upper, error = bounds
                lo = min(lo, math.nextafter(lower - error, -math.inf))
                hi = max(hi, math.nextafter(upper + error, math.inf))
                solenoidal &= _solenoidal(bounds)
            with self.subTest(periodic=(xp, yp)):
                self.assertEqual(list(grid._candidate_cells()), candidates)
                self.assertEqual(grid.divergence_bounds, (lo, hi))
                self.assertEqual(grid.incompressible, solenoidal)
                fast = grid.equilibria()
                with patch.object(VelocityGrid, "_candidate_cells", return_value=candidates):
                    self.assertEqual(fast, VelocityGrid(mesh, u, v).equilibria())

    def test_zero_at_scan_block_boundary(self):
        n = 257
        axis = tuple(range(n))
        mesh = RectilinearMesh(axis, axis)
        x, y = np.meshgrid(axis, axis)
        grid = VelocityGrid(mesh, (x - 11).ravel(), (255 - y).ravel())
        point, = grid.equilibria()
        self.assertEqual((point.position, point.kind), ((11, 255), "saddle"))
        self.assertTrue(grid.incompressible)

    def test_nonuniform_interpolation_and_divergence_extrema(self):
        mesh = RectilinearMesh((-2, 0, 3), (-1, 1, 4))
        fun = lambda x, y: (2*x*y+3, x*y-y)
        field = sample(mesh, fun)
        for point in ((-.5, 2), (1.25, -.75), (3, 4)):
            for value, expected in zip(field.velocity(*point), fun(*point)):
                self.assertAlmostEqual(value, expected)
        lo, hi = field.divergence_bounds
        self.assertLessEqual(lo, -5)
        self.assertGreaterEqual(hi, 10)
        self.assertAlmostEqual(lo, -5)
        self.assertAlmostEqual(hi, 10)
        self.assertFalse(field.incompressible)
        with self.assertRaises(ValueError):
            field.velocity(-2.1, 0)

    def test_both_off_grid_zeros_in_one_cell_and_double_root(self):
        mesh = RectilinearMesh((0, 1), (0, 1))
        points = sample(mesh, lambda x, y: (x+y-1, x*y-3/16)).equilibria()
        self.assertEqual([(p.position, p.kind) for p in points],
                         [((.75, .25), "other"), ((.25, .75), "saddle")])
        saddle = points[1]
        for rays, sign in ((saddle.unstable, 1), (saddle.stable, -1)):
            self.assertEqual(len(rays), 2)
            for x, y in rays:
                u, v = x+y, .75*x+.25*y
                self.assertAlmostEqual(x*v-y*u, 0)
                self.assertGreater(sign*(x*u+y*v), 0)
                self.assertAlmostEqual(math.hypot(x, y), 1)
        point, = sample(mesh, lambda x, y: (x+y-1, x*y-.25)).equilibria()
        self.assertEqual((point.position, point.kind), ((.5, .5), "degenerate"))

    def test_irrational_roots_and_extreme_uniform_velocity_scales(self):
        mesh = RectilinearMesh((0, 1), (0, 1))
        for amplitude in (1e-170, 1, 1e170):
            with self.subTest(amplitude=amplitude):
                fun = lambda x, y, amplitude=amplitude: (amplitude*(x+y-1), amplitude*(x*y-.125))
                field = sample(mesh, fun)
                zeros = field.equilibria()
                self.assertEqual([p.kind for p in zeros], ["other", "saddle"])
                for point in zeros:
                    for v in field.velocity(*point.position):
                        self.assertLess(abs(v)/amplitude, 1e-14)

    def test_graded_grid_duffing_vertex_has_one_ray_in_each_correct_sector(self):
        mesh = RectilinearMesh((-2, -1, -.5, 0, .25, 1, 2), (-1, 0, 1))
        grid = sample(mesh, lambda x, y: (y, x*(1-x*x)))
        self.assertTrue(grid.incompressible)
        points = grid.equilibria()
        self.assertEqual([(p.position, p.kind, p.sign) for p in points],
                         [((-1,0), "center", "-"), ((0,0), "saddle", None), ((1,0), "center", "-")])
        saddle = points[1]
        for rays, time in ((saddle.unstable, 1), (saddle.stable, -1)):
            self.assertEqual(len(rays), 2)
            for x, y in rays:
                u, v = grid.velocity(x*.01, y*.01)
                self.assertAlmostEqual(x*v-y*u, 0)
                self.assertGreater(time * (x*u+y*v), 0)

    def test_periodic_seam_wrap_and_root_deduplication(self):
        mesh = RectilinearMesh((-1, 0, 1), (-1, 1), (True, False), (4, None))
        field = sample(mesh, lambda x, y: (y, {-1:0, 0:1, 1:-1}[x]))
        self.assertEqual(field.velocity(2, .25), (.25, -.5))
        self.assertEqual(field.velocity(10, .25), field.velocity(-2, .25))
        self.assertAlmostEqual(field.delta((2.9, .1), (-.9, .2))[0], .2)
        self.assertEqual([(p.position, p.kind) for p in field.equilibria()],
                         [((-1, 0), "saddle"), ((.5, 0), "center")])

    def test_cropped_zeros_no_flux_wall_saddles_and_validation(self):
        axis = (0, .25, .5, .75, 1)
        fun = lambda x, y: (x*(1-x), y*(1-y)*(.5-y))
        field = sample(RectilinearMesh(axis, axis, boundary_semantics="no_flux"), fun)
        saddle, = [p for p in field.equilibria() if p.position == (0, .5)]
        self.assertEqual(saddle.kind, "boundary_saddle")
        self.assertCountEqual(saddle.stable, ((0,-1), (0,1)))
        self.assertCountEqual(saddle.unstable, ((1,0),))
        cropped = sample(RectilinearMesh(axis, axis), fun)
        self.assertTrue(all(p.kind == "boundary" for p in cropped.equilibria()))
        with self.assertRaisesRegex(ValueError, "no_flux"):
            sample(field.mesh, lambda x,y: (1, 0))
        with self.assertRaisesRegex(ValueError, "finite"):
            sample(field.mesh, lambda x,y: (float("nan"), 0))

    def test_continua_and_disagreeing_interface_classifications(self):
        mesh = RectilinearMesh((-1, 0, 1), (-1, 1))
        for fun in (lambda x,y: (x+y, 2*(x+y)), lambda x,y: (x*y, x), lambda x,y: (0,0)):
            with self.subTest(fun=fun), self.assertRaisesRegex(ValueError, "nonisolated"):
                sample(mesh, fun).equilibria()
        point, = sample(mesh, lambda x, y: (abs(x), -y)).equilibria()
        self.assertEqual((point.position, point.kind), ((0, 0), "degenerate"))
        corners = sample(RectilinearMesh((0,1),(0,1)), lambda x,y: (x+y-2*x*y, 0)).equilibria()
        self.assertEqual([(p.position, p.kind) for p in corners],
                         [((0,0), "boundary"), ((1,1), "boundary")])
