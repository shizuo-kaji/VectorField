import unittest
from collections import Counter

from vectorfield.topology.domain import RectilinearMesh, ScalarField, linspace
from vectorfield.topology.persistence import lower_star_h0


class DomainTests(unittest.TestCase):
    def test_rectangle_cylinder_torus_topology(self):
        for periodic, expected_euler, expected_boundary in (
            ((False, False), 1, 1), ((True, False), 0, 2),
            ((False, True), 0, 2), ((True, True), 0, 0),
        ):
            with self.subTest(periodic=periodic):
                mesh = RectilinearMesh((0, 1, 2), (0, 1, 2), periodic,
                    tuple(3 if p else None for p in periodic),
                    "none" if all(periodic) else "cropped")
                self.assertEqual(len(mesh.boundary_components), expected_boundary)
                axial = {tuple(sorted(edge)) for a, b, c, d in mesh.cells
                         for edge in ((a, b), (b, c), (c, d), (d, a))}
                self.assertEqual(mesh.axial_edges, tuple(sorted(axial)))
                diagonals = {tuple(sorted(edge)) for a, b, c, d in mesh.cells
                             for edge in ((a, c), (b, d))}
                self.assertEqual(mesh.eight_neighbor_edges, tuple(sorted(axial | diagonals)))
                boundary_edges = []
                for diagonal in ("main", "anti"):
                    triangles = mesh.pl_triangles(diagonal)
                    edges = mesh.pl_edges(diagonal)
                    self.assertEqual(len(mesh.vertices)-len(edges)+len(triangles),
                                     expected_euler)
                    directed = Counter(edge for a, b, c in triangles
                                       for edge in ((a, b), (b, c), (c, a)))
                    boundary = set()
                    for a, b in edges:
                        count = directed[a, b] + directed[b, a]
                        self.assertIn(count, (1, 2))
                        if count == 2:
                            self.assertEqual(directed[a, b], 1)
                            self.assertEqual(directed[b, a], 1)
                        else:
                            boundary.add((a, b))
                    boundary_edges.append(boundary)
                self.assertEqual(boundary_edges[0], boundary_edges[1])
                expected_components = {
                    (False, False): ((0, 1, 2, 3, 5, 6, 7, 8),),
                    (True, False): ((0, 1, 2), (6, 7, 8)),
                    (False, True): ((0, 3, 6), (2, 5, 8)),
                    (True, True): (),
                }
                self.assertEqual(mesh.boundary_components, expected_components[periodic])

    def test_square_models_are_explicit_and_legacy_is_main_pl(self):
        mesh = RectilinearMesh((0, 1), (0, 1))
        self.assertEqual(mesh.cells, ((0, 1, 3, 2),))
        self.assertEqual(mesh.axial_edges, ((0, 1), (0, 2), (1, 3), (2, 3)))
        self.assertEqual(len(mesh.eight_neighbor_edges), 6)
        self.assertEqual(len(mesh.pl_edges("main")), 5)
        self.assertEqual(len(mesh.pl_edges("anti")), 5)
        self.assertEqual(mesh.pl_triangles("main"), ((0, 1, 3), (0, 3, 2)))
        self.assertEqual(mesh.pl_triangles("anti"), ((0, 1, 2), (1, 3, 2)))
        self.assertEqual(set(mesh.pl_edges("main")) - set(mesh.axial_edges), {(0, 3)})
        self.assertEqual(set(mesh.pl_edges("anti")) - set(mesh.axial_edges), {(1, 2)})
        self.assertEqual(set(mesh.eight_neighbor_edges),
                         set(mesh.pl_edges("main")) | set(mesh.pl_edges("anti")))
        self.assertEqual(mesh.edges, mesh.pl_edges("main"))
        self.assertEqual(mesh.triangles, mesh.pl_triangles("main"))

    def test_periodic_grid_adjacency_has_seam_edges(self):
        mesh = RectilinearMesh((0, 1, 2), (0, 1, 2), (True, True), (3, 3), "none")
        self.assertEqual(len(mesh.cells), 9)
        self.assertEqual(len(mesh.axial_edges), 18)
        self.assertEqual(len(mesh.eight_neighbor_edges), 36)
        self.assertIn((0, 2), mesh.axial_edges)
        self.assertIn((0, 6), mesh.axial_edges)
        self.assertIn((8, 6, 0, 2), mesh.cells)

    def test_diagonal_choice_changes_checkerboard_h0(self):
        mesh = RectilinearMesh((0, 1), (0, 1))
        values = (0, 2, 2, 0)
        for edges, expected in (
            (mesh.axial_edges, ((0, 2),)),
            (mesh.eight_neighbor_edges, ()),
            (mesh.pl_edges("main"), ()),
            (mesh.pl_edges("anti"), ((0, 2),)),
        ):
            result = lower_star_h0(values, edges)
            self.assertEqual(tuple((pair.birth, pair.death) for pair in result.finite_pairs), expected)
            self.assertEqual(result.essential_births, (0,))

    def test_flat_plateau_has_no_arbitrary_merge_in_any_model(self):
        mesh = RectilinearMesh((0, 1), (0, 1))
        for edges in (mesh.axial_edges, mesh.eight_neighbor_edges,
                      mesh.pl_edges("main"), mesh.pl_edges("anti")):
            result = lower_star_h0((0, 0, 0, 0), edges)
            self.assertEqual(result.finite_pairs, ())
            self.assertEqual(result.merge_events, ())
            self.assertEqual(result.essential_births, (0,))

    def test_invalid_diagonal(self):
        mesh = RectilinearMesh((0, 1), (0, 1))
        for diagonal in ("", "both", "MAIN", None, 0):
            with self.subTest(diagonal=diagonal):
                with self.assertRaises(ValueError):
                    mesh.pl_triangles(diagonal)
                with self.assertRaises(ValueError):
                    mesh.pl_edges(diagonal)

    def test_no_flux_is_checked_per_boundary_component(self):
        mesh = RectilinearMesh((0, 1, 2), (0, 1, 2), boundary_semantics="no_flux")
        ScalarField(mesh, (0, 0, 0, 0, -1, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            ScalarField(mesh, tuple(range(9)))
        cylinder = RectilinearMesh((0, 1, 2), (0, 1, 2), (True, False),
                                   (3, None), "no_flux")
        ScalarField.sample(cylinder, lambda x, y: y)

    def test_invalid_periodic_endpoint(self):
        with self.assertRaises(ValueError):
            RectilinearMesh((0, 1, 2), (0, 1), (True, False), (2, None))
        with self.assertRaises(ValueError):
            RectilinearMesh((0, 1), (0, 1), (True, False), (2, None))

    def test_field_validation(self):
        mesh = RectilinearMesh((0, 1), (0, 1))
        with self.assertRaises(ValueError):
            ScalarField(mesh, (0, 1))
        with self.assertRaises(ValueError):
            ScalarField(mesh, (0, 1, 2, float("nan")))

    def test_linspace_periodic_sampling(self):
        self.assertEqual(linspace(0, 3, 3, endpoint=False), (0, 1, 2))
        self.assertEqual(linspace(-1, 1, 3), (-1, 0, 1))
