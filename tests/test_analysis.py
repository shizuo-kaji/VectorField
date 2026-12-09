from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest

from vectorfield import Grid2D, ScalarTopology, VectorField2D, VelocityTopology
from vectorfield.topology.band_connectivity import OpenInterval
from vectorfield.topology.domain import RectilinearMesh
from vectorfield.topology.persistence import lower_star_h0


def test_scalar_adjacency_preserves_plateaus_and_exact_heights():
    grid = Grid2D([4, 6], [-1, 3])
    values = [[0, 2], [2, 0]]
    axial = ScalarTopology(grid, adjacency="axial")
    assert [p.persistence for p in axial.persistence(values).finite_pairs] == [2]
    assert not ScalarTopology(grid, "eight").persistence(values).finite_pairs
    assert not ScalarTopology(grid, "pl-main").persistence(values).finite_pairs
    assert len(ScalarTopology(grid, "pl-anti").persistence(values).finite_pairs) == 1
    h = 2**60
    exact = [[h, h + 1], [Fraction(2 * h + 1, 2), h + 3]]
    assert set(axial.reeb_order(exact).heights) == set(exact[0] + exact[1])
    assert axial.bands(exact).query(OpenInterval(h, h + 1)).components == ((2,),)
    rows = list(np.arange(4, dtype=np.int64).reshape(2, 2))
    assert len(axial.reeb_order(rows).heights) == 4
    assert axial.bands(rows).values == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="observation"):
        axial.persistence(np.ma.array(values, mask=[[0, 1], [0, 0]]))
    with pytest.raises(ValueError, match="shape"):
        axial.persistence(np.ones(4))


def test_bilinear_snapshot_and_topology_model_agree_across_periodic_seam():
    grid = Grid2D([-1.0, 0.0, 2.0], [2.0, 5.0], periods=(5.0, None), boundary="no_flux")
    field = VectorField2D([[1, -2, 2], [3, 1, -1]], np.zeros(grid.shape), grid=grid)
    analysis = VelocityTopology(field)
    points = np.array([[3.0, 3.0], [-2.0, 4.0], [6.0, 5.0]])
    np.testing.assert_allclose(
        field.evaluate(points), [analysis.model.velocity(*p) for p in points]
    )
    assert analysis.model.mesh.boundary_semantics == "no_flux"
    assert (0, 2) in ScalarTopology(grid, "axial").edges


@pytest.mark.parametrize("adjacency", ["axial", "eight", "pl-main", "pl-anti"])
def test_h0_reuses_neighbors_across_frames(adjacency):
    grid = Grid2D([0, 1, 2], [-1, 0, 1], periods=(3, 3))
    edges = ScalarTopology(grid, adjacency).edges
    model = ScalarTopology(grid, adjacency)
    frames = np.random.default_rng(215).integers(0, 4, size=(3, *grid.shape))
    with patch.object(RectilinearMesh, "iter_edges", autospec=True,
                      side_effect=RectilinearMesh.iter_edges) as build:
        for frame in frames:
            assert model.persistence(frame) == lower_star_h0(frame.ravel(), edges)
    build.assert_called_once()


def test_velocity_to_cot_and_unresolved_traces_from_public_api():
    grid = Grid2D(np.linspace(-2, 2, 33), np.linspace(-1.5, 1.5, 33))
    x, y = np.meshgrid(grid.x, grid.y)
    analysis = VelocityTopology(VectorField2D(y, x - x**3, grid=grid))
    assert [eq.kind for eq in analysis.equilibria()] == ["center", "saddle", "center"]
    limited = analysis.connections(max_steps=1)
    assert all(branch.reason == "step_limit" for branch in limited.branches)
    assert len(analysis.connections().connections) == 2
    assert analysis.planar_cot().word(abbreviated=True) == "b_empty-(b--)"
    with pytest.raises(ValueError):
        analysis.planar_cot(max_steps=1)


def test_cached_connections_expose_immutable_metadata():
    grid = Grid2D([0, 1], [0, 1])
    analysis = VelocityTopology(VectorField2D(np.ones(grid.shape), np.zeros(grid.shape), grid=grid))
    result = analysis.connections()
    with pytest.raises(TypeError):
        result.parameters["step"] = 0.0
    with pytest.raises(TypeError):
        result.domain["bounds"] = ()
    export = result.to_dict()
    export["domain"].clear()
    export["parameters"].clear()
    assert analysis.connections().domain["bounds"] == ((0, 1), (0, 1))
    assert analysis.connections().parameters["step"] > 0
