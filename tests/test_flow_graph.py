import numpy as np
import pytest

from vectorfield import Grid2D, VectorField2D, projected_flow_graph


def test_physical_projection_and_periodic_seam():
    grid = Grid2D([0, 1, 3], [2, 5], periods=(5, None))
    field = VectorField2D(np.full(grid.shape, 2.0), np.zeros(grid.shape), grid=grid)
    result = projected_flow_graph(field)
    np.testing.assert_allclose(result.rates.toarray()[:3, :3], [[0, 2, 0], [0, 0, 1], [1, 0, 0]])
    assert result.cyclic.all()
    assert sorted(result.sizes) == [3, 3]
    thresholded = projected_flow_graph(field, min_rate=1)
    assert thresholded.rates.nnz == 2
    assert not thresholded.cyclic.any()


def test_cropped_uniform_and_rotating_fields():
    grid = Grid2D([-1, 0, 1], [-1, 0, 1])
    x, y = np.meshgrid(grid.x, grid.y)
    uniform = VectorField2D(np.ones_like(x), np.zeros_like(y), grid=grid)
    graph = projected_flow_graph(uniform, adjacency="eight", min_alignment=0.9)
    assert graph.rates.nnz == 6 and not graph.cyclic.any()
    spin = projected_flow_graph(VectorField2D(-y, x, grid=grid))
    assert sorted(spin.sizes) == [1, 8]
    assert not spin.cyclic[1, 1]


@pytest.mark.parametrize("kw", [{"adjacency": "six"}, {"min_rate": -1}, {"min_alignment": np.nan}])
def test_invalid_options(kw):
    with pytest.raises(ValueError):
        projected_flow_graph(VectorField2D([[1, 1]] * 2, [[0, 0]] * 2), **kw)


def test_perpendicular_velocity_does_not_create_a_diagonal_cycle():
    grid = Grid2D([0, 3], [0, 4])
    graph = projected_flow_graph(
        VectorField2D([[-4, 0], [0, 4]], [[3, 0], [0, -3]], grid=grid), adjacency="eight"
    )
    assert graph.rates[0, 3] == graph.rates[3, 0] == 0
    assert not graph.cyclic.any()
