import numpy as np
import pytest

from vectorfield import Grid2D, semidiscrete_transport
from vectorfield._transport_cost import integrated_squared_cost
from vectorfield.semidiscrete import _Source


@pytest.mark.parametrize("width", [2.0**-26, 2.0**-34])
def test_density_on_a_tiny_square_retains_its_variance(width):
    axis = [0, 1 - width, 1]
    grid = Grid2D(axis, axis)
    plan = semidiscrete_transport(grid, [[1 - width / 2, 1 - width / 2]], density=[[0, 0], [0, 1]])
    np.testing.assert_allclose(plan.squared_cost, width**2 / 6, rtol=1e-13, atol=0)


@pytest.mark.parametrize(("density", "expected"), [(None, 1 / 3), ([[2, 9], [0, 1]], 1 / 4)])
def test_triangle_integral_across_density_bins(density, expected):
    axis = np.array([0, 0.5, 1])
    source = _Source(axis, axis, density)
    cells = [
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
        np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    ]
    # Diagonal bins split at x=y, with mean cost 1/2; off-diagonal
    # bins send to their nearest corner, with mean cost 1/6.
    cost = integrated_squared_cost(source, cells, [[1, 0], [0, 1]])
    np.testing.assert_allclose(cost, expected, rtol=1e-14, atol=0)
