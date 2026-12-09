import numpy as np
import pytest

from vectorfield import Grid2D, VectorFieldSeries


def test_spatiotemporal_interpolation_matches_analytic_and_sampled_snapshot():
    grid = Grid2D([-2, 1, 4], [3, 4, 9, 10])
    x, y = np.meshgrid(grid.x, grid.y)
    times = [0.1, 0.5, 2]
    values = np.array([np.stack((t * x + y, x * y - t), axis=-1) for t in times])
    series = VectorFieldSeries(grid, times, values)
    query = np.array([[[-2, 3], [0.1, 6], [4, 9]], [[0, 3.5], [2.2, 9.9], [4, 10]]])
    x, y = query[..., 0], query[..., 1]
    for t in [0.1, 0.2, 0.5, 1.8, 2]:
        expected = np.stack((t * x + y, x * y - t), axis=-1)
        np.testing.assert_allclose(series.evaluate(t, query), expected)
        np.testing.assert_allclose(series.at(t).evaluate(query), expected)
        assert series.at(t).grid is grid
    for t in [-0.1, 2.1, np.nan]:
        with pytest.raises(ValueError, match="time"):
            series.at(t)
    with pytest.raises(ValueError, match="increasing"):
        VectorFieldSeries(grid, [0, 0, 2], values)
    with pytest.raises(ValueError, match="shape"):
        VectorFieldSeries(grid, [0, 2], values)


def test_single_frame_series_and_periodic_seam():
    grid = Grid2D([0, 1, 2], [-1, 1], periods=(3, None), boundary="no_flux")
    values = np.zeros((1, *grid.shape, 2))
    values[0, :, -1, 0] = 2
    series = VectorFieldSeries(grid, [3], values)
    np.testing.assert_allclose(series.evaluate(3, [-0.5, 1]), [1, 0])
    values[0, 0, 0, 1] = 1
    with pytest.raises(ValueError, match="y wall"):
        VectorFieldSeries(grid, [3], values)


@pytest.mark.parametrize(
    "transform", [lambda a: np.asarray(a, dtype=complex), lambda a: np.ma.array(a, mask=True)]
)
def test_series_rejects_complex_or_masked_data_and_queries(transform):
    grid = Grid2D([0, 1], [0, 1])
    times = np.array([0.0, 1.0])
    values = np.ones((2, 2, 2, 2))
    series = VectorFieldSeries(grid, times, np.ma.array(values, mask=False))
    for run in (
        lambda: VectorFieldSeries(grid, transform(times), values),
        lambda: VectorFieldSeries(grid, times, transform(values)),
        lambda: series.evaluate(transform(0.5), [0, 0]),
        lambda: series.evaluate(0.5, transform([0, 0])),
    ):
        with pytest.raises(ValueError, match="masked|real"):
            run()
