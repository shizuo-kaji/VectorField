import numpy as np
import pytest
from matplotlib import pyplot as plt
from scipy.interpolate import RegularGridInterpolator

from vectorfield import Grid2D, VectorField2D, line_integral_convolution, plot_lic


def test_constant_flow_is_three_sample_box_filter_at_physical_spacing():
    grid = Grid2D([2, 3, 4, 5], [-10, -8, -6])
    texture = np.arange(12.0).reshape(grid.shape)
    field = VectorField2D(np.zeros(grid.shape), np.ones(grid.shape), grid=grid)
    actual = line_integral_convolution(field, steps=1, step_size=2, noise=texture)
    np.testing.assert_allclose(
        actual,
        np.stack(
            (
                (texture[0] + texture[1]) / 2,
                texture.mean(axis=0),
                (texture[1] + texture[2]) / 2,
            )
        ),
    )


def test_lic_follows_nonuniform_wrapped_midpoint_paths_and_stops_at_crop():
    grid = Grid2D([11, 11.25, 12.5, 14], [3, 3.3, 4.2, 5], periods=(4, None))
    xx, yy = np.meshgrid(grid.x, grid.y)
    u, v = yy - 3.9, np.cos(2 * np.pi * (xx - 11) / 4)
    field = VectorField2D(u, v, grid=grid)
    texture = np.random.default_rng(8).normal(size=grid.shape)
    actual = line_integral_convolution(field, steps=5, step_size=0.32, noise=texture)
    reverse = line_integral_convolution(
        VectorField2D(-u, -v, grid=grid), steps=5, step_size=0.32, noise=texture
    )
    np.testing.assert_allclose(actual, reverse, atol=1e-14)

    values = np.dstack((u, v, texture))
    query = RegularGridInterpolator(
        (grid.y.copy(), np.r_[grid.x, 15]), np.concatenate((values, values[:, :1]), axis=1)
    )

    def sample(p):
        return query([[p[1], 11 + (p[0] - 11) % 4]])[0]

    for j, y in enumerate(grid.y):
        for i, x in enumerate(grid.x):
            samples = [texture[j, i]]
            for h in [-0.32, 0.32]:
                point = np.array([x, y])
                for _ in range(5):
                    a = sample(point)[:2]
                    if np.linalg.norm(a) == 0:
                        break
                    middle = point + h / 2 * a / np.linalg.norm(a)
                    if not grid.y[0] <= middle[1] <= grid.y[-1]:
                        break
                    b = sample(middle)[:2]
                    if np.linalg.norm(b) == 0:
                        break
                    point = point + h * b / np.linalg.norm(b)
                    if not grid.y[0] <= point[1] <= grid.y[-1]:
                        break
                    samples.append(sample(point)[2])
            assert actual[j, i] == pytest.approx(np.mean(samples), abs=1e-13)


def test_zero_velocity_keeps_texture_and_seed_controls_white_noise():
    field = VectorField2D(np.zeros((3, 4, 2)))
    rng = np.random.default_rng(17)
    expected = rng.random(field.shape)
    np.testing.assert_array_equal(line_integral_convolution(field, seed=17), expected)
    np.testing.assert_array_equal(
        line_integral_convolution(field, steps=0, noise=expected), expected
    )
    for options in ({"noise": [0, 1]}, {"steps": -1}, {"step_size": 0}):
        with pytest.raises(ValueError):
            line_integral_convolution(field, **options)


def test_plot_lic_uses_actual_coordinate_limits():
    grid = Grid2D([10, 11, 14], [0.5, 0.75, 1])
    field = VectorField2D(np.ones((*grid.shape, 2)), grid=grid)
    fig, ax = plt.subplots()
    assert plot_lic(field, ax=ax, steps=1) is ax
    fig.canvas.draw()
    np.testing.assert_array_equal(ax.get_xlim(), [10, 14])
    np.testing.assert_array_equal(ax.get_ylim(), [0.5, 1])
    assert len(fig.axes) == 1
    plt.close(fig)
