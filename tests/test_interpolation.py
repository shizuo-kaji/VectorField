import numpy as np
import pytest

from vectorfield import Grid2D, RBFVectorFieldInterpolator


def test_rbf_interpolator_fit_and_evaluate_grid() -> None:
    sample_points = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )
    sample_vectors = np.tile(np.array([[1.0, -0.5]]), (4, 1))

    interpolator = RBFVectorFieldInterpolator.fit(
        sample_points,
        sample_vectors,
        grid_shape=(2, 2),
        neighbors=4,
        sigma=1.5,
    )

    evaluated = interpolator.evaluate(np.array([[0.5, 0.5]]))
    grid_x, grid_y = np.meshgrid(np.linspace(0.0, 1.0, 3), np.linspace(0.0, 1.0, 3))
    grid_field = interpolator.evaluate_grid(grid_x, grid_y)

    assert evaluated.shape == (1, 2)
    assert np.allclose(evaluated[0], [1.0, -0.5], atol=0.3)
    assert grid_field.shape == (3, 3)


def test_rbf_interpolator_rejects_bad_input_shapes() -> None:
    with pytest.raises(ValueError):
        RBFVectorFieldInterpolator.fit(np.zeros((3, 2)), np.zeros((3, 3)))


def test_rbf_interpolator_rejects_mismatched_grid_shapes() -> None:
    interpolator = RBFVectorFieldInterpolator.fit(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[1.0, 1.0], [1.0, 1.0]]),
        grid_shape=(2, 2),
    )

    with pytest.raises(ValueError):
        interpolator.evaluate_grid(np.zeros((2, 2)), np.zeros((3, 3)))


def test_rbf_sparse_fit_uses_ny_nx_center_order_and_preserves_query_shape():
    grid = Grid2D([2, 3, 4], [-3, 1])
    xx, yy = np.meshgrid(grid.x, grid.y)
    points = np.stack((xx, yy), axis=-1)
    vectors = 2 * points + np.array([3, -4])
    model = RBFVectorFieldInterpolator.fit(
        points.reshape(-1, 2), vectors.reshape(-1, 2), grid_shape=grid.shape, neighbors=1
    )
    np.testing.assert_allclose(model.centers, points.reshape(-1, 2))
    np.testing.assert_allclose(model.evaluate(points), vectors)
    np.testing.assert_allclose(model.evaluate([4, -3]), vectors[0, -1])
    assert model.evaluate(np.empty((0, 2))).shape == (0, 2)
    sampled = model.sample_grid(grid)
    np.testing.assert_allclose(sampled.values, vectors)
    np.testing.assert_allclose(model.evaluate_grid(grid.x, grid.y).values, vectors)
    assert sampled.grid is grid


@pytest.mark.parametrize(
    "options",
    [{"neighbors": 0}, {"sigma": 0}, {"grid_shape": (3, -1)}, {"domain": ((1, 0), (0, 1))}],
)
def test_rbf_rejects_invalid_parameters(options):
    with pytest.raises(ValueError):
        RBFVectorFieldInterpolator.fit([[0, 0], [1, 1]], [[1, 0], [1, 0]], **options)


@pytest.mark.parametrize("kind", ["masked", "complex"])
def test_rbf_rejects_complex_or_masked_coordinates_and_vectors(kind):
    points = np.array([[0.0, 0.0], [1.0, 1.0]])
    vectors = np.ma.array([[1.0, 0.0], [0.0, 1.0]], mask=False)
    model = RBFVectorFieldInterpolator.fit(points, vectors)
    bad = points.astype(complex) if kind == "complex" else np.ma.array(points, mask=True)
    for run in (
        lambda: RBFVectorFieldInterpolator.fit(bad, vectors),
        lambda: RBFVectorFieldInterpolator.fit(points, bad),
        lambda: RBFVectorFieldInterpolator.fit(points, vectors, domain=bad),
        lambda: model.evaluate(bad),
        lambda: model.evaluate_grid(bad, points),
    ):
        with pytest.raises(ValueError, match="masked|real"):
            run()
