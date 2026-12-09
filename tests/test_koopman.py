import numpy as np
from scipy.sparse import csr_matrix

from vectorfield import build_koopman_generator, build_koopman_generator_scharr


def test_build_koopman_generator_returns_expected_shape() -> None:
    vx = np.ones((4, 5))
    vy = np.ones((4, 5))

    generator = build_koopman_generator(vx, vy)

    assert isinstance(generator, csr_matrix)
    assert generator.shape == (20, 20)
    assert generator.nnz > 0


def test_build_koopman_generator_with_constraints_adds_rows() -> None:
    vx = np.ones((4, 5))
    vy = np.ones((4, 5))

    generator = build_koopman_generator(vx, vy, constraint_indices=[0, 3], constraint_weight=10.0)

    assert generator.shape == (22, 20)


def test_build_koopman_generator_scharr_returns_expected_shape() -> None:
    vx = np.ones((4, 4))
    vy = np.ones((4, 4))

    generator = build_koopman_generator_scharr(
        vx, vy, constraint_indices=[0], constraint_weight=5.0
    )

    assert isinstance(generator, csr_matrix)
    assert generator.shape == (17, 16)
    assert generator.nnz > 0


def test_both_generators_act_on_physical_coordinates_and_preserve_constants() -> None:
    from vectorfield import Grid2D, VectorField2D

    grid = Grid2D(np.arange(6) * 0.3 + 2, np.arange(4) * 1.7 - 3)
    x, y = np.meshgrid(grid.x, grid.y)
    velocity = VectorField2D(y - x, 2 * x + y, grid=grid)
    observable = 3 * x - 5 * y
    for build in (build_koopman_generator, build_koopman_generator_scharr):
        matrix = build(velocity, constraint_indices=[2, 5], constraint_weight=7)
        n = x.size
        np.testing.assert_allclose(matrix[:n] @ np.ones(n), 0, atol=1e-13)
        np.testing.assert_allclose(
            matrix[:n] @ observable.ravel(), (3 * velocity.u - 5 * velocity.v).ravel()
        )
        np.testing.assert_allclose(
            (matrix @ observable.ravel())[n:], 7 * observable.ravel()[[2, 5]]
        )


def test_koopman_matches_snapshot_derivative_on_irregular_cylinder() -> None:
    from vectorfield import Grid2D, VectorField2D

    for y_axis in ([-2, -1.75, 0, 3], [-2, 3]):
        grid = Grid2D([1, 1.5, 3.5, 4], y_axis, periods=(5, None))
        x, y = np.meshgrid(grid.x, grid.y)
        velocity = VectorField2D(y, x + 1, grid=grid)
        scalar = np.sin(x) + x * y + y**2
        grad = VectorField2D.from_potential(scalar, grid=grid)
        actual = build_koopman_generator(velocity) @ scalar.ravel()
        np.testing.assert_allclose(
            actual.reshape(grid.shape), velocity.u * grad.u + velocity.v * grad.v
        )
