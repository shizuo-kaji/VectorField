import numpy as np
import pytest

from vectorfield import (
    Grid2D,
    VectorField2D,
    divergence_curl,
    gradient_field,
    hamiltonian_field,
    integrate_field,
    integrate_interpolated,
)


def test_vector_field_from_potential_gradient_and_hamiltonian() -> None:
    x_grid, y_grid = np.meshgrid(np.arange(4.0), np.arange(3.0))
    potential = x_grid + 2.0 * y_grid

    gradient = VectorField2D.from_potential(potential, kind="gradient")
    hamiltonian = VectorField2D.from_potential(potential, kind="hamiltonian")

    assert gradient.shape == potential.shape
    assert np.allclose(gradient.x, 1.0)
    assert np.allclose(gradient.y, 2.0)
    assert np.allclose(hamiltonian.u, 2.0)
    assert np.allclose(hamiltonian.v, -1.0)


def test_potential_helper_functions_match_class_constructor() -> None:
    x_grid, y_grid = np.meshgrid(np.arange(4.0), np.arange(3.0))
    potential = x_grid + 2.0 * y_grid

    gradient = gradient_field(potential)
    hamiltonian = hamiltonian_field(potential)
    divergence, curl = divergence_curl(gradient)

    assert np.allclose(gradient.as_array(), VectorField2D.from_potential(potential).as_array())
    assert np.allclose(hamiltonian.u, 2.0)
    assert np.allclose(divergence, 0.0)
    assert np.allclose(curl, 0.0)


def test_vector_field_divergence_and_curl_for_linear_gradient_field() -> None:
    x_grid, y_grid = np.meshgrid(np.arange(5.0), np.arange(4.0))
    potential = x_grid + y_grid
    gradient = VectorField2D.from_potential(potential, kind="gradient")

    divergence, curl = gradient.divergence_curl()

    assert divergence.shape == potential.shape
    assert curl.shape == potential.shape
    assert np.allclose(divergence, 0.0)
    assert np.allclose(curl, 0.0)


def test_integrate_field_recovers_expected_cumulative_pattern() -> None:
    vector = VectorField2D(np.ones((3, 4)), np.zeros((3, 4)))

    integrated = integrate_field(vector)

    expected = np.tile(np.array([0.0, 1.0, 2.0, 3.0]), (3, 1))
    assert np.allclose(integrated, expected)


def test_integrate_interpolated_returns_finite_array_with_same_shape() -> None:
    x_grid, y_grid = np.meshgrid(np.linspace(-1.0, 1.0, 6), np.linspace(-1.0, 1.0, 5))
    potential = x_grid**2 + y_grid**2
    vector = VectorField2D.from_potential(potential, kind="gradient")

    integrated = integrate_interpolated(vector, oversampling=2)

    assert integrated.shape == potential.shape
    assert np.isfinite(integrated).all()


def test_vector_field_from_array_validates_shape() -> None:
    with pytest.raises(ValueError):
        VectorField2D.from_array(np.zeros((3, 4)))


def test_vector_field_from_potential_rejects_invalid_kind() -> None:
    with pytest.raises(ValueError):
        VectorField2D.from_potential(np.zeros((3, 4)), kind="invalid")


def test_bilinear_interpolation_on_physical_rectilinear_grid():
    grid = Grid2D([1, 1.5, 4, 5], [-3, 2, 3])
    xx, yy = np.meshgrid(grid.x, grid.y)
    field = VectorField2D(xx * yy, 2 * xx + yy, grid=grid)
    points = np.array([[[1, -3], [2, 1]], [[5, 3], [1.5, 0.25]]])
    expected = np.stack(
        (points[..., 0] * points[..., 1], 2 * points[..., 0] + points[..., 1]), axis=-1
    )
    np.testing.assert_allclose(field.evaluate(points), expected)
    np.testing.assert_allclose(field.evaluate([5, 3]), expected[-1, 0])
    assert field.evaluate(np.empty((0, 2))).shape == (0, 2)
    target = Grid2D([1, 2, 4], [0.25, 1])
    samples = field.sample_grid(target)
    tx, ty = np.meshgrid(target.x, target.y)
    np.testing.assert_allclose(samples.u, tx * ty)
    np.testing.assert_allclose(samples.v, 2 * tx + ty)
    assert samples.grid is target
    with pytest.raises(ValueError, match="outside"):
        field.evaluate([1.25, 3.1])
    with pytest.raises(ValueError, match="finite"):
        field.evaluate([np.nan, 0])


def test_periodic_interpolation_and_derivative_at_nonuniform_seam():
    grid = Grid2D([2, 2.5, 3], [0, 1], periods=(2, None))
    ones = np.ones(grid.shape)
    field = VectorField2D(grid.x * ones, 0 * ones, grid=grid)
    np.testing.assert_allclose(
        field.evaluate([[3.5, 0.1], [1.5, 0.8], [4, 1]]), [[2.5, 0], [2.5, 0], [2, 0]]
    )
    # Slopes on the internal intervals are 1, on the closing interval -1.
    divergence, curl = field.divergence_curl()
    np.testing.assert_allclose(divergence, [[1 / 3, 1, 1 / 3]] * 2)
    np.testing.assert_array_equal(curl, 0)
    with pytest.raises(ValueError, match="uniform"):
        _ = grid.spacing


def test_nonuniform_derivatives_and_potential_integration():
    grid = Grid2D([2, 3, 4.5], [-3, 1, 7, 8])
    xx, yy = np.meshgrid(grid.x, grid.y)
    field = VectorField2D(2 * xx + yy, xx + 4 * yy, grid=grid)
    divergence, curl = field.divergence_curl()
    np.testing.assert_allclose(divergence, 6)
    np.testing.assert_allclose(curl, 0, atol=1e-14)
    potential = xx**2 + xx * yy + 2 * yy**2
    recovered = gradient_field(potential, grid=grid)
    np.testing.assert_allclose(recovered.values, field.values)
    for integrator in (integrate_field, integrate_interpolated):
        np.testing.assert_allclose(integrator(field), potential - potential[0, 0])


def test_grid_and_field_own_read_only_validated_samples():
    x = np.array([3.0, 4.0, 5.0])
    raw = np.zeros((2, 3, 2))
    grid = Grid2D(x, [2, 5])
    field = VectorField2D.from_array(raw, grid=grid)
    x[:] = raw[:] = 8
    np.testing.assert_array_equal(field.grid.x, [3, 4, 5])
    np.testing.assert_array_equal(field.values, 0)
    assert field.grid.spacing == (3, 1)
    with pytest.raises(ValueError):
        field.values[0] = 1
    with pytest.raises(ValueError):
        field.grid.x[0] = 1
    with pytest.raises(ValueError, match="omit repeated endpoint"):
        Grid2D([0, 1, 2], [0, 1], periods=(2, None))
    with pytest.raises(ValueError, match="increasing"):
        Grid2D([0, 3, 2], [0, 1])
    with pytest.raises(ValueError, match="none"):
        Grid2D([0, 1], [0, 1], boundary="none")


def test_no_flux_checks_normal_component_on_walls():
    grid = Grid2D([0, 0.5, 1.5], [-1, 0, 1], boundary="no_flux")
    potential = np.array([[0, 0, 0], [0, 2, 0], [0, 0, 0]])
    tangent = hamiltonian_field(potential, grid=grid)
    np.testing.assert_array_equal(tangent.u[:, [0, -1]], 0)
    np.testing.assert_array_equal(tangent.v[[0, -1]], 0)
    with pytest.raises(ValueError, match="x wall"):
        VectorField2D(np.ones(grid.shape), np.zeros(grid.shape), grid=grid)
    cylinder = Grid2D([0, 1, 2, 3], [-1, 1], periods=(4, None), boundary="no_flux")
    # Alternating wall data have a vanishing centered nodal derivative but are
    # not constant on the continuous boundary.
    with pytest.raises(ValueError, match="constant Hamiltonian"):
        hamiltonian_field([[0, 1, 0, 1], [2, 2, 2, 2]], grid=cylinder)


@pytest.mark.parametrize("invalid", ["masked", "complex", "object-complex"])
def test_grid_snapshot_and_physical_queries_reject_lost_information(invalid):
    def bad(data):
        arr = np.asarray(data)
        if invalid == "masked":
            mask = np.zeros(arr.shape, dtype=bool)
            mask.flat[0] = True
            return np.ma.array(arr, mask=mask)
        result = arr.astype(complex)
        result.flat[0] += 1j
        if invalid == "object-complex":
            result = np.array([np.complex128(v) for v in result.flat], dtype=object).reshape(
                arr.shape
            )
        return result

    axis = [0, 1, 2]
    u = np.zeros((3, 3))
    field = VectorField2D(u, u)
    for build in (
        lambda: Grid2D(bad(axis), axis),
        lambda: Grid2D(axis, axis, periods=(bad(3), None)),
        lambda: VectorField2D(bad(u), u),
        lambda: VectorField2D.from_array(bad(field.values)),
        lambda: gradient_field(bad(u)),
        lambda: field.evaluate(bad([0, 1])),
    ):
        with pytest.raises(ValueError, match="masked|real"):
            build()


def test_unmasked_numpy_arrays_remain_usable_as_grid_and_snapshots():
    axis = np.ma.array([0, 1], mask=False)
    grid = Grid2D(axis, axis)
    raw = np.ma.array(np.ones((2, 2, 2)), mask=False)
    field = VectorField2D.from_array(raw, grid=grid)
    np.testing.assert_array_equal(field.evaluate(np.ma.array([0.5, 0], mask=False)), [1, 1])
    rows = [np.ma.array([0, 1], mask=[False, True]), np.array([1, 2])]
    with pytest.raises(ValueError, match="masked"):
        gradient_field(rows)
