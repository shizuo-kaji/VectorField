import numpy as np
import pytest
from scipy.integrate import dblquad

from vectorfield import Grid2D, VectorField2D
from vectorfield.decomposition import natural_helmholtz_hodge_decomposition as decompose


def test_harmonic_affine_flow_passes_through_the_open_boundary():
    grid = Grid2D(np.arange(7) * 0.25, np.arange(5) * 2.0)
    x, y = np.meshgrid(grid.x, grid.y)
    field = VectorField2D(2 * x + y + 3, x - 2 * y - 5, grid=grid)
    result = decompose(field)
    for component in (result.gradient, result.hamiltonian, result.harmonic):
        assert component.grid is grid
    np.testing.assert_array_equal(result.harmonic.values, field.values)
    np.testing.assert_array_equal(result.gradient.values, 0)
    np.testing.assert_array_equal(result.hamiltonian.values, 0)


def test_one_cell_corner_velocities_from_net_source_and_circulation():
    x, y = np.meshgrid([0, 1], [0, 1])
    result = decompose(np.stack((x, x), axis=-1))
    # Integral of x/(2*pi*r²) over [0,1]², finite at its corner.
    corner = (np.pi / 4 + np.log(2) / 2) / (2 * np.pi)
    np.testing.assert_allclose(result.gradient.u, (2 * x - 1) * corner)
    np.testing.assert_allclose(result.gradient.v, (2 * y - 1) * corner)
    np.testing.assert_allclose(result.hamiltonian.u, -result.gradient.v)
    np.testing.assert_allclose(result.hamiltonian.v, result.gradient.u)
    np.testing.assert_allclose(result.gradient_potential, 0, atol=1e-16)
    np.testing.assert_allclose(result.hamiltonian_potential, 0, atol=1e-16)


@pytest.mark.parametrize(("width", "height"), [(1e-7, 2.0), (1e80, 2e80), (1e-80, 2e-80)])
def test_rectangular_cell_respects_physical_scale_and_aspect_ratio(width, height):
    grid = Grid2D([0, width], [0, height])
    # The divergence is 1/width. In units of width the integral then
    # depends only on the aspect ratio.
    ratio = height / width
    field = VectorField2D([[0, 1], [0, 1]], np.zeros((2, 2)), grid=grid)
    expected = (
        0.5 * ratio * np.log1p(1 / ratio**2) + np.arctan(ratio),
        0.5 * np.log1p(ratio**2) + ratio * np.arctan(1 / ratio),
    )
    np.testing.assert_allclose(
        decompose(field).gradient.values[-1, -1], np.array(expected) / (2 * np.pi), rtol=1e-11
    )


def test_edge_source_has_free_space_influence_at_the_opposite_edge():
    grid = Grid2D(np.linspace(-2, 2, 6), np.linspace(3, 5, 4))
    # Only the rightmost cell column has divergence, uniform and equal to 1.
    u = np.zeros(grid.shape)
    u[:, -1] = grid.x[-1] - grid.x[-2]
    result = decompose(VectorField2D(u, np.zeros_like(u), grid=grid))

    def integrate(kernel, x, y):
        return dblquad(
            lambda t, s: kernel(x - s, y - t) / (2 * np.pi),
            grid.x[-2],
            grid.x[-1],
            grid.y[0],
            grid.y[-1],
        )[0]

    pos = (grid.x[0], grid.y[1])
    np.testing.assert_allclose(
        result.gradient.u[1, 0], integrate(lambda a, b: a / (a * a + b * b), *pos)
    )
    np.testing.assert_allclose(
        result.gradient.v[1, 0], integrate(lambda a, b: b / (a * a + b * b), *pos)
    )

    def log_radius(a, b):
        return np.log(np.hypot(a, b))

    expected = integrate(log_radius, *pos) - integrate(log_radius, grid.x[2], grid.y[0])
    np.testing.assert_allclose(
        result.gradient_potential[1, 0] - result.gradient_potential[0, 2], expected
    )


def test_refinement_recovers_known_open_boundary_potentials_and_velocities():
    errors = []
    for n in (12, 24, 48):
        grid = Grid2D(np.linspace(-1, 3, n + 1), np.linspace(1, 4, 4 * n // 3 + 1))
        x, y = np.meshgrid((grid.x - 1) / 2, (grid.y - 2.5) / 1.5)
        # Both potentials and their first derivatives vanish on all four
        # edges. Extending them by zero introduces no exterior sources.
        a, b = 1 - x**2, 1 - y**2
        phi = a**4 * b**4
        phi_x = -4 * x * a**3 * b**4
        phi_y = -8 * y * a**4 * b**3 / 1.5
        h = (x + 0.3 * y) * phi
        h_x = (x + 0.3 * y) * phi_x + 0.5 * phi
        h_y = (x + 0.3 * y) * phi_y + 0.2 * phi
        gradient = np.stack((phi_x, phi_y), axis=-1)
        hamiltonian = np.stack((h_y, -h_x), axis=-1)
        drift = [1.25, -0.5]
        field = VectorField2D(gradient + hamiltonian + drift, grid=grid)
        result = decompose(field)
        np.testing.assert_allclose(
            result.gradient.values + result.hamiltonian.values + result.harmonic.values,
            field.values,
            atol=1e-14,
        )
        errors.append(
            [
                np.sqrt(np.mean(delta**2))
                for delta in (
                    result.gradient.values - gradient,
                    result.hamiltonian.values - hamiltonian,
                    result.gradient_potential - (phi - phi.mean()),
                    result.hamiltonian_potential - (h - h.mean()),
                    result.harmonic.values - drift,
                )
            ]
        )
    errors = np.asarray(errors)
    assert np.all(errors[1:] < 0.36 * errors[:-1]), errors
    assert np.max(errors[-1]) < 0.004


@pytest.mark.parametrize(
    "grid",
    [
        Grid2D([0, 1, 2], [0, 1, 2], boundary="no_flux"),
        Grid2D([0, 1, 2], [0, 1, 2], periods=(3, None)),
        Grid2D([0, 1, 2], [0, 1, 2], periods=(3, 3)),
        Grid2D([0, 1, 3], [0, 1, 2]),
    ],
)
def test_requires_uniform_cropped_nonperiodic_rectangle(grid):
    with pytest.raises(ValueError, match="cropped|uniform"):
        decompose(VectorField2D(np.zeros((*grid.shape, 2)), grid=grid))
