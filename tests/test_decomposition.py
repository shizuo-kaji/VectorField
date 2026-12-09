import numpy as np
import pytest

from vectorfield import Grid2D, VectorField2D, fft_helmholtz_hodge_decomposition


@pytest.mark.parametrize("ny,nx", [(15, 21), (16, 20)])
def test_fft_recovers_both_physical_potentials_and_mean(ny, nx):
    px, py = 5.0, 2.0
    grid = Grid2D(np.arange(nx) * px / nx, np.arange(ny) * py / ny, periods=(px, py))
    x, y = np.meshgrid(grid.x, grid.y)
    kx, ky = 2 * np.pi / px, 2 * np.pi / py
    p, h = kx * x + 2 * ky * y, 2 * kx * x - ky * y
    gradient = np.stack((kx * np.cos(p), 2 * ky * np.cos(p)), axis=-1)
    hamiltonian = np.stack((ky * np.sin(h), 2 * kx * np.sin(h)), axis=-1)
    field = VectorField2D(gradient + hamiltonian + [2.5, -0.75], grid=grid)

    result = fft_helmholtz_hodge_decomposition(field)
    assert result.gradient.grid is grid
    np.testing.assert_allclose(result.gradient.values, gradient, atol=1e-13)
    np.testing.assert_allclose(result.hamiltonian.values, hamiltonian, atol=1e-13)
    np.testing.assert_allclose(result.harmonic.u, 2.5, atol=1e-13)
    np.testing.assert_allclose(result.harmonic.v, -0.75, atol=1e-13)
    np.testing.assert_allclose(result.gradient_potential, np.sin(p), atol=1e-13)
    np.testing.assert_allclose(result.hamiltonian_potential, np.cos(h), atol=1e-13)


def test_fft_derivative_nullspace_and_explicit_extension():
    y, x = np.indices((6, 8))
    values = np.stack(((-1.0) ** x, (-1.0) ** (x + y)), axis=-1)
    with pytest.raises(ValueError, match="periodic"):
        fft_helmholtz_hodge_decomposition(values)
    result = fft_helmholtz_hodge_decomposition(values, periodic_extension=True)
    assert result.harmonic.grid.periods == (8, 6)
    np.testing.assert_allclose(result.harmonic.values, values)
    np.testing.assert_allclose(result.gradient.values, 0, atol=1e-14)
    np.testing.assert_allclose(result.hamiltonian.values, 0, atol=1e-14)


def test_fft_rejects_an_irregular_periodic_seam():
    grid = Grid2D([2, 3, 4], [0, 1, 2], periods=(5, 3))
    with pytest.raises(ValueError, match="uniform"):
        fft_helmholtz_hodge_decomposition(VectorField2D(np.zeros((3, 3, 2)), grid=grid))
