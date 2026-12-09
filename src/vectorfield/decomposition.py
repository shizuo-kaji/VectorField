"""Helmholtz–Hodge decompositions on uniform periodic and open rectangles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fftfreq, irfft2, next_fast_len, rfft2, rfftfreq

from .core import Array2D, Grid2D, VectorField2D, coerce_vector_field


@dataclass(slots=True)
class HelmholtzHodgeDecomposition:
    hamiltonian: VectorField2D
    gradient: VectorField2D
    harmonic: VectorField2D
    hamiltonian_potential: Array2D
    gradient_potential: Array2D


def _cell_sources(field, dx, dy):
    """Mean divergence and scalar curl of the bilinear velocity in each cell."""
    du_dx, dv_dx = np.diff(field.values, axis=1).transpose(2, 0, 1) / dx
    du_dy, dv_dy = np.diff(field.values, axis=0).transpose(2, 0, 1) / dy
    div = 0.5 * (du_dx[:-1] + du_dx[1:] + dv_dy[:, :-1] + dv_dy[:, 1:])
    curl = 0.5 * (dv_dx[:-1] + dv_dx[1:] - du_dy[:, :-1] - du_dy[:, 1:])
    return div, curl


def _green_quadrants(x, y):
    """First-quadrant rectangular cell integrals of G, G_x and G_y."""
    radius = np.hypot(x, y)
    log_r = np.log(radius, out=np.zeros_like(radius), where=radius > 0)
    angle_x, angle_y = np.arctan2(y, x), np.arctan2(x, y)

    def rectangles(primitive):
        return np.diff(np.diff(primitive, axis=1), axis=0) / (2 * np.pi)

    # Mixed primitive of log(r). All products have their limiting values at
    # the origin, so no arbitrary self-interaction cutoff is needed.
    primitive = x * y * (log_r - 1.5) + 0.5 * (x * x * angle_x + y * y * angle_y)
    potential = rectangles(primitive)

    def derivative(a, b, angle_a, angle_b, use_near_b):
        # Mixed primitive of a/r². At large b/a, subtract the single-variable
        # terms b log(b) and pi*a/2 before differencing to retain precision.
        near_a = rectangles(b * log_r + a * angle_a)
        ratio = np.divide(a, b, out=np.zeros_like(radius), where=(b > 0) & (a <= 2 * b))
        log_b = np.log(b, out=np.zeros_like(b), where=b > 0)
        log_ratio = np.where(a <= 2 * b, 0.5 * np.log1p(ratio * ratio), log_r - log_b)
        near_b = rectangles(b * log_ratio - a * angle_b)
        return np.where(use_near_b, near_b, near_a)

    x_mid = 0.5 * (x[:, :-1] + x[:, 1:])
    y_mid = 0.5 * (y[:-1] + y[1:])
    return (
        potential,
        derivative(x, y, angle_x, angle_y, x_mid <= y_mid),
        derivative(y, x, angle_y, angle_x, y_mid <= x_mid),
    )


def natural_helmholtz_hodge_decomposition(
    field: VectorField2D | np.ndarray,
) -> HelmholtzHodgeDecomposition:
    """Split a planar field using free-space potentials of its interior sources.

    The grid must be a uniform, nonperiodic rectangle with cropped boundaries.
    Cell-average divergence and scalar curl define piecewise constant sources,
    extended by zero outside the rectangle. The two-dimensional logarithmic
    Green function and its first derivatives are integrated over each cell.
    Both potentials have zero nodal mean. The remaining velocity is the
    harmonic residual, subject to the discretization error of the sources.
    """
    field = coerce_vector_field(field)
    grid = field.grid
    if grid.boundary != "cropped" or grid.periods != (None, None):
        raise ValueError("Natural HHD requires a nonperiodic grid with cropped boundaries.")
    dy, dx = grid.spacing
    ny, nx = grid.shape
    my, mx = ny - 1, nx - 1
    # Work on a scaled rectangle. Velocities are invariant to this change;
    # scalar potentials regain one power of physical length on return.
    length = max(dx * mx, dy * my)
    dx, dy = dx / length, dy / length
    div, curl = _cell_sources(field, dx, dy)
    fft_shape = (next_fast_len(2 * my, real=True), next_fast_len(2 * mx, real=True))
    div_hat, curl_hat = rfft2(div, s=fft_shape), rfft2(curl, s=fft_shape)
    green, green_x, green_y = _green_quadrants(
        dx * np.arange(nx)[None, :], dy * np.arange(ny)[:, None]
    )

    def kernel_spectrum(quadrant, derivative_axis=None):
        kernel = np.pad(quadrant, ((my, 0), (mx, 0)), mode="symmetric")
        if derivative_axis == "x":
            kernel[:, :mx] *= -1
        elif derivative_axis == "y":
            kernel[:my] *= -1
        return rfft2(kernel, s=fft_shape)

    def convolve(kernel_hat, source_hat):
        # Outside this window an FFT may wrap. All target-node lags in the
        # window occur exactly once with no wraparound into the rectangle.
        padded = irfft2(kernel_hat * source_hat, s=fft_shape)
        return padded[my - 1 : 2 * my, mx - 1 : 2 * mx].copy()

    spectrum = kernel_spectrum(green)
    phi = convolve(spectrum, div_hat)
    hamiltonian_potential = -convolve(spectrum, curl_hat)
    spectrum = kernel_spectrum(green_x, "x")
    grad_u, ham_v = convolve(spectrum, div_hat), convolve(spectrum, curl_hat)
    spectrum = kernel_spectrum(green_y, "y")
    grad_v, ham_u = convolve(spectrum, div_hat), -convolve(spectrum, curl_hat)
    gradient = VectorField2D(grad_u, grad_v, grid=grid)
    hamiltonian = VectorField2D(ham_u, ham_v, grid=grid)
    return HelmholtzHodgeDecomposition(
        hamiltonian=hamiltonian,
        gradient=gradient,
        harmonic=VectorField2D(field.values - gradient.values - hamiltonian.values, grid=grid),
        hamiltonian_potential=(hamiltonian_potential - hamiltonian_potential.mean()) * length,
        gradient_potential=(phi - phi.mean()) * length,
    )


def fft_helmholtz_hodge_decomposition(
    field: VectorField2D | np.ndarray, *, periodic_extension: bool = False
) -> HelmholtzHodgeDecomposition:
    """Split v = grad(phi) + (H_y, -H_x) + harmonic using physical wave numbers.

    Samples on periodic axes omit the repeated endpoint. To periodically extend
    cropped uniform samples, explicitly set periodic_extension=True. Both
    potentials have zero mean. On an even axis the real spectral derivative
    annihilates its Nyquist mode. Modes invisible to both derivatives (including
    the mean) belong to the discrete harmonic component.
    """
    field = coerce_vector_field(field)
    grid = field.grid
    ny, nx = grid.shape
    dy, dx = grid.spacing
    if None in grid.periods:
        if not periodic_extension:
            raise ValueError("FFT requires a doubly periodic grid or periodic_extension=True")
        px, py = grid.periods
        grid = Grid2D(grid.x, grid.y, periods=(px or nx * dx, py or ny * dy))

    kx = 2 * np.pi * rfftfreq(nx, dx)
    ky = 2 * np.pi * fftfreq(ny, dy)
    if nx % 2 == 0:
        kx[-1] = 0
    if ny % 2 == 0:
        ky[ny // 2] = 0
    ky = ky[:, None]
    k2 = kx**2 + ky**2
    k2[k2 == 0] = 1  # The numerators already vanish on the derivative nullspace.
    u_hat, v_hat = rfft2(field.u), rfft2(field.v)
    phi_hat = -1j * (kx * u_hat + ky * v_hat) / k2
    h_hat = -1j * (ky * u_hat - kx * v_hat) / k2

    def inverse(spectrum):
        return irfft2(spectrum, s=(ny, nx))

    def components(u_spectrum, v_spectrum):
        return np.stack((inverse(u_spectrum), inverse(v_spectrum)), axis=-1)

    gradient = components(1j * kx * phi_hat, 1j * ky * phi_hat)
    hamiltonian = components(1j * ky * h_hat, -1j * kx * h_hat)
    return HelmholtzHodgeDecomposition(
        hamiltonian=VectorField2D.from_array(hamiltonian, grid=grid),
        gradient=VectorField2D.from_array(gradient, grid=grid),
        harmonic=VectorField2D.from_array(field.values - gradient - hamiltonian, grid=grid),
        hamiltonian_potential=inverse(h_hat),
        gradient_potential=inverse(phi_hat),
    )
