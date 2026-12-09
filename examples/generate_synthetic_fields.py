"""Generate the two bundled velocity CSVs from analytic stream functions."""

import argparse
from pathlib import Path

import numpy as np

from vectorfield import Grid2D, VectorField2D, write_field_csv


def _velocity_field(grid, background_speed, vortices):
    """Sample (∂ψ/∂y, −∂ψ/∂x) for ψ = U y plus elliptical Gaussians."""
    x, y = np.meshgrid(grid.x, grid.y)
    u = np.full(grid.shape, background_speed)
    v = np.zeros(grid.shape)
    for amplitude, x0, y0, sx, sy in vortices:
        dx, dy = x - x0, y - y0
        psi = amplitude * np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2))
        u -= dy / sy**2 * psi
        v += dx / sx**2 * psi
    return VectorField2D(u, v, grid=grid)


def generate_samples(destination):
    """Write an isolated vortex on a stretched grid and a twin-eddy wake on a uniform grid."""
    def stretched_axis(center, half_width, count):
        t = np.linspace(-1.0, 1.0, count)
        return center + half_width * (0.8 * t + 0.2 * t**3)

    destination.mkdir(parents=True, exist_ok=True)
    vortex_grid = Grid2D(stretched_axis(4.0, 4.0, 65), stretched_axis(0.0, 2.0, 33))
    vortex = _velocity_field(vortex_grid, 0.8, [(2.2, 3.6, 0.1, 1.0, 0.67)])
    write_field_csv(destination / "synthetic_vortex.csv", vortex)

    wake_grid = Grid2D(np.linspace(0, 8, 33), np.linspace(-2, 2, 17))
    wake = _velocity_field(wake_grid, 0.55, [
        (1.15, 3.75, -0.68, 1.1, 0.52),
        (-1.15, 3.75, 0.68, 1.1, 0.52),
    ])
    write_field_csv(destination / "synthetic_wake.csv", wake)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, default=Path(__file__).with_name("data"))
    generate_samples(parser.parse_args().destination)
