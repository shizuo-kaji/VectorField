"""Repeatable steady-field benchmarks. Install vectorfield first, then run

    python benchmarks/benchmark_analysis.py --repeats 5

To compare with the pre-integration API, pass --baseline-package pointing to
its src/vectorfield directory in a separate checkout. Query timings use the
same centers, coefficients and query points for both RBF evaluators. The
integrated Koopman generator uses second-order derivatives at cropped walls
on these grids. The baseline uses first-order wall derivatives. We compare
interior matrix entries and test both operators on affine data at every node.
Times exclude data generation and validation and include allocation of results.
"""

from __future__ import annotations

import argparse
import platform
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy

from vectorfield import (
    Grid2D,
    RBFVectorFieldInterpolator,
    ScalarTopology,
    VectorField2D,
    VelocityTopology,
    build_koopman_generator,
    fft_helmholtz_hodge_decomposition,
    line_integral_convolution,
)

SEED = 20261206


def load_baseline(directory):
    spec = spec_from_file_location(
        "vectorfield_baseline", directory / "__init__.py", submodule_search_locations=[str(directory)]
    )
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(repeats, baseline=None):
    rng = np.random.default_rng(SEED)
    print(f"{platform.platform()} | Python {platform.python_version()} | "
          f"NumPy {np.__version__} | SciPy {scipy.__version__}")
    print(f"seed={SEED}, 1 warm-up per operation, median of {repeats} runs")

    def measure(label, operation):
        result = operation()
        elapsed = []
        for _ in range(repeats):
            del result
            start = perf_counter()
            result = operation()
            elapsed.append(perf_counter() - start)
        print(f"{label:<56} {median(elapsed):.6f} s")
        return result

    # A nonuniform rectangular grid and an exactly bilinear test field.
    x = np.linspace(0, 1, 257) ** 1.2
    y = np.linspace(0, 1, 193) ** 1.4
    xx, yy = np.meshgrid(x, y)

    def bilinear(x, y):
        return np.stack((x + 0.2 * x * y, y - 0.1 * x * y), axis=-1)

    values = bilinear(xx, yy)
    field = measure("Grid + snapshot build, 193 x 257",
                    lambda: VectorField2D.from_array(values, grid=Grid2D(x, y)))
    queries = rng.uniform(size=(131_072, 2))
    predicted = measure("Bilinear query, 131072 random points", lambda: field.evaluate(queries))
    np.testing.assert_allclose(predicted, bilinear(*queries.T), atol=1e-14)

    samples = rng.uniform(-1, 1, size=(4096, 2))
    observations = np.column_stack((np.sin(np.pi * samples[:, 0]), np.cos(np.pi * samples[:, 1])))
    queries = rng.uniform(-1, 1, size=(32_768, 2))
    model = measure("RBF fit, 4096 observations / 256 centers / 8 neighbors",
                    lambda: RBFVectorFieldInterpolator.fit(
                        samples, observations, grid_shape=(16, 16), neighbors=8, sigma=0.04,
                        domain=((-1, 1), (-1, 1)),
                    ))
    predicted = measure("RBF query, 32768 random points", lambda: model.evaluate(queries))
    # Independent summation with direct center distances at selected query points.
    check = queries[::1024]
    dist2 = np.sum((model.centers - check[:, None, :]) ** 2, axis=-1)
    indices = np.argsort(dist2, axis=1)[:, :8]
    basis = np.exp(-np.take_along_axis(dist2, indices, axis=1) / model.sigma)
    weights = np.column_stack((model.weights_x, model.weights_y))
    np.testing.assert_allclose(predicted[::1024], np.sum(basis[..., None] * weights[indices], axis=1))
    if baseline is not None:
        old = baseline.RBFVectorFieldInterpolator(
            model.centers, model.weights_x, model.weights_y,
            neighbors=model.neighbors, sigma=model.sigma,
        )
        reference = measure("Baseline RBF query, identical weights and points",
                            lambda: old.evaluate(queries))
        np.testing.assert_allclose(predicted, reference, rtol=1e-12, atol=1e-12)

    grid = Grid2D(np.arange(128) * 0.125, np.arange(96) * 0.0625)
    xx, yy = np.meshgrid(grid.x, grid.y)
    field = VectorField2D(np.cos(xx) + yy, np.sin(yy) - xx, grid=grid)
    matrix = measure("Koopman CSR assembly, 96 x 128",
                     lambda: build_koopman_generator(field))
    affine = (xx + 2 * yy).ravel()
    expected_affine = (field.u + 2 * field.v).ravel()
    np.testing.assert_allclose(matrix @ affine, expected_affine, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(matrix @ (xx**2 + yy**2).ravel(),
                               (2 * xx * field.u + 2 * yy * field.v).ravel(),
                               rtol=1e-12, atol=1e-11)
    if baseline is not None:
        reference = measure("Baseline Koopman CSR assembly, identical grid",
                            lambda: baseline.build_koopman_generator(
                                field.u, field.v, spacing=grid.spacing,
                            ))
        interior = np.arange(xx.size).reshape(xx.shape)[1:-1, 1:-1].ravel()
        delta = matrix[interior] - reference[interior]
        np.testing.assert_allclose(delta.data, 0, atol=1e-12)
        np.testing.assert_allclose(reference @ affine, expected_affine, rtol=1e-12, atol=1e-12)

    period = 2 * np.pi
    grid = Grid2D(np.arange(256) * (period / 256), np.arange(192) * (period / 192),
                  periods=(period, period))
    xx, yy = np.meshgrid(grid.x, grid.y)
    gradient = np.stack((np.cos(xx), np.sin(yy)), axis=-1)
    rotation = np.stack((np.cos(yy), -np.sin(xx)), axis=-1)
    field = VectorField2D(gradient + rotation + [0.7, -0.8], grid=grid)
    result = measure("FFT Hodge decomposition incl. potentials, 192 x 256",
                     lambda: fft_helmholtz_hodge_decomposition(field))
    np.testing.assert_allclose(result.gradient.values, gradient, atol=1e-12)
    np.testing.assert_allclose(result.hamiltonian.values, rotation, atol=1e-12)
    np.testing.assert_allclose(result.harmonic.values, np.broadcast_to([0.7, -0.8], gradient.shape),
                               atol=1e-12)

    image = measure("LIC texture, 192 x 256 torus, 12 steps per direction",
                    lambda: line_integral_convolution(field, steps=12, seed=SEED))
    reverse = VectorField2D(-field.values, grid=grid)
    np.testing.assert_allclose(line_integral_convolution(reverse, steps=12, seed=SEED),
                               image, rtol=1e-12, atol=1e-12)

    grid = Grid2D(np.linspace(-period, period, 257), np.linspace(-period, period, 193))
    xx, yy = np.meshgrid(grid.x, grid.y)
    field = VectorField2D(np.sin(xx + 0.2), np.sin(yy + 0.3), grid=grid)
    equilibria = measure("Velocity model build + first equilibria, 193 x 257",
                         lambda: VelocityTopology(field).equilibria())
    assert len(equilibria) == 16 and sum(eq.kind == "saddle" for eq in equilibria) == 8
    np.testing.assert_allclose(field.evaluate([eq.position for eq in equilibria]), 0, atol=1e-12)

    grid = Grid2D(np.arange(80), np.arange(64))
    samples = rng.normal(size=grid.shape)
    edges = measure("Axial graph preparation, 64 x 80",
                    lambda: ScalarTopology(grid, adjacency="axial").edges)
    assert len(edges) == 64 * 79 + 63 * 80
    topology = ScalarTopology(grid, adjacency="axial")
    persistence = measure("Lower-star H0, prepared 64 x 80 axial grid",
                          lambda: topology.persistence(samples))
    assert persistence.essential_births == (samples.min(),)
    assert all(pair.death > pair.birth for pair in persistence.finite_pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--baseline-package", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be a positive integer")
    run(args.repeats, load_baseline(args.baseline_package) if args.baseline_package else None)
