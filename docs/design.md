# Package design

## Coordinates and data ownership

`Grid2D(x, y)` stores the physical coordinates, axis periods, and boundary conditions. The sample in row `j` and column `i` lies at `(x[i], y[j])`. Topological algorithms number this vertex `j * nx + i`. Each axis must contain finite, strictly increasing coordinates. Periodic axes omit the duplicate endpoint. For example, `periods=(Lx, None)` describes a cylinder periodic in x. A doubly periodic grid has no boundary. For a physical wall with `boundary="no_flux"`, the field checks the normal component of the grid velocity. Use `"cropped"` for an ordinary observation window.

`VectorField2D` represents a stationary field on a fixed grid. Its read-only array `values[j, i, :]` holds the velocity. Access the physical coordinates through `field.grid.x` and `field.grid.y` and the velocity components through `field.u` and `field.v`. `ScalarTopology` accepts arrays of scalar observations directly, including integers and rational numbers. Individual algorithms determine the precision they use.

![Two rows of three physical samples with flat indices 0–2 and 3–5. The hollow point at x = 5 in each row repeats its first sample across the periodic seam.](periodic-grid.png)

Here `x = [0, 1, 3]` and the x period is 5. Vertex 4 is row 1, column 1, at the physical point (1, 2). Interpolation at (4, 2) uses vertices 5 and 3 across the seam. The arrows show the neighbor rates for a unit rightward flow. [How the edge rates are computed](transport-and-flow-graphs.md#building-a-directed-neighbor-graph-from-velocity)

## Interpolation and numerical analysis

- For a gridded field, `evaluate(points)` accepts coordinates of shape `(..., 2)` with any number of leading dimensions. It locates the interval on each axis and combines the four corner values by bilinear interpolation. On a periodic axis, the last sample and the first sample of the next period bound a cell. Queries outside a cropped window raise an exception.
- For scattered observations, the RBF interpolator evaluates `exp(-r²/sigma)` at the nearest k centers in the physical domain and fits both velocity components by sparse least squares. Batched queries reuse the fitted search tree and coefficients. `grid_shape` gives the center layout in `(ny, nx)` order. The fit can have residuals at observation points, and a change of nearest centers can introduce a discontinuity. For topology analysis, call `sample_grid` on the grid you intend to analyze.
- `gradient_field`, `hamiltonian_field`, and `divergence_curl` use the physical spacing along each axis. `integrate_field` sets the integral to zero at the lower left and integrates first along y, then along x. For a nonconservative field the result depends on the chosen path.
- `fft_helmholtz_hodge_decomposition` orthogonally decomposes velocity into gradient, Hamiltonian, and discrete harmonic components on a uniform, doubly periodic grid. It also computes both zero-mean potentials in Fourier space. On an even-length axis, the real spectral derivative has a zero multiplier at the Nyquist frequency. Modes for which both derivatives vanish, including the mean flow, enter the harmonic component. To impose a periodic extension on a cropped window, specify `periodic_extension=True`. The resulting field is defined on the extended torus.
- `build_koopman_generator(field)` constructs a CSR matrix for the operator `u∂x + v∂y` acting on observables. It assembles the sparse derivatives on each axis by tensor product and can append constraint rows for selected vertices. The Scharr variant also smooths in the direction perpendicular to each derivative on a uniform grid.

## Assumptions in topology analysis

`ScalarTopology` uses the supplied samples and the edges selected at construction. `axial` uses four neighbors, `eight` uses eight, and `pl-main` and `pl-anti` use the edges of a triangulation with one chosen diagonal per cell. This choice can change the resulting topology. For H0 persistence, the implementation converts heights to binary64 and processes equal levels together. The first H0 computation builds the adjacency list for reuse on subsequent frames of the same grid. Reeb ordering and band connectivity preserve integer and rational values. The reference implementation for the complete order relation defaults to a limit of 128 vertices. H0 persistence and individual band queries can run independently on larger inputs.

`VelocityTopology` works with a fixed velocity snapshot and the bilinear field on its grid. It computes and caches equilibria and, on request, separatrices traced with the default parameters. It scans cells in blocks and uses the signs of the velocity components to identify cells that may contain a zero. In those cells it solves the original bilinear equations with allowances for rounding error. Tracing results retain unresolved branches and their stopping reasons. `planar_cot(domain="auto")` returns a word when the outer band of closed orbits and the connections satisfy the reconstruction conditions. If the observation window, tracing accuracy, or topology prevents reconstruction, the exception gives the reason.

`DiskPCOT` represents a known orbit tree with explicit heights, edges, boundary marks, and time orientation. Exact distances between orbit trees require these inputs. Extracting a planar COT word from grid samples leaves the exact band heights and the physical boundary value unspecified. [Topology guide](topology.md)

## Time series

`VectorFieldSeries` stores one grid, strictly increasing times, and a velocity array of shape `(nt, ny, nx, 2)`. It interpolates linearly in time, so `at(t)` returns a snapshot suitable for the stationary-field API. For velocities at a few particle positions, `evaluate(t, points)` evaluates just the relevant cells in the two bracketing frames. The entire series stays in memory.

```python
import numpy as np
from vectorfield import Grid2D, VectorField2D, VectorFieldSeries, VelocityTopology

grid = Grid2D([0, 1, 3], [-1, 1])
x, y = np.meshgrid(grid.x, grid.y)
frame = VectorField2D(-y, x, grid=grid)
series = VectorFieldSeries(grid, [0., 2.], np.stack((frame.values, 2 * frame.values)))
velocity = series.evaluate(0.5, [[0.25, 0.5]])
snapshot = series.at(0.5)
critical_points = VelocityTopology(snapshot).equilibria()
```

Each frame's streamlines and separatrices correspond to the velocity at that instant. A particle-trajectory integrator can use `evaluate(t, points)` for time-dependent velocities. For tracking, each snapshot supplies its equilibria, connections, and time. Moving grids, matching these critical features between frames, and detecting their bifurcations and disappearance are possible extensions.

## Verification

Tests compare both FFT components and their potentials separately with an analytic solution on an anisotropic periodic grid. The Duffing system exercises the full path from sampled velocities to a COT word. Interpolation cases cover nonuniform spacing, periodic seams, and out-of-domain queries. Topology cases cover equal levels, rational values, unresolved branches, and compound fibers. Plotting tests check physical coordinates and line segments at periodic seams. The benchmark checks the computed outputs and records the random seed, grid size, and number of repetitions. [Reproducible benchmark](../benchmarks/benchmark_analysis.py)

## Measured performance

The measurements below used an Intel Core Ultra 9 285K with Windows 11, Python 3.13.12, NumPy 2.4.2, and SciPy 1.17.0. OpenMP, MKL, and OpenBLAS each used one thread. The random seed was 20261206. Each time is the median of seven runs after one warm-up.

| Operation | Input | Before integration (`1fe0abf`) | Integrated version |
| --- | --- | ---: | ---: |
| RBF velocity queries | 32,768 points, 256 centers, 8 nearest neighbors | 269.37 ms | 20.79 ms |
| Koopman matrix assembly | 96 × 128 grid | 222.74 ms | 1.34 ms |
| Bilinear velocity queries | Nonuniform grid, 131,072 points | — | 32.84 ms |
| FFT decomposition and both potentials | 192 × 256 grid | — | 3.49 ms |
| Velocity model construction and first equilibrium extraction | 193 × 257 grid, 16 equilibria | — | 0.95 ms |
| H0 persistence | 64 × 80 grid with precomputed four-neighbor adjacency | — | 12.15 ms |

The RBF comparison used the same coefficients, centers, and query points in both versions. The Koopman checks compared matrix coefficients in the interior and the action on linear functions at every vertex. The integrated version uses second-order one-sided differences at the boundary. Equilibrium extraction time depends on the number of candidate cells. The table excludes the cost of computing exact disk distances and integrating separatrices.
