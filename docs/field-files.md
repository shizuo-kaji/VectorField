# Gridded velocity files and line integral convolution

Each CSV row gives a physical point `(x, y)` and its velocity `(u, v)`. The resulting field supports velocity queries, streamline plots, and topology analysis. To plot the bundled synthetic velocity fields, run these commands from the repository root.

```sh
python examples/plot_field_file.py examples/data/synthetic_vortex.csv --output vortex.png
python examples/plot_field_file.py examples/data/synthetic_wake.csv --output wake.png
```

The script also accepts CSV files outside the working directory. With no file argument, it opens `data/synthetic_vortex.csv` relative to the script. [Plotting script](../examples/plot_field_file.py)

![Streamlines and line integral convolution of a synthetic vortex in a uniform current](synthetic-vortex-lic.png)

On the left, color indicates speed and arrows show flow direction. Find the closed streamlines around the vortex near the center. At the same location in the LIC image on the right, the texture curls into a loop. Farther away the streaks follow the through-flow. Reversing all velocities would reverse the arrows while preserving the LIC texture.

## Coordinate CSV files

```python
from vectorfield import read_field_csv, write_field_csv, plot_lic

field = read_field_csv("examples/data/synthetic_vortex.csv")
print(field.grid.x.shape, field.grid.y.shape, field.values.shape)
print(field.evaluate([[3.6, 0.1], [6, 0.5]]))
ax = plot_lic(field)
write_field_csv("export.csv", field)
```

The default column names are `x,y,u,v`. For custom headers, pass the column names, for example `columns=("X", "Y", "Ux", "Uy")`. For a numeric table without a header, pass column indices such as `columns=(0, 1, 2, 3)`. Rows may appear in any order. The reader reconstructs ascending axes and `values[j, i, :]` from the coordinates. Each coordinate pair on the Cartesian product of the axes must have exactly one finite velocity vector. Missing or duplicate samples raise an exception. For samples on a curvilinear grid, choose an interpolation method suited to the original geometry.

The writer emits rows in ascending y order with x increasing fastest. It saves binary64 coordinates and values with 17 significant digits. For grids with periodic axes or impermeable walls, a `# vectorfield-grid-v1` line before the header records the periods and boundary conditions. The reader treats a file without grid metadata as a cropped observation window. Pass `read_field_csv(path, grid=known_grid)` to check the coordinates against a known grid and use its boundary conditions.

## Separate RAW component files

Each file holds one component as a headerless array with x varying fastest. Supply the grid and floating-point format, including the byte order.

```python
import numpy as np
from vectorfield import Grid2D, read_raw_components, write_raw_components

grid = Grid2D(np.linspace(0, 8, 33), np.linspace(-2, 2, 17))
field = read_raw_components("u.raw", "v.raw", grid=grid, dtype="<f8")
write_raw_components("export-u.raw", "export-v.raw", field, dtype=">f4")
```

`<` denotes little-endian and `>` denotes big-endian. `f4` and `f8` denote four- and eight-byte floating-point values. The reader checks each file's length against `ny * nx * itemsize`. The write example above rounds values to single precision. When sharing RAW files, include the coordinates, units, component order, and data type.

## Bundled synthetic velocity fields

The two CSV files are generated from dimensionless stream functions defined for this project. They share the package's license. Both use the observation window `[0, 8] × [-2, 2]`. The velocity components are analytic derivatives of the stream function below. [MIT License](../LICENSE)

```math
\psi(x,y)=U y+\sum_k A_k\exp\!\left[-\tfrac{1}{2}\left(
\frac{(x-x_k)^2}{s_{x,k}^2}+\frac{(y-y_k)^2}{s_{y,k}^2}
\right)\right],\qquad (u,v)=(\partial_y\psi,-\partial_x\psi).
```

| File | Grid (rows × columns) | Uniform current $U$ | Vortex parameters $`(A_k,x_k,y_k,s_{x,k},s_{y,k})`$ |
| --- | --- | --- | --- |
| [Single vortex](../examples/data/synthetic_vortex.csv) | Nonuniform, 33 × 65 | 0.8 | $(2.2,3.6,0.1,1.0,0.67)$ |
| [Wake vortex pair](../examples/data/synthetic_wake.csv) | Uniform, 17 × 33 | 0.55 | $(1.15,3.75,-0.68,1.1,0.52)$ and $(-1.15,3.75,0.68,1.1,0.52)$ |

For the single vortex, the generator maps equally spaced samples of $t\in[-1,1]$ through $0.8t+0.2t^3$ along each axis, giving finer spacing near the center. The wake has counter-rotating vortices on either side of the centerline. Its uniform grid can be used to separate the background flow with Natural HHD. The following command regenerates both CSVs in `examples/data/`. Pass a directory argument to write them elsewhere. [Generator](../examples/generate_synthetic_fields.py)

```sh
python examples/generate_synthetic_fields.py
```

## Computing the LIC image

`line_integral_convolution(field)` returns a NumPy array of shape `(ny, nx)`. Each value is the average texture intensity along the streamline through that grid point. The algorithm interpolates velocity and texture bilinearly, normalizes the velocity to unit length, and advances in both directions using the midpoint method. It counts the center once, takes up to `steps` steps in each direction, and divides by the number of samples actually obtained. Tracing stops in a direction if it leaves the observation window or reaches a stagnation point. It crosses the seam on a periodic axis. Both directions carry equal weight, so reversing the velocity preserves the texture pattern.

```python
from vectorfield import line_integral_convolution

image = line_integral_convolution(field, steps=12, seed=17)
```

`step_size` is the length of one step in physical coordinates. Its default is the smallest grid spacing, including periodic seams. With `steps=0` the result is the input texture. Specify a `seed` for reproducible noise, or pass any finite grid image as `noise=`. The example image interpolates the CSV onto a 256 × 128 display grid and uses an intensity range of 0.35 to 0.65 to bring out the streaks. This refinement affects only the display resolution.

The implementation updates all starting points in a block of rows together. On uniformly spaced axes it locates intervals arithmetically and uses SciPy linear interpolation for velocity and texture queries. On a doubly periodic 192 × 256 grid, 12 steps in each direction took **0.152 seconds** (median of seven runs after one warm-up, Windows 11, Intel Core Ultra 9 285K, Python 3.13.12, NumPy 2.4.2, SciPy 1.17.0). The benchmark reproduces the same input. [Benchmark](../benchmarks/benchmark_analysis.py)
