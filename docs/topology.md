# Field topology

The observation determines which topological question you can answer.

| Question | Input | Analysis |
| --- | --- | --- |
| Which vortices does a separatrix enclose? | Sampled velocity components and physical grid coordinates | Trace the stable and unstable branches with [velocity topology](#find-saddles-and-separatrices-from-velocity-samples). For an admissible disk, read the ordinary COT word. |
| At what height do two low regions meet? | Scalar values and a specified adjacency or triangulation | Compute [sublevel persistence and band connectivity](#examine-connectivity-in-scalar-observations). |
| How do the energies on a known orbit tree change over time? | Oriented disk tree with exact critical heights and a marked boundary | Compare [Disk PCOT time series](pcot-series.md). |
| How much of the domain belongs to each orbit band? | Scalar values, a domain model, and area or vertex weights | Push the weights onto the Reeb graph and compare [Measured PCOTs](measured-pcot.md). |

## Find saddles and separatrices from velocity samples

This Duffing example uses only the velocity components to trace two homoclinic orbits, each enclosing a vortex.

![Duffing double well, two saddle loops around its centers, and a persistence diagram with one finite point at birth 0 and death 0.25.](duffing.png)

Both wells appear at energy 0. At energy 0.25 their sublevel regions meet at the saddle, producing the blue point in the persistence diagram. The two black loops in the middle panel come from tracing the sampled velocities. The scalar field and its persistence diagram are computed separately from the known Hamiltonian. [Reproduce the figure](../examples/duffing.py)

```python
from vectorfield import Grid2D, VectorField2D, VelocityTopology
from vectorfield.topology.velocity_data import velocity_example

sample = velocity_example("duffing")
grid = Grid2D(sample["x"], sample["y"])
field = VectorField2D(sample["u"], sample["v"], grid=grid)
flow = VelocityTopology(field)
result = flow.connections()
assert [arc.kind for arc in result.connections] == ["homoclinic", "homoclinic"]
assert flow.planar_cot().word(abbreviated=True) == "b_empty-(b--)"
```

Both velocity components are bilinear within each cell. Grid spacing may vary. For a periodic axis, supply the physical period and omit the repeated endpoint. The equilibrium search processes blocks of rows and selects cells where the range of corner values includes zero for each component. In these candidate cells, elimination uses rational numbers that represent the input floating-point values exactly. Irrational solution coordinates and eigendirections are computed numerically.

In the result, `equilibria` gives the location and classification of each equilibrium. For every branch of a stable or unstable manifold, `branches` records the sampled points, termination status, and reason for stopping. The `connections` field contains the connections accepted after comparing the forward and backward traces. Inspect `branches` when a trace passes close to a saddle but its length or the connection checks leave the result unresolved. Connections that cross a periodic boundary carry winding numbers.

On a nonperiodic observation window, `planar_cot(domain="auto")` checks for an exact Hamiltonian, a regular outer level, and the embedding and nesting of closed saddle loops. Use `domain="open_disk"` when you have established that a single regular band surrounds the flow. A `ValueError` identifies any disk condition that fails. Use `connections()` to examine heteroclinic connections or connections on a torus.

## Examine connectivity in scalar observations

```python
from vectorfield import Grid2D, ScalarTopology
from vectorfield.topology import OpenInterval, interval_diagram

model = ScalarTopology(Grid2D([0, 1], [0, 1]), adjacency="axial")
height = [[0, 2], [2, 0]]
result = model.persistence(height)
assert [(bar.birth, bar.death) for bar in result.finite_pairs] == [(0, 2)]
assert model.bands(height).query(OpenInterval(-1, 1)).components == ((0,), (3,))
order = model.reeb_order(height)
assert interval_diagram(order).to_poset() == order
```

With four-neighbor adjacency, the two low vertices in this grid first become connected at height 2. With `adjacency="eight"`, a diagonal connects them at height 0. The piecewise-linear (PL) models `pl-main` and `pl-anti` each split every cell along one of its two diagonals. Reuse the model to apply the same edges to another scalar field.

| Method | Output and computational cost |
| --- | --- |
| `persistence` | Computes ordinary sublevel $`H_0`$ persistence, processing vertices at each height together. Returns finite bars, birth heights of infinite bars, and merge events. Heights use binary64. |
| `bands` | Returns the components in an open interval and the inclusion maps induced by expanding it. Each query takes time linear in the number of vertices plus edges. Height comparisons use rational arithmetic. |
| `reeb_order` | Computes the Reeb partial order on a finite connected graph and preserves integer and rational heights. The reference algorithm takes cubic time in the worst case. The default limit is 128 vertices. |

`band_connectivity.identity_interleaving` compares two fields on the same graph and returns maps in both directions and an upper bound. Use `band_audit` to verify the maps and test lower bounds. The `robustness` module tests connectivity with fixed anchors, and `sampling_audit` checks how the choice of cell diagonal affects the result.

## Compare known orbit trees

```python
from vectorfield.topology import DiskPCOT, marked_distance
from vectorfield.topology.examples.ribbon import doublewell_example
from vectorfield.topology.features import ProfileVectorizer, disk_records

disk = DiskPCOT.from_ribbon(doublewell_example().orbit)
assert DiskPCOT.from_dict(disk.to_dict()) == disk
assert marked_distance(disk, disk) == 0
record = disk_records(disk)
vectorizer = ProfileVectorizer(resolution=8).fit([record])
assert vectorizer.transform([record], "attachment_pi").shape == (1, 64)
```

`DiskPCOT` represents a disk bounded by one regular periodic orbit, where every branching fiber contains one Morse saddle. It stores heights, band connections, a boundary mark, and the direction of time. Use `decode_cut_word` to read a COT word obtained by cutting a band. For two trees with the same time-orientation convention, `marked_distance` computes the exact interleaving distance preserving the boundary mark. Its combinatorial search is practical for small trees.

- For a known fiber containing multiple saddles, use `ribbon_graph.RibbonGraph` and `RibbonOrbitTree` to retain the half-edge pairings, cyclic order at each vertex, and band connections.
- Read a planar COT word with `parse_planar_word` and an oriented saddle diagram with `decode_planar_diagram`. `planar_transition.transitions` enumerates the candidates for a specified one-step transition.
- `branch_display`, `attachment_code`, and `tree_coarsening` provide bars with attachment information, attachment codes, and coarsening of a known tree with heights. `tree_view_features` computes the merge-height matrix and persistence image.
- `features.profile_records` treats a one-dimensional sequence of observations as a path graph. `features.periodic_records` treats a two-dimensional array as a four-neighbor graph periodic in both directions. `fork_landscape` and `marked_landscape` encode branching and boundary marks numerically. To compare persistence images across samples, fit a `ProfileVectorizer` once on the training samples and reuse it.

## Measured PCOT (MPCOT)

`MeasuredReebGraph` retains the **pushforward area measure** alongside heights and connectivity. A band receives the weight of the original locations that map into it. With uniform vertex weights, this is the fraction of sampled vertices that map into the band. With area weights, a coarse cell can contribute more mass than a fine cell. `to_measure_network` produces the finite weighted representation used for distance calculations. Supported domains include nonuniform grids and periodic tori whose Reeb graphs can contain cycles. [Mathematical definitions, stability bounds, and worked example](measured-pcot.md)

```python
import numpy as np
from vectorfield import Grid2D, ScalarTopology, VelocityTopology, read_field_csv

grid = Grid2D(np.linspace(-2, 2, 25), np.linspace(-2, 2, 25))
X, Y = np.meshgrid(grid.x, grid.y)
topo = ScalarTopology(grid, adjacency="pl-main")
rg = topo.measured_pcot((X**2 - 1.0) ** 2 + Y**2)
rg_clean, features = rg.coarsen(min_excess_volume=0.01, cap_scale=2.0)
mn = rg_clean.to_measure_network(arc_bins=4)
assert np.isclose(mn.masses.sum(), 1)

# For velocity data, use fft_hhd, natural_hhd, or least_squares (supports nonuniform grids).
wake = VelocityTopology(read_field_csv("examples/data/synthetic_wake.csv")).measured_pcot()
assert abs(wake.reeb.total_mass() - 1.0) < 1e-12
```

For scalar fields $`f`$ and $`g`$ on the same weighted graph, compare the band spans on the original vertices with `alpha=0` and `cap_scale=None`. The optimal structural distances satisfy

```math
\mathrm{TLB}_p \;\le\; d_{\mathrm{GW},p}
\;\le\; \inf_{c\in\mathbb{R}} \lVert f-g-c\rVert_{\infty},
\qquad p\in\{1,2\}.
```

Half the Co-Orbit Wasserstein-1 distance is a lower bound on $`\mathrm{TLB}_1`$. The input bound above applies to the optimal distance on the stated graph model. Arc discretization and coarsening change the network supplied to the numerical routines.

- **Distances and numerical bounds.** By default, `mpcot_tlb_distance` integrates the weighted quantile functions between successive jumps and solves a linear optimal transport problem. Setting `n_quantiles` to a positive integer selects midpoint quadrature, which can either underestimate or overestimate the integral. `mpcot_fgw_distance(..., return_bounds=True)` returns the TLB for the chosen settings and the cost of a feasible coupling as an upper bound on FGW. A solver can find a suboptimal coupling whose cost exceeds the input bound above. Numerical results are subject to floating-point and solver tolerances.
- **Effect of spikes.** Take `alpha=0`, `p=1` and a positive cap scale $`\tau`$. If every pair whose band span changes has at least one endpoint in a set of mass $`\eta`$, the distortion of the identity coupling gives a distance upper bound of $`\eta\tau`$. The bound can fail if a spike changes paths between other points or if mean-centered heights contribute to the distance, as they do at the default `alpha=0.25`.
- **Time series and interpolation.** `track_measured_series` uses numerical FGW couplings to track vortex continuations, merges, splits, births, and deaths. `mpcot_barycenter` approximates a Fréchet mean on finite support. `mpcot_geodesic` supports the uncapped distance (`cap_scale=None`). A globally optimal coupling with all its positive mass retained gives a constant-speed geodesic. The automatic solver may return a local optimum. For trees that satisfy the disk assumptions, `disk_pcot_to_measured_reeb` and `measured_reeb_to_disk_pcot` convert between a measured Reeb graph and `DiskPCOT`.
- **Visualization.** In `vectorfield.topology.views.measured`, `draw_flow_area_barcode` draws a ribbon for each orbit band. Its width reflects the local area density, and the area labels give the mass carried by the band. For a regular closed Hamiltonian streamline, the density of physical area per unit height gives its period. `draw_height_area_diagram` plots $`\Delta h`$ against $`A_{\mathrm{eff}}`$, `draw_barrier_image` plots the two-dimensional excess-barrier distribution, and `draw_tracking_diagram` plots vortex tracks over time.

## Command-line tools and figures

```sh
vectorfield-planar velocity-example duffing | vectorfield-planar connections --file - --domain auto
vectorfield-planar example | vectorfield-planar word --file - --abbreviated
vectorfield-disk example mixed
python -m vectorfield.topology.examples.ribbon_demo --output ribbon-figures
```

For a disk in JSON format, `vectorfield-disk` provides the `word`, `section`, `distance`, and `bars` commands. The `bars` command writes an SVG showing the bars and their attachments to standard output. To draw an interval diagram with connections on an existing Matplotlib Axes, use `views.interval.draw_diagram`. To explore branch correspondences in a browser, generate an HTML file with `views.explorer.write_explorer`.

## Demo and tutorials

Explore the Flow-Area Barcode, the five-well counterexample, the effect of spikes, a 2D Navier–Stokes vortex merger, and the Helmholtz–Hodge decomposition of synthetic velocity fields in the browser. The notebooks run the same analyses in Python. [Interactive demo](https://shizuo-kaji.github.io/VectorField/) · [Topology notebook](../notebook/03_topology_and_cot.ipynb) · [Measured PCOT notebook](../notebook/04_measured_pcot.ipynb)
