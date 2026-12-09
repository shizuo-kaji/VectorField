# VectorField

**VectorField** is a Python package for numerical analysis, visualization, and topological analysis of two-dimensional vector and scalar fields in physical coordinates.

Core functionality depends only on NumPy, SciPy, and Matplotlib (with optional PyTorch/OpenCV support for Hamiltonian neural networks). It brings together practical flow-analysis tools—interpolation, Helmholtz–Hodge decomposition, optimal transport, LIC, and time-series vortex tracking—with topological descriptors of 2D flows, including partially Cyclic Ordered Tree (COT) words, sublevel $`H_0`$ persistence, and **Measured Persistent COT (MPCOT)**.

[Interactive demo](https://shizuo-kaji.github.io/VectorField/) · [Notebooks](notebook/README.md) · [Topology Guide](docs/topology.md) · [Design Notes](docs/design.md)

![VectorField analyses of synthetic velocity fields, transport, Duffing flow, and a 2D Navier–Stokes vortex merger](docs/overview.png)

*(a) Line integral convolution of a synthetic vortex on a stretched grid. (b) Open-boundary Natural Helmholtz–Hodge decomposition of a synthetic wake with two counter-rotating eddies. (c) Semidiscrete optimal transport Laguerre cells and centroids. (d) Cell-bilinear equilibria, homoclinic separatrices, and planar COT word on a Duffing flow. (e) Measured PCOT Flow-Area Barcode whose ribbon widths reflect area density $`d\nu/dh`$. (f) Time-series FGW vortex tracking of a 2D Navier–Stokes co-rotating merger on a periodic torus $`T^2`$ ($`\beta_1 = 1`$). [Reproduce the figure](examples/generate_overview_figure.py).*

---

## Architecture at a Glance

All modules share a single coordinate and grid model (`Grid2D`, `VectorField2D`, `VectorFieldSeries`):

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        I1["Scattered (x, y, u, v)"]
        I2["Rectilinear Grid / CSV / RAW"]
        I3["Scalar Field ψ or H"]
        I4["Time Series (nt, ny, nx, 2)"]
    end

    subgraph Core["Core Data Model"]
        C1["Grid2D · VectorField2D · VectorFieldSeries"]
    end

    subgraph Numerical["Decomposition, Transport & Operators"]
        N1["RBF Interpolation · LIC · Plotting"]
        N2["FFT HHD (Periodic) · Natural HHD (Open Window)"]
        N3["Point & Semidiscrete OT · Flow Graphs"]
        N4["Sparse Koopman Generator · Optional HNN"]
    end

    subgraph Topology["Flow & Scalar Topology"]
        T1["VelocityTopology: Equilibria, Separatrices, Planar COT"]
        T2["ScalarTopology: H0 Persistence, Bands, Reeb Poset"]
        T3["DiskPCOT & RibbonOrbitTree: Exact Distance & Series"]
        T4["Measured PCOT: Area Reeb Graph, OT Metrics, FGW Tracking"]
    end

    I1 --> N1 --> C1
    I2 --> C1
    I3 --> T2
    I3 --> T4
    I4 --> C1
    C1 --> N1
    C1 --> N2
    C1 --> N3
    C1 --> N4
    C1 --> T1
    C1 --> T4
    T1 --> T3
    T2 --> T3
```

---

## What the Package Provides

### 1. Grids, I/O, Interpolation, and Visualization
- **Grids and snapshots** (`Grid2D`, `VectorField2D`, `VectorFieldSeries`): supports uniform and non-uniform rectilinear axes, periodic cylinders or tori ($`T^2`$), cropped observation windows, and no-flux walls. Bilinear evaluation handles periodic seams automatically.
- **Differential operators and I/O**: finite-difference `gradient_field`, `hamiltonian_field`, `divergence_curl`, path integration, coordinate CSV (`read_field_csv` / `write_field_csv`), and binary component RAW (`read_raw_components` / `write_raw_components`).
- **Interpolation and flow visualization**: local sparse Gaussian RBF interpolation (`RBFVectorFieldInterpolator`), streamlines and vector plots, and Line Integral Convolution (`line_integral_convolution`, `plot_lic`).

### 2. Decomposition, Optimal Transport, and Operators
- **Helmholtz–Hodge Decomposition**: spectral decomposition on doubly periodic uniform grids (`fft_helmholtz_hodge_decomposition`), and free-space Green's function **Natural HHD** on open-boundary uniform rectangles (`natural_helmholtz_hodge_decomposition`) to separate harmonic background flow from interior divergence and vorticity.
- **Optimal Transport & Flow Graphs**: discrete point-cloud matching (`optimal_assignment_transport`), continuous-density-to-point **semidiscrete optimal transport** returning Laguerre cells, centroids, and displacements (`semidiscrete_transport`), and directed neighbor graphs with strongly connected cycle detection (`projected_flow_graph`).
- **Koopman & Neural Models**: sparse finite-difference and Scharr Koopman generators (`build_koopman_generator`, `build_koopman_generator_scharr`) and optional PyTorch Hamiltonian Neural Networks with boundary normal constraints (`vectorfield.hnn`).

### 3. Flow and Scalar Topology (`VelocityTopology`, `ScalarTopology`, `DiskPCOT`)
- **Velocity topology**: locates equilibria in each bilinear cell (using rational elimination on candidate cells), traces stable/unstable manifolds forward and backward with explicit termination reasons and periodic winding numbers, and extracts planar **COT words** on admissible disk domains (`VelocityTopology.planar_cot`).
- **Scalar topology**: computes sublevel $`H_0`$ persistence, open-interval band connectivity, and finite Reeb posets with an explicit choice of graph adjacency (`axial`, `eight`) or piecewise-linear triangulation (`pl-main`, `pl-anti`).
- **Orbit trees and series**: `DiskPCOT` and `RibbonOrbitTree` store heights, band connectivity, boundary marks, and orientation for marked interleaving distances (suitable for small trees), PsiClone word conversion, persistence-based branch simplification, and state/transition summaries (`summarize_pcot_series`).

### 4. Measured Persistent COT (MPCOT)
- **Area-equipped Reeb graphs.** Each level-set component has a height $`h`$. The quotient map $`q`$ sends physical area to the measure $`\nu = q_*\mu`$ on the Reeb graph. The construction supports bounded domains and periodic tori whose Reeb graphs can have cycles. Along a family of regular closed Hamiltonian orbits, the density $`d\nu/dh`$ of unnormalized physical area equals the orbital period.
- **Distances and stability.** Co-Orbit $`W_1`$ compares the height spans needed to connect pairs of points. For two fields on the same weighted graph with `alpha=0` and no cap, half this distance bounds the exact TLB from below. The optimal structural GW distance is at most $`\inf_c\lVert f-g-c\rVert_\infty`$. For a finite measure network, `mpcot_fgw_distance(..., return_bounds=True)` returns the TLB lower bound and a feasible coupling's cost as an upper bound. A spike on a critical connection can change the spans between other points. [Stability theorem, proof, and worked example](docs/measured-pcot.md)
- **Coarsening, tracking, and visualization.** Features include mass-preserving excess-volume coarsening, effective core area $`A_{\mathrm{eff}} = V/\Delta h`$, frame-to-frame vortex tracking, numerical FGW barycenters, Flow-Area Barcodes, $`\Delta h \times A_{\mathrm{eff}}`$ diagrams, and 2D Barrier Images. `mpcot_geodesic` interpolates along a coupling for uncapped quadratic FGW. An optimal coupling gives a constant-speed geodesic.

---

## Interactive Web Demo

[Open the interactive demo on GitHub Pages](https://shizuo-kaji.github.io/VectorField/). Use the language switch to view the demo in English or Japanese.

To run the demo locally, start a server from the repository or unpacked source distribution.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the local demo](http://127.0.0.1:8000/).

The five labs cover an editable flow linked to its Flow-Area Barcode, a five-well example with identical $`H_0`$ persistence and boundary-cut COT word, stability under perturbations, a 2D Navier–Stokes vortex merger on $`T^2`$, and HHD on synthetic fields alongside FGW interpolation and barycenter denoising.

---

## Installation

Python 3.10 or later:

```sh
python -m pip install -e .
```

Optional dependency groups:

```sh
python -m pip install -e ".[notebook]"      # Jupyter environment for tutorials 01–04
python -m pip install -e ".[notebook,hnn]"  # Adds PyTorch & OpenCV for HNN
python -m pip install -e ".[dev]"           # pytest and ruff
```

---

## Quick Start

### Equilibria, Separatrices, Planar COT, and $`H_0`$ Persistence

```python
import numpy as np
from vectorfield import (
    Grid2D,
    ScalarTopology,
    VectorField2D,
    VelocityTopology,
    plot_persistence_diagram,
)

grid = Grid2D(np.linspace(-2, 2, 33), np.linspace(-1.5, 1.5, 33))
x, y = np.meshgrid(grid.x, grid.y)
field = VectorField2D(y, x - x**3, grid=grid)

flow = VelocityTopology(field)
print([p.kind for p in flow.equilibria()])               # ['center', 'saddle', 'center']
print([e.kind for e in flow.connections().connections])  # ['homoclinic', 'homoclinic']
print(flow.planar_cot().word(abbreviated=True))          # b_empty-(b--)

H = 0.25 * (x**2 - 1)**2 + 0.5 * y**2
h0 = ScalarTopology(grid, adjacency="axial").persistence(H)
print([(p.birth, p.death) for p in h0.finite_pairs])     # [(0.0, 0.25)]
ax = plot_persistence_diagram(h0)
```

![Duffing Hamiltonian, reciprocal homoclinic saddle connections, and sublevel H0 persistence diagram](docs/duffing.png)

Reproduce with `python examples/duffing.py --output duffing.png` ([`examples/duffing.py`](examples/duffing.py)).

### Measured PCOT on a Scalar Field and a Synthetic Wake

```python
from vectorfield import ScalarTopology, VelocityTopology, read_field_csv
from vectorfield.topology import coorbit_w1_distance, mpcot_fgw_distance, mpcot_tlb_distance

# Scalar field -> MeasuredReebGraph -> excess-volume coarsening -> MeasureNetwork
rg = ScalarTopology(grid, adjacency="pl-main").measured_pcot(H)
rg_clean, features = rg.coarsen(min_excess_volume=0.01, cap_scale=2.0)
mn = rg_clean.to_measure_network(arc_bins=4)

# Synthetic wake -> Natural HHD stream function -> MeasuredReebGraph
wake = VelocityTopology(read_field_csv("examples/data/synthetic_wake.csv")).measured_pcot(
    method="natural_hhd"
)
print(f"Hamiltonian energy ratio: {wake.hamiltonian_energy_ratio:.1%}, mass: {wake.reeb.total_mass():.6f}")
```

### Synthetic Velocity CSVs and Line Integral Convolution

The two bundled CSVs sample analytic stream functions written for VectorField. `synthetic_vortex.csv` contains an elliptical vortex in a uniform current on a stretched grid. `synthetic_wake.csv` contains a counter-rotating pair on a uniform grid. Both datasets are distributed under the project's MIT license. [Equations and grid definitions](docs/field-files.md)

```sh
python examples/generate_synthetic_fields.py
python examples/plot_field_file.py examples/data/synthetic_vortex.csv --output vortex.png
```

![Streamlines and line integral convolution of the synthetic vortex](docs/synthetic-vortex-lic.png)

---

## API Quick Reference

| Input / Task | Entry Point | Result |
| --- | --- | --- |
| Scattered points & velocities | `RBFVectorFieldInterpolator.fit(points, vectors)` | Local Gaussian RBF fit; `.evaluate(points)` and `.sample_grid(grid)` |
| Gridded velocity snapshot | `VectorField2D(u, v, grid=grid)` | Bilinear evaluation (including periodic seams), divergence/curl, streamlines, LIC |
| External CSV or RAW files | `read_field_csv`, `read_raw_components` | `VectorField2D` with physical coordinates and boundary metadata |
| Doubly periodic HHD | `fft_helmholtz_hodge_decomposition(field)` | Orthogonal gradient, Hamiltonian, and harmonic parts with potentials |
| Open-window HHD | `natural_helmholtz_hodge_decomposition(field)` | Free-space Green's function decomposition on cropped uniform rectangles |
| Point or density transport | `optimal_assignment_transport`, `semidiscrete_transport` | Discrete 1-to-1 matching or Laguerre cells, centroids, and displacements |
| Directed neighbor flow graph | `projected_flow_graph(field)` | Sparse directed neighbor rates, strongly connected components, cyclic mask |
| Scalar grid topology | `ScalarTopology(grid, adjacency=...)` | $`H_0`$ persistence, open-interval band connectivity, finite Reeb posets |
| Velocity equilibria & COT | `VelocityTopology(field)` | Cell-bilinear equilibria, reciprocal separatrices, winding numbers, planar COT |
| Known orbit trees & series | `DiskPCOT`, `RibbonOrbitTree`, `summarize_pcot_series` | Marked distance, PsiClone conversion, branch simplification, state runs |
| Area-equipped topology (MPCOT) | `ScalarTopology.measured_pcot`, `VelocityTopology.measured_pcot` | `MeasuredReebGraph`, coarsening, `coorbit_w1` / `tlb` / `fgw`, Flow-Area Barcode |
| Time-series tracking & means | `VectorFieldSeries`, `track_measured_series`, `mpcot_barycenter`, `mpcot_geodesic` | Frame interpolation, FGW merge/split tracking, Fréchet means, geodesics |
| Operators & neural models | `build_koopman_generator_scharr`, `vectorfield.hnn` | Sparse Koopman generator; optional PyTorch HNN with boundary normals |

---

## Conventions & Scope

- **Coordinates and array layout**: physical points are `(x, y)`, velocity components are `(u, v)`, and arrays have shape `(ny, nx, 2)` indexed as `values[j, i, :]` at `(grid.x[i], grid.y[j])`.
- **Hamiltonian sign convention**: $`(u, v) = (\partial H/\partial y,\; -\partial H/\partial x)`$ throughout the library.
- **Explicit discrete assumptions**: graph adjacency (`axial`, `eight`) is kept separate from PL triangulations (`pl-main`, `pl-anti`); `natural_helmholtz_hodge_decomposition` requires uniform cropped rectangles; `DiskPCOT` targets single-saddle Morse disks; separatrix tracing records unresolved branch stop reasons rather than silently discarding them.

---

## Notebooks, CLI, and Documentation

### Tutorial Notebooks ([`notebook/`](notebook/README.md))

| Notebook | Contents |
| --- | --- |
| [`01_basics_io_and_visualization.ipynb`](notebook/01_basics_io_and_visualization.ipynb) | `Grid2D`, `VectorField2D`, gradient/Hamiltonian fields, Duffing flow, synthetic velocity CSV I/O, LIC, RBF interpolation |
| [`02_hhd_transport_and_flow_graphs.ipynb`](notebook/02_hhd_transport_and_flow_graphs.ipynb) | Periodic FFT HHD, open-boundary Natural HHD, point-cloud & semidiscrete OT, directed flow graphs |
| [`03_topology_and_cot.ipynb`](notebook/03_topology_and_cot.ipynb) | Equilibria, separatrices, planar COT, `ScalarTopology` adjacencies, `DiskPCOT`, PsiClone interchange, PCOT series |
| [`04_measured_pcot.ipynb`](notebook/04_measured_pcot.ipynb) | Flow-Area Barcode, $`\Delta h \times A_{\mathrm{eff}}`$ diagram, 5-well counterexample, MPCOT on a synthetic wake, 2D NS torus tracking, FGW interpolation |
| [`05_koopman_and_hnn.ipynb`](notebook/05_koopman_and_hnn.ipynb) | Sparse Scharr Koopman eigenfunctions (Van der Pol) and optional PyTorch HNN reconstruction |

### CLI & Detailed Guides

- **CLI tools**: `vectorfield-planar` (JSON velocity/planar COT commands) and `vectorfield-disk` (disk COT words, sections, distances, and SVG bars).
- **Guides with Python examples**
  - [`docs/topology.md`](docs/topology.md) — Velocity/scalar topology, `DiskPCOT`, and Measured PCOT
  - [`docs/measured-pcot.md`](docs/measured-pcot.md) — Pushforward area, stability bounds, and the effect of spikes and pruning
  - [`docs/design.md`](docs/design.md) — Data model, numerical discretization, and benchmarks
  - [`docs/open-hhd.md`](docs/open-hhd.md) — Open-boundary Natural Helmholtz–Hodge decomposition
  - [`docs/field-files.md`](docs/field-files.md) — External CSV/RAW I/O and LIC
  - [`docs/transport-and-flow-graphs.md`](docs/transport-and-flow-graphs.md) — Semidiscrete OT and directed flow graphs
  - [`docs/pcot-series.md`](docs/pcot-series.md) — `DiskPCOT` time series, PsiClone words, and simplification

---

## Tests & Benchmarks

```sh
python -m pytest -q
python benchmarks/benchmark_analysis.py --repeats 7
```

[`benchmarks/benchmark_analysis.py`](benchmarks/benchmark_analysis.py) checks outputs and measures timings for RBF interpolation, FFT HHD, Koopman assembly, equilibrium search, LIC, and $`H_0`$ persistence.

---

## References & License

Licensed under the [MIT License](LICENSE).

### COT, Streamline Topology, and Reeb Graphs

- T. Yokoyama and T. Sakajo, *Word representation of streamline topologies for structurally stable vortex flows in multiply connected domains*, *Proceedings of the Royal Society A* **469**(2150), 20120558 (2013). DOI: [10.1098/rspa.2012.0558](https://doi.org/10.1098/rspa.2012.0558)
- T. Sakajo and T. Yokoyama, *Tree representations of streamline topologies of structurally stable 2D incompressible flows*, *IMA Journal of Applied Mathematics* **83**(3), 380–411 (2018). DOI: [10.1093/imamat/hxy005](https://doi.org/10.1093/imamat/hxy005)
- T. Uda, T. Yokoyama, and T. Sakajo, *Algorithms converting streamline topologies for 2D Hamiltonian vector fields using Reeb graphs and persistent homology* (in Japanese), *Transactions of the Japan Society for Industrial and Applied Mathematics* **29**(2), 187–224 (2019). DOI: [10.11540/jsiamt.29.2_187](https://doi.org/10.11540/jsiamt.29.2_187)
- T. Sakajo and T. Yokoyama, *Discrete representations of orbit structures of flows for topological data analysis*, *Discrete Mathematics, Algorithms and Applications* **15**(06), 2250143 (2023). DOI: [10.1142/S1793830922501439](https://doi.org/10.1142/S1793830922501439) · [arXiv:2010.13434](https://arxiv.org/abs/2010.13434)
- T. Uda, *Stability of Reeb ordering by interleaving distance*, Jxiv preprint (2023). DOI: [10.51094/jxiv.519](https://doi.org/10.51094/jxiv.519)
- M. Kimura, T. Matsumoto, T. Sakajo, H. Takeuchi, and T. Yokoyama, *Topological vortex identification for two-dimensional turbulent flows in doubly periodic domains*, *Physica D: Nonlinear Phenomena* **488**, 135099 (2026). DOI: [10.1016/j.physd.2025.135099](https://doi.org/10.1016/j.physd.2025.135099) · [arXiv:2410.20010](https://arxiv.org/abs/2410.20010)
- T. Sakajo, T. Matsumoto, S. Kaji, T. Yokoyama, and T. Uda, *Topological flow data analysis for transient flow patterns: a graph-based approach* (2025). [arXiv:2502.00664](https://arxiv.org/abs/2502.00664)
- U. Bauer, X. Ge, and Y. Wang, *Measuring distance between Reeb graphs*, *Proceedings of the 30th Annual Symposium on Computational Geometry (SoCG 2014)*, pp. 464–473 (2014). DOI: [10.1145/2582112.2582169](https://doi.org/10.1145/2582112.2582169) · [arXiv:1307.2839](https://arxiv.org/abs/1307.2839)

### Helmholtz–Hodge Decomposition and Optimal Transport

- H. Bhatia, V. Pascucci, and P.-T. Bremer, *The Natural Helmholtz–Hodge Decomposition for Open-Boundary Flow Analysis*, *IEEE Transactions on Visualization and Computer Graphics* **20**(11), 1566–1578 (2014). DOI: [10.1109/TVCG.2014.2312012](https://doi.org/10.1109/TVCG.2014.2312012)
- F. Mémoli, *Gromov–Wasserstein distances and the metric approach to object matching*, *Foundations of Computational Mathematics* **11**(4), 417–487 (2011). DOI: [10.1007/s10208-011-9093-5](https://doi.org/10.1007/s10208-011-9093-5)
- G. Peyré and M. Cuturi, *Computational Optimal Transport*, *Foundations and Trends in Machine Learning* **11**(5–6), 355–607 (2019). DOI: [10.1561/2200000073](https://doi.org/10.1561/2200000073) · [arXiv:1803.00567](https://arxiv.org/abs/1803.00567)
- T. Vayer, N. Courty, R. Tavenard, L. Chapel, and R. Flamary, *Optimal transport for structured data with application on graphs*, *Proceedings of Machine Learning Research (ICML 2019)* **97**, 6275–6284 (2019). [arXiv:1805.09114](https://arxiv.org/abs/1805.09114)
- T. Vayer, L. Chapel, R. Flamary, R. Tavenard, and N. Courty, *Fused Gromov–Wasserstein distance for structured objects*, *Algorithms* **13**(9), 212 (2020). DOI: [10.3390/a13090212](https://doi.org/10.3390/a13090212) · [arXiv:1811.02834](https://arxiv.org/abs/1811.02834)
- S. Chowdhury and T. Needham, *Gromov–Wasserstein averaging in a Riemannian framework*, *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW 2020)*, pp. 3676–3684 (2020). DOI: [10.1109/CVPRW50498.2020.00429](https://doi.org/10.1109/CVPRW50498.2020.00429) · [arXiv:1910.04308](https://arxiv.org/abs/1910.04308)
