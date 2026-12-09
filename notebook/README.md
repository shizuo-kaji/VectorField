# VectorField tutorials

Notebooks 01–04 and the Koopman section of notebook 05 use the core NumPy, SciPy, and Matplotlib dependencies. Install Jupyter to run them. The Hamiltonian neural network section of notebook 05 also uses PyTorch and OpenCV.

```sh
python -m pip install -e ".[notebook]"        # Tutorials and the Koopman example
python -m pip install -e ".[notebook,hnn]"    # Include the neural network example
```

| Notebook | Topics |
| --- | --- |
| [01. Basics, I/O, and visualization](01_basics_io_and_visualization.ipynb) | `Grid2D`, `VectorField2D`, gradient and Hamiltonian fields, Duffing flow, velocity CSVs, line integral convolution, and local RBF interpolation of scattered data |
| [02. Helmholtz–Hodge decomposition, transport, and flow graphs](02_hhd_transport_and_flow_graphs.ipynb) | Periodic FFT decomposition, Natural HHD of a synthetic wake with open boundaries, point-cloud assignment, semidiscrete transport with Laguerre cells, and directed flow graphs |
| [03. Topology and COT](03_topology_and_cot.ipynb) | Duffing equilibria, separatrices, and planar COT words. Scalar-field adjacency, $`H_0`$ persistence diagrams, band connectivity, and Reeb posets. `DiskPCOT`, PsiClone words, simplification, and time-series summaries. |
| [04. Measured PCOT](04_measured_pcot.ipynb) | Pushforward area measures, Flow-Area Barcodes, $`\Delta h \times A_{\mathrm{eff}}`$ diagrams, excess-volume coarsening, the five-well example, a synthetic wake, vortex tracking on the torus, and FGW coupling interpolation |
| [05. Koopman eigenfunctions and Hamiltonian neural networks](05_koopman_and_hnn.ipynb) | Van der Pol eigenfunctions and constrained approximate invariants, plus Hamiltonian reconstruction from partial observations and boundary-normal constraints |

Explore measured PCOT in your browser with the [interactive demo](https://shizuo-kaji.github.io/VectorField/). You can also [run the demo locally](../README.md#interactive-web-demo).
