"""Two wells viewed as scalar observations and as sampled Hamiltonian velocities."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vectorfield import (
    Grid2D,
    ScalarTopology,
    VectorField2D,
    VelocityTopology,
    plot_persistence_diagram,
    plot_scalar_field,
    plot_separatrices,
    plot_vector_field,
)


def main(output=None):
    grid = Grid2D(np.linspace(-2, 2, 33), np.linspace(-1.5, 1.5, 33))
    x, y = np.meshgrid(grid.x, grid.y)
    h = 0.25 * (x**2 - 1) ** 2 + 0.5 * y**2
    field = VectorField2D(y, x - x**3, grid=grid)
    graph = ScalarTopology(grid, adjacency="axial")
    persistence = graph.persistence(h)
    flow = VelocityTopology(field)
    traces = flow.connections()
    word = flow.planar_cot().word(abbreviated=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), layout="constrained")
    plot_scalar_field(
        h,
        grid=grid,
        ax=axes[0],
        cmap="viridis",
        levels=[0.1, 0.25, 0.5, 1, 2],
        title="Sampled Hamiltonian",
        colorbar=True,
    )
    axes[0].figure.axes[-1].set_ylabel("H")
    plot_vector_field(field, ax=axes[1], cmap="Blues", colorbar=False, density=0.7)
    plot_separatrices(traces, ax=axes[1], title="Saddle connections", legend=False)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=2)
    plot_persistence_diagram(persistence, ax=axes[2], title="Sublevel persistence")
    axes[2].legend(loc="lower right", fontsize=8)
    print(f"{len(traces.connections)} homoclinic connections; COT word {word}")
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the figure to this path.")
    main(parser.parse_args().output)
