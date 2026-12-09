"""Plot streamlines and a LIC texture from a CSV on the local filesystem."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from vectorfield import Grid2D, plot_lic, plot_vector_field, read_field_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("data") / "synthetic_vortex.csv",
        help="Path to an x,y,u,v table (default: bundled synthetic vortex).",
    )
    parser.add_argument("--output", type=Path, help="Save a figure instead of opening a window.")
    args = parser.parse_args()
    field = read_field_csv(args.csv)
    # Sample on square-ish display pixels while preserving the source coordinate axes.
    x, y = field.grid.x, field.grid.y
    px, py = field.grid.periods
    width = px or (x[-1] - x[0])
    height = py or (y[-1] - y[0])
    scale = 256 / max(width, height)
    display = Grid2D(
        np.linspace(
            x[0], x[0] + width if px else x[-1], max(3, round(scale * width)), endpoint=px is None
        ),
        np.linspace(
            y[0], y[0] + height if py else y[-1], max(3, round(scale * height)), endpoint=py is None
        ),
        periods=field.grid.periods,
        boundary=field.grid.boundary,
    )
    sampled = field.sample_grid(display)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    plot_vector_field(field, ax=axes[0], title="Velocity", cmap="viridis")
    plot_lic(
        sampled, ax=axes[1], seed=17, norm=Normalize(0.35, 0.65), title="Line integral convolution"
    )
    if args.output:
        fig.savefig(args.output, dpi=150)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
