"""Rebuild the grid, open-boundary decomposition, and transport guide figures."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

from vectorfield import (
    Grid2D,
    VectorField2D,
    natural_helmholtz_hodge_decomposition,
    projected_flow_graph,
    read_field_csv,
    semidiscrete_transport,
)

ROOT = Path(__file__).resolve().parents[1]
INK = "#233a50"
TEAL = "#107c79"
BLUE = "#345c96"


def save(fig, name):
    fig.savefig(ROOT / "docs" / name, dpi=160, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def periodic_grid():
    grid = Grid2D([0, 1, 3], [0, 2], periods=(5, None))
    field = VectorField2D(np.ones(grid.shape), np.zeros(grid.shape), grid=grid)
    graph = projected_flow_graph(field)
    fig, ax = plt.subplots(figsize=(8.0, 2.9))
    ax.set(xlim=(-0.4, 5.58), ylim=(-0.75, 2.85), xlabel="Physical x", ylabel="Physical y")
    ax.set_xticks([0, 1, 3, 5])
    ax.set_yticks(grid.y)
    ax.axvline(5, ls="--", lw=1, color="#b6c3cc", zorder=0)
    ax.text(5, 2.56, "periodic copy", ha="center", color=INK, fontsize=9)
    nx = len(grid.x)
    for j, (y, color) in enumerate(zip(grid.y, (BLUE, TEAL))):
        for i, x in enumerate(grid.x):
            node = j * nx + i
            nbr = j * nx + (i + 1) % nx
            rate = graph.rates[node, nbr]
            x_next = grid.x[i + 1] if i + 1 < nx else grid.x[0] + grid.periods[0]
            ax.annotate("", (x_next, y), (x, y), arrowprops={
                "arrowstyle": "-|>", "color": color, "lw": 1.8, "shrinkA": 12, "shrinkB": 12,
            })
            ax.text((x + x_next) / 2, y + 0.18, f"rate {rate:g}", ha="center", color=color)
            ax.scatter(x, y, s=320, color=color, zorder=3)
            ax.text(x, y, str(node), ha="center", va="center", color="white", weight="bold")
        ax.scatter(5, y, s=320, facecolor="white", edgecolor=color, linewidth=1.5, zorder=3)
        ax.text(5, y, str(j * nx), ha="center", va="center", color=color, weight="bold")
    save(fig, "periodic-grid.png")


def wake_decomposition():
    wake = read_field_csv(ROOT / "examples" / "data" / "synthetic_wake.csv")
    parts = natural_helmholtz_hodge_decomposition(wake)
    panels = [
        ("Input velocity", wake), ("Hamiltonian component", parts.hamiltonian),
        ("Gradient component", parts.gradient), ("Harmonic residual", parts.harmonic),
    ]
    x, y = np.meshgrid(wake.grid.x, wake.grid.y)
    cmap = LinearSegmentedColormap.from_list("speed", ["#f5f9fc", "#9fd5d2", "#428b9d", "#264268"])
    norm = Normalize(0, max(np.hypot(f.u, f.v).max() for _, f in panels))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.3), sharex=True, sharey=True, layout="constrained")
    for ax, (label, f) in zip(axes.flat, panels):
        speed = np.hypot(f.u, f.v)
        image = ax.pcolormesh(x, y, speed, shading="gouraud", norm=norm, cmap=cmap, rasterized=True)
        stride = np.s_[::2, ::2]
        ax.quiver(x[stride], y[stride], f.u[stride], f.v[stride], color=INK,
                  angles="xy", scale_units="xy", scale=2.6, width=0.004, minlength=0)
        ax.set(xlim=(0, 8), ylim=(-2, 2), aspect="equal", xticks=[0, 2, 4, 6, 8], yticks=[-2, 0, 2])
        ax.set_title(label, loc="left", weight="bold", fontsize=12)
        ax.set_title(f"RMS {np.sqrt(np.mean(speed**2)):.3f}", loc="right", fontsize=9, color="#4f647a")
    for ax in axes[-1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    fig.colorbar(image, ax=axes, label="Speed", shrink=0.75, pad=0.025)
    save(fig, "synthetic-wake-hhd.png")


def transport_cells():
    grid = Grid2D([0, 1, 2], [0, 1])
    plan = semidiscrete_transport(grid, [[0, 0.5], [2, 0.5]], masses=[1, 3])
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    for k, (cell, tone) in enumerate(zip(plan.cells, ("#c5e8df", "#dfe6f5"))):
        ax.fill(*cell.T, color=tone, ec="#5c7184", linewidth=1.1)
        cx, cy = plan.centroids[k]
        target = plan.sites[k]
        ax.annotate("", target, (cx, cy), arrowprops={
            "arrowstyle": "-|>", "color": INK, "lw": 1.8, "shrinkA": 6, "shrinkB": 6,
        })
        ax.scatter(cx, cy, marker="x", color=INK, s=58, zorder=3)
        ax.scatter(*target, color=INK, s=46, zorder=3)
        ax.text(cx, 0.82, f"{plan.masses[k]:.0%}", ha="center", weight="bold", color=INK)
    ax.set(aspect="equal", xlim=(-0.10, 2.1), ylim=(-0.04, 1.04), xlabel="x", ylabel="y",
           xticks=[0, 0.5, 1, 1.5, 2], yticks=[0, 0.5, 1])
    ax.spines[["left", "bottom"]].set_visible(False)
    save(fig, "transport-cells.png")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 10.5, "font.family": "DejaVu Sans", "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#c5d0da", "xtick.color": INK,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    })
    periodic_grid()
    wake_decomposition()
    transport_cells()
