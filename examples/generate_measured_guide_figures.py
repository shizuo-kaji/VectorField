"""Reproduce the figures in docs/measured-pcot.md from two small examples."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from vectorfield import Grid2D, ScalarTopology
from vectorfield.topology import (
    WeightedDomain,
    coorbit_w1_distance,
    mpcot_fgw_distance,
    raw_graph_to_measure_network,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK = "#21354a"
TEAL = "#00766f"
ORANGE = "#ba541b"
PALE = "#edf1f3"


def area_figure():
    grid = Grid2D(np.linspace(-2.5, 2.5, 101), np.linspace(-1.5, 1.5, 61))
    x, y = np.meshgrid(grid.x, grid.y)
    broad = ((x + 1) / 0.9) ** 2 + (y / 0.8) ** 2 - 1
    narrow = ((x - 1) / 0.55) ** 2 + (y / 0.5) ** 2 - 1
    heights = np.minimum(np.minimum(broad, narrow), 0)
    reeb = ScalarTopology(grid, adjacency="pl-main").measured_pcot(heights, weights="area")
    arcs = sorted(reeb.arcs, key=lambda a: reeb.arc_mass(a.arc_id), reverse=True)
    broad_arc, narrow_arc = arcs
    assert broad_arc.hi == narrow_arc.hi
    plateau = reeb.nodes[broad_arc.hi]
    masses = [reeb.arc_mass(a.arc_id) for a in arcs]
    np.testing.assert_allclose(sum(masses) + plateau.own_mass, 1)

    fig, (field, graph) = plt.subplots(
        1, 2, figsize=(9.2, 3.5), width_ratios=(1.38, 1), layout="constrained"
    )
    field.set_facecolor(PALE)
    field.set_title("Two level contours at the same height", loc="left")
    for well, color, center, name in (
        (broad, TEAL, -1, "Broad well"), (narrow, ORANGE, 1, "Narrow well")
    ):
        field.contourf(x, y, well, levels=[-1.01, 0], colors=[color], alpha=0.16)
        field.contour(x, y, well, levels=[-0.5], colors=[color], linewidths=2.4)
        field.plot(center, 0, "o", color=color, markersize=4)
        field.text(center, -1.12, name, ha="center", color=color, weight="bold")
    field.text(-2.32, 1.18, "Flat exterior   h = 0", color=INK)
    field.set(aspect="equal", xlabel="x", ylabel="y", xticks=[-2, -1, 0, 1, 2], yticks=[-1, 0, 1])

    graph.set_title("Area carried by the Reeb graph", loc="left")
    graph.axhline(-0.5, color="#798997", lw=1, ls="--", zorder=0)
    for arc, mass, lane, color, align in zip(
        arcs, masses, (-0.56, 0.56), (TEAL, ORANGE), ("right", "left")
    ):
        leaf = reeb.nodes[arc.lo]
        graph.plot([lane, lane, 0], [leaf.height, -0.22, plateau.height],
                   lw=75 * mass, color=color, solid_capstyle="round")
        graph.scatter(lane, leaf.height, color=color, edgecolor="white", s=45, zorder=3)
        graph.scatter(lane, -0.5, facecolor="white", edgecolor=color, linewidth=1.8, s=50, zorder=3)
        graph.text(lane, -0.65, f"{mass:.1%}  " if align == "right" else f"  {mass:.1%}",
                   ha=align, va="center", color=color, weight="bold")
    graph.scatter(0, plateau.height, color=INK, s=85, zorder=4)
    graph.text(0, 0.095, f"{plateau.own_mass:.1%} at the plateau", ha="center", weight="bold")
    graph.set(xlim=(-1.13, 1.13), ylim=(-1.12, 0.22), ylabel="Height h",
              yticks=[-1, -0.5, 0], xticks=[], xlabel="Branch width represents area")
    graph.spines["bottom"].set_visible(False)
    fig.savefig(DOCS / "measured-pcot-area.png", dpi=180)
    plt.close(fig)


def stability_figure():
    edges = ((0, 1), (1, 2), (1, 3))
    domain = WeightedDomain(4, edges, (), np.full(4, 0.25), 1.0, frozenset(), "graph")
    heights = np.array([0., 1., 2., 1.])
    reference = raw_graph_to_measure_network(domain, heights)

    def perturbed(epsilon):
        return raw_graph_to_measure_network(domain, heights + [0, 0, 0, epsilon])

    epsilons = np.linspace(0, 0.4, 9)
    coorbit, gw = [], []
    for eps in epsilons:
        network = perturbed(eps)
        coorbit.append(0.5 * coorbit_w1_distance(reference, network))
        lower, upper = mpcot_fgw_distance(reference, network, alpha=0, p=2, return_bounds=True)
        np.testing.assert_allclose(lower, upper, atol=1e-10)
        gw.append(upper)

    fig, (twig, matrix, plot) = plt.subplots(
        1, 3, figsize=(11.2, 3.5), width_ratios=(0.94, 1, 1.45), layout="constrained"
    )
    twig.set_title("Raise one vertex", loc="left")
    xy = np.array([[0, 0], [1, 0], [2, 0], [1, 1.13]])
    for i, j in edges:
        twig.plot(*xy[[i, j]].T, color="#80929b", lw=2.4, zorder=0)
    for i, (x, y) in enumerate(xy):
        color = ORANGE if i == 3 else INK
        twig.scatter(x, y, s=360, color=color)
        twig.text(x, y, str(i), ha="center", va="center", color="white", weight="bold")
        label = "1 + ε" if i == 3 else f"{heights[i]:.0f}"
        twig.text(x, y + (0.29 if i == 3 else -0.31), f"h = {label}",
                  ha="center", va="center", color=color)
    twig.set(xlim=(-0.35, 2.35), ylim=(-0.6, 1.72), aspect="equal")
    twig.axis("off")

    change = perturbed(0.2).W - reference.W
    matrix.imshow(change, cmap=ListedColormap([PALE, TEAL]), vmin=0, vmax=0.2)
    for (i, j), v in np.ndenumerate(change):
        matrix.text(j, i, f"+{v:.1f}" if v > 0 else "0", ha="center", va="center",
                    color="white" if v > 0 else "#697b86")
    matrix.set(xticks=range(4), yticks=range(4), xlabel="Vertex j", ylabel="Vertex i")
    matrix.set_title("Change in band span\nat ε = 0.2", loc="left")

    plot.set_title("Distances shrink with the perturbation", loc="left")
    plot.plot(epsilons, epsilons / 2, "--", color=INK, label="Input bound  ε/2")
    plot.plot(epsilons, gw, "-o", ms=4, color=TEAL, label="TLB₂ = GW₂")
    plot.plot(epsilons, coorbit, "-s", ms=4, color=ORANGE, label="½ Co-Orbit W₁")
    plot.set(xlabel="Height change ε", ylabel="Distance", xlim=(0, 0.41), ylim=(0, 0.21),
             yticks=[0, 0.05, 0.1, 0.15, 0.2])
    plot.grid(axis="y", color="#dce3e6", lw=0.8)
    plot.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(DOCS / "measured-pcot-stability.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlepad": 10, "text.color": INK, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    area_figure()
    stability_figure()
