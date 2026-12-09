"""Reproducible ribbon examples, exact JSON, and optional scientific figures.

Run with --data-only for a dependency-free report. Matplotlib/NumPy are used
only for rendering. Curve samples and numerical polynomial roots below draw
known analytic level sets; they never determine ribbon or orbit incidence.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

from ..ribbon_graph import RibbonGraph
from ..ribbon_orbit import RibbonOrbitTree, validate_morse_boundary_sides
from .ribbon import doublewell_example, interleaved_bouquet, triplewell_example

INK = "#20324a"
MUTED = "#64748b"
COLORS = ("#3979bd", "#d38a25", "#9864ad")
UPPER = "#158c7a"


def _cycles_text(cycles) -> str:
    return " ".join("(" + " ".join(map(str, c)) + ")" for c in cycles)


def example_report() -> dict:
    examples = [doublewell_example(), triplewell_example()]
    report = {
        "schema": "ribbon-demo-v1",
        "status": "exact analytic structural prototype; no stable ribbon distance",
        "examples": [e.to_dict() for e in examples],
        "checks": [],
        "compact_records": [e.orbit.compact_records() for e in examples],
    }
    for e in examples:
        restored = RibbonOrbitTree.from_dict(json.loads(json.dumps(e.orbit.to_dict())))
        error = max(abs(e.hamiltonian(x, y) - float(e.tree.heights[e.orbit.fibers[0].vertex]))
                    for points in e.separatrices(1001).values() for x, y in points)
        try:
            decoded = restored.decode_interior_word()
        except ValueError:
            decoded = None
        report["checks"].append({
            "lossless_roundtrip": restored == e.orbit,
            "max_drawn_separatrix_height_residual": error,
            "restricted_interior_word": decoded,
            "word_scope": "binary disk multiwell only; simultaneous nonbinary fiber is retained without a guessed word",
            "surface_components": [c.to_dict() for c in e.ribbon.surface_components()],
        })
    contrast = interleaved_bouquet()
    try:
        validate_morse_boundary_sides(contrast, (1,))
    except ValueError:
        rejected = True
    else:
        rejected = False
    report["rotation_contrast"] = {
        "ribbon": contrast.to_dict(),
        "surface_components": [c.to_dict() for c in contrast.surface_components()],
        "morse_side_assignment_rejected": rejected,
        "scope": "abstract ribbon contrast, not a Hamiltonian Morse-saddle example",
    }
    # A star supplies a disk patch. One saddle of the triplewell supplies
    # an annulus patch with two external ports; the handle is abstract only.
    star = RibbonGraph((1, 0, 3, 2, 5, 4), (0, 2, 4, 3, 1, 5))
    patches = [star.summarize_patch((1,)), examples[1].ribbon.summarize_patch((0,)),
               contrast.summarize_patch((0,))]
    report["patches"] = {name: p.to_dict() for name, p in zip(("disk", "annulus", "handle"), patches)}
    return report


def _level_curves(example, height, np):
    """Draw y=+-sqrt(2(h-V(x))) between real polynomial endpoints."""
    if len(example.tree.heights) == 4:
        coefficients = (1, 0, -2, 0, 1 - 4 * height)
    else:
        coefficients = (1, 0, -6, 0, 9, 0, -8 * height)
    roots = sorted(r.real for r in np.roots(coefficients) if abs(r.imag) < 1e-8)
    for low, high in itertools.pairwise(roots):
        if example.hamiltonian((low + high) / 2, 0) >= height:
            continue
        t = np.linspace(0, np.pi, 401)
        x = low + (high - low) * (1 - np.cos(t)) / 2
        y = np.sqrt(np.maximum(0, 2 * (height - example.hamiltonian(x, 0))))
        yield x, y


def _flow_panel(ax, example, np):
    double = len(example.tree.heights) == 4
    centers = (-1, 1) if double else (-math.sqrt(3), 0, math.sqrt(3))
    saddles = (0,) if double else (-1, 1)
    hs = .25 if double else .5
    levels = (.035, .09, .16, .225, .34, .52, .78, 1) if double else (.04, .13, .27, .43, .57, .76, 1)
    for x, y in _level_curves(example, hs * .999, np):
        index = min(range(len(centers)), key=lambda i: abs((x[0] + x[-1]) / 2 - centers[i]))
        ax.fill(np.r_[x, x[::-1]], np.r_[y, -y[::-1]], color=COLORS[index], alpha=.12, lw=0)
    for h in levels:
        for x, y in _level_curves(example, h, np):
            index = min(range(len(centers)), key=lambda i: abs((x[0] + x[-1]) / 2 - centers[i]))
            color = COLORS[index] if h < hs else UPPER
            ax.plot(x, y, color=color, lw=.9, alpha=.8)
            ax.plot(x, -y, color=color, lw=.9, alpha=.8)
    for points in example.separatrices().values():
        x, y = np.array(points).T
        ax.plot(x, y, color=INK, lw=2)
    xmax = 1.86 if double else 2.15
    x, y = np.meshgrid(np.linspace(-xmax, xmax, 25), np.linspace(-1.3, 1.3, 15))
    u, v = example.vector_field(x, y)
    speed = np.hypot(u, v)
    mask = (example.hamiltonian(x, y) < .94) & (speed > .08)
    ax.quiver(x[mask], y[mask], u[mask] / speed[mask], v[mask] / speed[mask],
              color=MUTED, alpha=.55, width=.003, scale=31, pivot="mid")
    ax.scatter(centers, [0] * len(centers), c=COLORS[:len(centers)], s=38, zorder=5)
    ax.scatter(saddles, [0] * len(saddles), c=INK, marker="X", s=45, zorder=6)
    ax.set(xlim=(-xmax, xmax), ylim=(-1.5, 1.5), xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    ax.text(.02, .97, "black: exact critical level", transform=ax.transAxes, va="top", color=INK, fontsize=9)


def _fiber_panel(ax, example, np):
    from matplotlib.patches import Circle, Wedge
    double = len(example.tree.heights) == 4
    saddles = (0,) if double else (-1, 1)
    for points in example.separatrices(601).values():
        x, y = np.array(points).T
        ax.plot(x, y, color=INK, lw=5, solid_capstyle="round", zorder=1)
        j = len(points) // 3
        ax.annotate("", xy=points[j + 10], xytext=points[j - 10],
                    arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 1.2}, zorder=2)
    sides = example.orbit.boundary_sides(example.orbit.fibers[0])
    boundary_of = {d: i for i, cycle in enumerate(example.ribbon.boundary_cycles()) for d in cycle}
    for vi, cx in enumerate(saddles):
        # Dart order is NW, SW, SE, NE at each actual saddle.
        for j, angle in enumerate((135, 225, 315, 405)):
            d = 4 * vi + j
            side = sides[boundary_of[example.ribbon.alpha[d]]]
            ax.add_patch(Wedge((cx, 0), .235, angle, angle + 90,
                              color=UPPER if side == 1 else "#a8bed8", alpha=.8, zorder=3))
            rad = math.radians(angle)
            ax.text(cx + .33 * math.cos(rad), .33 * math.sin(rad), str(d),
                    ha="center", va="center", weight="bold", color=INK, fontsize=11,
                    bbox={"boxstyle": "circle,pad=.12", "fc": "white", "ec": "none"}, zorder=5)
        ax.add_patch(Circle((cx, 0), .035, color=INK, zorder=4))
    ax.set_aspect("equal")
    ax.set(xlim=(-1.8, 1.8) if double else (-2.12, 2.12),
           ylim=(-1.35, 1.35) if double else (-1.68, 1.35))
    ax.axis("off")
    ax.text(.5, .98, "numbers: half-edges in CCW order", transform=ax.transAxes,
            ha="center", va="top", color=MUTED, fontsize=9)
    ax.text(.5, .12, r"$\sigma$: " + _cycles_text(example.ribbon.vertex_cycles()),
            transform=ax.transAxes, ha="center", color=INK, fontsize=10)
    ax.text(.5, .035, r"$\phi=\sigma\alpha$: " + _cycles_text(example.ribbon.boundary_cycles()),
            transform=ax.transAxes, ha="center", color=INK, fontsize=10)


def _bands_panel(ax, example):
    n = len(example.tree.heights) - 2
    hs = float(example.tree.heights[n])
    cap = float(example.tree.heights[-1])
    names = ["L", "R"] if n == 2 else ["L", "M", "R"]
    outer_x = n + .25
    for i, name in enumerate(names):
        ax.plot([i, i], [0, hs], color=COLORS[i], lw=10, solid_capstyle="butt")
        ax.scatter([i], [0], color=COLORS[i], s=45, zorder=4)
        ax.text(i, -.075, name, color=COLORS[i], ha="center", weight="bold")
    ax.plot([0, outer_x], [hs, hs], color=INK, lw=1.4)
    ax.plot([outer_x, outer_x], [hs, cap], color=UPPER, lw=10, solid_capstyle="butt")
    ax.plot([outer_x - .12, outer_x + .12], [cap, cap], color=INK, lw=2)
    ax.text(outer_x, -.075, "O", color=UPPER, ha="center", weight="bold")
    ax.text(outer_x - .16, (cap + hs) / 2, "outer band", rotation=90, ha="right", va="center", color=UPPER, fontsize=9)
    ax.text((n - 1) / 2, hs + .08, f"one critical fiber\n{n-1} saddle{'s' if n > 2 else ''} / {n+1} attachments",
            ha="center", va="bottom", fontsize=10, color=INK)
    ax.set(xlim=(-.5, outer_x + .5), ylim=(-.13, cap + .12), ylabel="Hamiltonian H", xticks=[],
           yticks=[0, hs, cap], yticklabels=["0", "1/4" if n == 2 else "1/2", str(int(cap))])
    for edge in ("top", "right", "bottom"):
        ax.spines[edge].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", lw=.6)
    ax.text(.5, -.10, "intervals = regular-orbit height ranges", transform=ax.transAxes,
            ha="center", fontsize=9, color=MUTED)


def render_flow_examples(output: Path, plt, np):
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.1), gridspec_kw={"width_ratios": [1.15, 1.12, .85]})
    fig.subplots_adjust(left=.055, right=.97, top=.87, bottom=.08, hspace=.4, wspace=.29)
    fig.suptitle("From a Hamiltonian flow to ribbon structure and compact orbit bands", x=.055,
                 ha="left", y=.97, fontsize=18, color=INK, weight="bold")
    fig.text(.055, .923, "Analytic topology is exact. Samples are used only to draw curves; no topology is inferred by interpolation.",
             color=MUTED, fontsize=10)
    for row, example in enumerate((doublewell_example(), triplewell_example())):
        _flow_panel(axes[row, 0], example, np)
        _fiber_panel(axes[row, 1], example, np)
        _bands_panel(axes[row, 2], example)
        equation = r"$H=(x^2-1)^2/4+y^2/2$" if row == 0 else r"$H=(x^3-3x)^2/8+y^2/2$"
        for ax, title in zip(axes[row], (f"{row+1}A  Flow   " + equation,
                                      f"{row+1}B  Inside the critical fiber",
                                      f"{row+1}C  Attached orbit bands")):
            ax.set_title(title, loc="left", fontsize=11, color=INK, pad=14, weight="bold")
    fig.text(.055, .018, "L / M / R: inner periodic bands. O: outer band.  The lower example retains TWO saddles inside ONE Reeb vertex.",
             color=INK, fontsize=10)
    _save(fig, output / "ribbon_flow_examples", plt)


def render_rotation_contrast(output: Path, plt, np):
    from matplotlib.patches import Circle, FancyArrowPatch
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.8))
    fig.subplots_adjust(left=.055, right=.97, top=.79, bottom=.22, wspace=.3)
    fig.suptitle("Same abstract graph, different cyclic order", fontsize=19, color=INK, weight="bold", y=.96)
    fig.text(.5, .89, "One vertex, two loops; the edge pairs are always (0 1) and (2 3).", ha="center", color=MUTED)
    for ax, graph, title in zip(axes, (doublewell_example().ribbon, interleaved_bouquet()),
                                ("Planar critical fiber", "Interleaved rotation: abstract contrast")):
        rotation, = graph.vertex_cycles()
        positions = {d: (math.cos(math.radians(135 + 90 * i)), math.sin(math.radians(135 + 90 * i)))
                     for i, d in enumerate(rotation)}
        ax.add_patch(Circle((0, 0), 1, fc="#f2f5f9", ec=INK, lw=2))
        for a, b, color in ((0, 1, COLORS[0]), (2, 3, COLORS[1])):
            xa, ya = positions[a]; xb, yb = positions[b]
            ax.plot([xa, xb], [ya, yb], color=color, lw=7, alpha=.85, solid_capstyle="round")
        for d, (x, y) in positions.items():
            ax.text(1.24 * x, 1.24 * y, str(d), ha="center", va="center", color=INK, fontsize=16, weight="bold")
        ax.add_patch(FancyArrowPatch((.3, 1.16), (-.3, 1.16), connectionstyle="arc3,rad=.17",
                                    arrowstyle="-|>", mutation_scale=13, color=MUTED))
        c, = graph.surface_components()
        ax.text(0, -1.52, f"boundary circles: {c.boundary_count}     genus: {c.genus}", ha="center", color=INK, fontsize=13, weight="bold")
        ax.text(0, -1.84, r"$\phi$: " + _cycles_text(graph.boundary_cycles()), ha="center", color=MUTED, fontsize=11)
        ax.set_title(title, fontsize=12, color=INK, pad=7)
        ax.set(xlim=(-2, 2), ylim=(-1.95, 1.45)); ax.set_aspect("equal"); ax.axis("off")
    fig.text(.055, .105, "Chord diagram: marks encode half-edges at one vertex; a drawn chord crossing is not an additional vertex.", fontsize=10, color=MUTED)
    fig.text(.055, .055, "Right: not a realizable single Morse-saddle fiber of a real-valued Hamiltonian; the side-consistency check rejects it.",
             fontsize=10, color="#9b512d")
    _save(fig, output / "ribbon_rotation_contrast", plt)


def render_patch_summary(output: Path, report, plt):
    from matplotlib.patches import Circle
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=.04, right=.97, top=.76, bottom=.15, wspace=.2)
    fig.suptitle("A reduced patch must retain its boundary components", fontsize=18, color=INK, weight="bold", y=.95)
    titles = ("Disk: one port circle", "Annulus: two boundary circles", "Handle: retain genus as well")
    for ax, (name, patch), title in zip(axes, report["patches"].items(), titles):
        ax.add_patch(Circle((0, 0), .8, fc="#e5eef7", ec=INK, lw=2))
        if name == "annulus":
            ax.add_patch(Circle((0, 0), .36, fc="white", ec=INK, lw=2))
        if name == "handle":
            ax.text(0, .02, "genus = 1", ha="center", color=INK, weight="bold", fontsize=13)
        ports = patch["boundary_ports"]
        count = sum(len(p) for p in ports)
        for i in range(count):
            angle = math.pi / 2 + i * 2 * math.pi / max(1, count)
            x, y = .8 * math.cos(angle), .8 * math.sin(angle)
            ax.plot([x, 1.25*x], [y, 1.25*y], color=UPPER, lw=4)
        allowed = patch["can_contract_to_vertex"]
        ax.text(0, -1.15, "ordinary vertex: " + ("topologically allowed" if allowed else "would lose information"),
                ha="center", fontsize=10, color=UPPER if allowed else "#a64d2a", weight="bold")
        ax.text(0, -1.47, f"port cycles: {_cycles_text(ports)}", ha="center", fontsize=10, color=MUTED)
        ax.set_title(title, fontsize=11, color=INK, pad=8)
        ax.set(xlim=(-1.65, 1.65), ylim=(-1.6, 1.2)); ax.set_aspect("equal"); ax.axis("off")
    fig.text(.045, .035, "Middle: one saddle of the three-well fiber. Its empty inner port cycle must not be discarded. These are interface summaries, not a stable PCOT simplification.",
             fontsize=9, color=MUTED)
    _save(fig, output / "ribbon_patch_summary", plt)


def _save(fig, path, plt):
    fig.savefig(path.with_suffix(".png"), dpi=170, facecolor="white")
    fig.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/ribbon_pcot"))
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = example_report()
    (args.output / "examples.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.data_only:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False})
        render_flow_examples(args.output, plt, np)
        render_rotation_contrast(args.output, plt, np)
        render_patch_summary(args.output, report, plt)
    print(json.dumps({"output": str(args.output), "examples": len(report["examples"]),
                      "roundtrips": [c["lossless_roundtrip"] for c in report["checks"]],
                      "invalid_morse_contrast_rejected": report["rotation_contrast"]["morse_side_assignment_rejected"]}))


if __name__ == "__main__":
    main()
