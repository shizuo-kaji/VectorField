"""Analytic Hamiltonian toy: flow, attached barcode, and endpoint diagram.

The orbit bands are derived from H_a=(x*x-a)**2+y*y, not recovered from
sampled data. Curve sampling is used only to draw the known level sets.
This analytic schema is distinct from the finite-poset interval schema.
The optional renderer requires Matplotlib; data generation uses stdlib.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

COLORS = {"L": "#2864dc", "R": "#e47b29", "O": "#16866f"}
INK = "#27364b"
MUTED = "#66768a"


def analytic_model(a: Fraction) -> dict:
    """Exact band endpoints for 0 <= a <= 1, with boundary level 2.

    The intervals below are closed display envelopes. The regular orbits
    occupy their interiors; centers, the saddle and the boundary are
    separate endpoint strata.
    """
    if not isinstance(a, Fraction) or not 0 <= a <= 1:
        raise ValueError("a must be a Fraction in [0, 1]")
    saddle = a * a
    bands = []
    if a:
        for name in ("L", "R"):
            bands.append({"id": name, "lower": "0", "upper": str(saddle),
                          "lower_role": "center", "upper_role": "saddle"})
    bands.append({"id": "O", "lower": str(saddle), "upper": "2",
                  "lower_role": "saddle" if a else "degenerate_center",
                  "upper_role": "boundary_cutoff"})
    grouped = defaultdict(list)
    for band in bands:
        grouped[(band["lower"], band["upper"])].append(band["id"])
    return {
        "parameter": str(a),
        "hamiltonian": "(x^2-a)^2+y^2",
        "domain": "H_a <= 2",
        "nondegenerate_interior_critical_points": bool(a),
        "saddle_height": str(saddle) if a else None,
        "bands": bands,
        "attachments": ([{"height": str(saddle), "below": ["L", "R"],
                          "above": ["O"], "role": "saddle"}] if a else []),
        "endpoint_points": [{"lower": low, "upper": high, "bands": ids,
                             "multiplicity": len(ids)}
                            for (low, high), ids in grouped.items()],
        "ordinary_h0": {"finite": [["0", str(saddle)]] if a else [],
                        "essential": [["0", "infinity"]]},
    }


def level_curves(a: float, height: float, count: int = 401):
    """Sample explicit y=+/-sqrt(h-(x*x-a)**2), not grid interpolation."""
    outer = math.sqrt(a + math.sqrt(height))
    if height < a * a:
        inner = math.sqrt(a - math.sqrt(height))
        ranges = [(-outer, -inner, "L"), (inner, outer, "R")]
    elif height == a * a and a > 0:
        ranges = [(-outer, 0.0, "saddle"), (0.0, outer, "saddle")]
    else:
        ranges = [(-outer, outer, "O")]
    for low, high, label in ranges:
        # Cosine-spaced points resolve the vertical tangents at the ends.
        xs = [low + (high - low) * (1 - math.cos(math.pi * i / (count - 1))) / 2
              for i in range(count)]
        ys = [math.sqrt(max(0.0, height - (x*x - a)**2)) for x in xs]
        yield label, xs + xs[::-1], ys + [-y for y in ys[::-1]]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a3adbb")
    ax.tick_params(colors=INK, length=3)
    ax.set_axisbelow(True)


def draw_flow(ax):
    for h in (0.12, 0.4, 0.72, 1.0, 1.3, 1.65, 2.0):
        for label, xs, ys in level_curves(1.0, h):
            boundary = h == 2
            color = MUTED if label == "saddle" or boundary else COLORS[label]
            ax.plot(xs, ys, color=color, lw=1.6 if h == 1 else 1.2,
                    linestyle="--" if boundary else "-", alpha=0.95)
    ax.scatter([-1, 1], [0, 0], c=[COLORS["L"], COLORS["R"]], s=45, zorder=4)
    ax.scatter([0], [0], c=INK, marker="D", s=45, zorder=4)
    ax.text(-1, -0.2, "L", color=COLORS["L"], ha="center", weight="bold")
    ax.text(1, -0.2, "R", color=COLORS["R"], ha="center", weight="bold")
    ax.annotate("saddle: H = 1", (0, 0), xytext=(0, -1.17), ha="center",
                color=INK, fontsize=10, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
                arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.annotate("boundary: H = 2", (1.49, 0.72), xytext=(0.3, 1.5), fontsize=10,
                color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED})
    # Direction of X_H=(dH/dy,-dH/dx) at explicitly known level-set points.
    for x, y, color in ((-1, math.sqrt(0.4), COLORS["L"]),
                         (1, math.sqrt(0.4), COLORS["R"]),
                         (0, math.sqrt(1.65 - 1), COLORS["O"])):
        ax.annotate("", (x + 0.075, y), (x - 0.075, y),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2})
    ax.set(xlim=(-1.8, 1.8), ylim=(-1.55, 1.72), xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    _style(ax)


def draw_barcode(ax, model: dict, *, compact=False):
    rows = {"L": 2, "R": 1, "O": 0}
    if model["attachments"]:
        s = float(Fraction(model["saddle_height"]))
        ax.plot([s, s], [0, 2], color=MUTED, lw=1.5, zorder=1)
        if not compact:
            ax.annotate("shared saddle", (s, 1.5), xytext=(1.23, 1.65),
                        fontsize=10, color=MUTED,
                        arrowprops={"arrowstyle": "-", "color": MUTED})
    for band in model["bands"]:
        low, high = float(Fraction(band["lower"])), float(Fraction(band["upper"]))
        y = rows[band["id"]]
        color = COLORS[band["id"]]
        ax.plot([low, high], [y, y], color=color, lw=6, solid_capstyle="butt", zorder=2)
        ax.plot(low, y, "o", ms=7, mec=color, mfc="white", mew=1.5, zorder=3)
        ax.plot(high, y, "s" if band["upper_role"] == "boundary_cutoff" else "o",
                ms=7, mec=color, mfc="white", mew=1.5, zorder=3)
        if not compact:
            ax.text((low + high)/2, y + 0.17, f"[{low:g}, {high:g}]",
                    ha="center", color=color, fontsize=11)
    if not model["attachments"]:
        for y in (1, 2):
            ax.text(0.6, y, "absent", va="center", color="#9aa3b1", fontsize=10)
    ax.set(xlim=(-0.08, 2.18), ylim=(-0.5, 2.6), xlabel="Energy level h",
           yticks=[0, 1, 2], yticklabels=["Outer O", "Right R", "Left L"],
           xticks=[0, 0.5, 1, 1.5, 2])
    ax.grid(axis="x", color="#e5eaf0", lw=0.8)
    _style(ax)


def draw_endpoint_diagram(ax, model: dict, *, compact=False):
    ax.plot([0, 2.16], [0, 2.16], color="#a6b0bf", lw=1.2, ls="--")
    for point in model["endpoint_points"]:
        low, high = float(Fraction(point["lower"])), float(Fraction(point["upper"]))
        ids = point["bands"]
        if len(ids) == 2:
            # Same coordinates and multiplicity, with no artificial jitter.
            ax.plot(low, high, marker="o", ms=13, fillstyle="left", linestyle="none",
                    markerfacecolor=COLORS["L"], markerfacecoloralt=COLORS["R"],
                    markeredgecolor="white", markeredgewidth=0.8, zorder=4)
            label = f"(0, {high:g}) x 2" if compact else "L, R: (0, 1)\nmultiplicity 2"
            ax.annotate(label, (low, high), xytext=(10, 9),
                        textcoords="offset points", fontsize=10, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        else:
            ax.plot(low, high, marker="s", ms=10, color=COLORS["O"], linestyle="none", zorder=4)
            label = f"({low:g}, 2)" if compact else "O: (1, 2)\nboundary cutoff"
            offset = (10, -30) if low > 0.5 else (10, -24)
            ax.annotate(label, (low, high), xytext=offset,
                        textcoords="offset points", fontsize=10, color=COLORS["O"],
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax.set(xlim=(-0.12, 2.2), ylim=(-0.12, 2.2),
           xlabel="Lower endpoint", ylabel="Upper endpoint",
           xticks=[0, 1, 2], yticks=[0, 1, 2])
    ax.set_aspect("equal")
    ax.grid(color="#e5eaf0", lw=0.8)
    _style(ax)


def render(outdir: Path, models: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": INK, "text.color": INK,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.8),
                             gridspec_kw={"width_ratios": [1.15, 1.1, 1]})
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.23, top=0.74, wspace=0.36)
    fig.suptitle("One Hamiltonian flow, three views", x=0.055, y=0.96,
                 ha="left", fontsize=23)
    fig.text(0.055, 0.865, r"$H(x,y)=(x^2-1)^2+y^2$,  domain $H\leq 2$"
             "    |    two centers at H = 0; one saddle at H = 1", fontsize=12, color=MUTED)
    draw_flow(axes[0])
    draw_barcode(axes[1], models[0])
    draw_endpoint_diagram(axes[2], models[0])
    for ax, title in zip(axes, ("A  Analytic orbits", "B  Attached barcode", "C  PD-style endpoint plot")):
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=16)
    fig.text(0.055, 0.11,
             "B retains which bands meet. C records endpoint pairs and multiplicities; attachment information is omitted.",
             fontsize=11)
    fig.text(0.055, 0.06,
             "These are orbit-band endpoints, not PH birth/death pairs. Squares mark the chosen boundary. No sampled-field interpolation is used.",
             fontsize=10, color=MUTED)
    for suffix in ("png", "svg"):
        fig.savefig(outdir / f"double_well_views.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12.4, 9.1))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.14, top=0.82, hspace=0.58, wspace=0.48)
    fig.suptitle("Two short bands approach the diagonal", x=0.065, y=0.965,
                 ha="left", fontsize=23)
    fig.text(0.065, 0.895, r"$H_a=(x^2-a)^2+y^2$,  domain $H_a\leq 2$"
             "    |    saddle height = a squared", fontsize=12, color=MUTED)
    for col, model in enumerate(models):
        a = float(Fraction(model["parameter"]))
        draw_barcode(axes[0, col], model, compact=True)
        draw_endpoint_diagram(axes[1, col], model, compact=True)
        axes[0, col].set_title(f"a = {a:g}" + ("  (degenerate limit)" if a == 0 else ""),
                               weight="bold", fontsize=13, loc="left", pad=14)
        axes[0, col].tick_params(labelsize=9)
        axes[1, col].tick_params(labelsize=9)
    fig.text(0.065, 0.075,
             "L and R: (0, a squared) approach the diagonal. O: (a squared, 2) approaches (0, 2).", fontsize=11)
    fig.text(0.065, 0.035,
             "Exact analytic family; the domain varies with a. This illustration is not a proof of general PCOT stability.",
             fontsize=10, color=MUTED)
    for suffix in ("png", "svg"):
        fig.savefig(outdir / f"double_well_limit.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/toy_visualization"))
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = [analytic_model(a) for a in (Fraction(1), Fraction(1, 2), Fraction(0))]
    max_residual = max(abs((x*x - 1)**2 + y*y - h)
                       for h in (0.12, 0.4, 0.72, 1.0, 1.3, 1.65, 2.0)
                       for _, xs, ys in level_curves(1.0, h)
                       for x, y in zip(xs, ys))
    if max_residual > 1e-12:
        raise ArithmeticError("drawn points do not satisfy the analytic level equation")
    report = {
        "schema": "persistent-cot.analytic-toy/v1",
        "source_model": "known analytic Hamiltonian; not sampled-flow extraction",
        "scalar_encoding": "exact rational strings",
        "interval_semantics": "closed envelopes of regular orbit bands; endpoint strata are separate",
        "max_drawn_level_residual": max_residual,
        "models": models,
        "limitations": ["endpoint multiset omits attachments",
                        "not a PH persistence diagram",
                        "domain varies with parameter; no general stability theorem is claimed",
                        "analytic schema is distinct from finite-poset interval-diagram/v1"],
    }
    (args.output_dir / "double_well.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.data_only:
        render(args.output_dir, models)
    print(f"Wrote {args.output_dir}; analytic curve residual {max_residual:.3g}")


if __name__ == "__main__":
    main()
