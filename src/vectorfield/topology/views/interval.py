"""Optional Matplotlib rendering of the finite interval output prototype.

Display segments mark endpoint ranges only. Every observed class is shown by a
dot; drawing a segment neither interpolates the data nor removes stored levels.
Core algorithms do not depend on Matplotlib.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from ..interval_diagram import IntervalDiagram


def _number(value):
    exact = Fraction(value)
    if exact.denominator == 1:
        return str(exact.numerator)
    return f"{float(exact):.4g}"


def draw_diagram(ax, diagram: IntervalDiagram, title: str):
    """Draw band lanes, observed marks, and equal-height attachment guides."""
    import matplotlib.pyplot as plt
    incident = {j.class_id: [] for j in diagram.junctions}
    palette = plt.get_cmap("tab10")
    for band in diagram.bands:
        x = band.band_id
        incident[band.source].append(x)
        incident[band.target].append(x)
        heights = [float(h) for h in band.heights]
        ax.plot([x, x], [heights[0], heights[-1]], color=palette(x % 10), lw=3, zorder=2)
        ax.scatter([x]*len(heights), heights, color=palette(x % 10), s=27, zorder=4)
        ax.text(x, -0.68, f"B{x}", ha="center", va="top", fontsize=9)
    for junction in diagram.junctions:
        lanes = incident[junction.class_id]
        center = sum(lanes)/len(lanes) if lanes else 0
        y = float(junction.height)
        for lane in lanes:
            ax.plot([lane, center], [y, y], color="#475569", lw=1.2, zorder=3)
        ax.scatter([center], [y], s=48, facecolor="white", edgecolor="#0f172a", zorder=5)
        ax.annotate(f"c{junction.class_id}: {_number(junction.height)}",
                    (center, y), xytext=(4, 7), textcoords="offset points", fontsize=8, zorder=6)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=13)
    ax.set_xlim(-0.75, max(0, len(diagram.bands)-1)+0.85)
    ax.set_xticks([])
    ax.set_ylabel("Observed scalar height")
    ax.grid(axis="y", color="#e2e8f0", lw=0.8)
    ax.spines[["top", "right", "bottom"]].set_visible(False)


def render(report: dict, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = {case["name"]: case for case in report["cases"]}

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6), gridspec_kw={"width_ratios": [1, 2.2, 2.2]})
    chain = cases["hierarchy_chain"]
    balanced = cases["hierarchy_balanced"]
    bars = sorted(chain["finite_H0_baseline_float"])
    for x, (birth, death) in enumerate(bars):
        axes[0].plot([x, x], [birth, death], color="#2563eb", lw=5)
        axes[0].scatter([x, x], [birth, death], color="#2563eb", s=27)
        axes[0].text(x, -0.55, f"({birth:g}, {death:g})", ha="center", fontsize=9)
    axes[0].set_title("Shared finite H0 barcode", loc="left", fontsize=12, fontweight="bold", pad=13)
    axes[0].set_xlim(-0.7, 2.7)
    axes[0].set_xticks([])
    axes[0].set_ylabel("Scalar height")
    axes[0].grid(axis="y", color="#e2e8f0")
    axes[0].spines[["top", "right", "bottom"]].set_visible(False)
    draw_diagram(axes[1], IntervalDiagram.from_json_dict(chain["interval_diagram"]), "Chain attachment")
    draw_diagram(axes[2], IntervalDiagram.from_json_dict(balanced["interval_diagram"]), "Balanced attachment")
    for ax in axes:
        ax.set_ylim(-0.85, 9)
        ax.set_yticks(range(9))
    fig.suptitle("Connected interval diagrams retain information lost by the barcode", fontsize=17, x=.04, ha="left")
    fig.text(.04, .915, "Raw 9 x 3 grids, axial adjacency, constant boundary samples. COT labels and cyclic order remain unknown.", fontsize=10, color="#475569")
    fig.text(.04, .035, "Dots: observed quotient classes. Colored segments: display ranges. Gray lines: attachment guides. No interior samples are created.", fontsize=10)
    fig.subplots_adjust(left=.05, right=.985, bottom=.14, top=.82, wspace=.3)
    for ext in ("png", "svg"):
        fig.savefig(output_dir/f"hierarchy_comparison.{ext}", dpi=170, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6), gridspec_kw={"width_ratios": [1.5, 1.5, 1.1]})
    for ax, name, title in zip(axes[:2], ("saddle_left_first", "saddle_right_first"),
                                ("Left pair joins first", "Right pair joins first")):
        draw_diagram(ax, IntervalDiagram.from_json_dict(cases[name]["interval_diagram"]), title)
        ax.axhspan(3.9, 4.1, color="#f59e0b", alpha=.22, zorder=0)
        ax.set_ylim(-.85, 9)
        ax.set_yticks([0, 1, 2, 4, 6, 8])
    data = cases["resolution_chain_11"]
    diagram = IntervalDiagram.from_json_dict(data["interval_diagram"])
    ys = [float(h) for h in diagram.bands[0].heights]
    axes[2].plot([0]*len(ys), ys, color="#2563eb", lw=3)
    axes[2].scatter([0]*len(ys), ys, s=35, color="#2563eb", zorder=3)
    axes[2].set_xlim(-.5, 1.6)
    axes[2].set_ylim(-.08, 1.13)
    axes[2].set_xticks([])
    axes[2].set_title("Short-edge trap", loc="left", fontsize=13, fontweight="bold", pad=13)
    axes[2].set_ylabel("Observed height")
    axes[2].spines[["top", "right", "bottom"]].set_visible(False)
    axes[2].text(.2, .72, "11 observed levels\n1 displayed band\nall levels retained", fontsize=10)
    axes[2].text(.2, .3, "Each gap = 0.1\nBudget = 0.05\nWhole-chain collapse\nrequires 0.5", fontsize=10, color="#9a3412")
    fig.suptitle("Connection intervals can be short while the outer branches remain long", fontsize=17, x=.04, ha="left")
    fig.text(.04, .915, "Amber: observed saddle-height range [3.9, 4.1]. Height compatibility starts at epsilon = 0.1; no contraction is applied.", fontsize=10, color="#475569")
    fig.text(.04, .035, "Height-range checks are necessary diagnostics, not a PCOT stability theorem. Energy height and perturbation tolerance are different axes.", fontsize=10)
    fig.subplots_adjust(left=.05, right=.985, bottom=.14, top=.82, wspace=.3)
    for ext in ("png", "svg"):
        fig.savefig(output_dir/f"saddle_and_resolution.{ext}", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="read a saved report (default: build the analytic examples)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/interval_diagrams"))
    args = parser.parse_args()
    if args.input is None:
        from ..examples.interval_report import run_interval_experiments
        report = run_interval_experiments()
    else:
        report = json.loads(args.input.read_text(encoding="utf-8"))
    render(report, args.output_dir)
    print(f"Wrote PNG/SVG figures to {args.output_dir}")


if __name__ == "__main__":
    main()
