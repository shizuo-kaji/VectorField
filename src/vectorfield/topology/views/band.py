"""Render certified raw-band comparison results (optional Matplotlib)."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path


def render(report: dict, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "text.color": "#27364b", "axes.labelcolor": "#27364b",
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.9),
                             gridspec_kw={"width_ratios": [0.9, 1.3, 1]})
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.22, top=0.74, wspace=0.43)
    fig.suptitle("A stable comparison of raw band connectivity", x=0.055, y=0.96,
                 ha="left", fontsize=23)
    fig.text(0.055, 0.865,
             "Interval widening + component maps: exact observations, no interpolated samples", fontsize=12,
             color="#627389")

    ax = axes[0]
    pos = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (1, 0.65)}
    for a, b in ((0, 1), (1, 2), (1, 3)):
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color="#8b99aa", lw=2)
    for v, (x, y) in pos.items():
        color = "#dc7b28" if v == 3 else "#2864dc"
        ax.scatter([x], [y], s=90, color=color, zorder=3)
    for vertex, label in ((0, "0"), (1, "1"), (2, "2")):
        x, y = pos[vertex]
        ax.text(x-0.12, y, label, ha="right", va="center", fontsize=13)
    ax.text(1, 0.43, r"$1\ \to\ 1-\delta$", ha="center", color="#bb5d0f", fontsize=13)
    ax.text(0.35, -0.37, "One observed value changes.\nThe raw graph stays fixed.",
            ha="center", fontsize=11)
    ax.set(xlim=(-0.55, 1.55), ylim=(-0.6, 2.35))
    ax.axis("off")
    ax.set_title("A  A tiny branch", loc="left", weight="bold", fontsize=13, pad=15)

    ax = axes[1]
    errors = [float(Fraction(case["input_sup_error"])) for case in report["tiny_branch"]]
    bounds = [float(Fraction(case["certified_upper_bound"])) for case in report["tiny_branch"]]
    bad = [case["endpoint_bottleneck_mod_constant"] for case in report["tiny_branch"]]
    ax.loglog(errors, bad, "o-", color="#dc7b28", lw=2, ms=7,
              label="Aligned endpoint distance = 1/2")
    ax.loglog(errors, bounds, "o-", color="#16866f", lw=2, ms=7,
              label=r"Certified interleaving bound $\delta/2$")
    ax.set(xlim=(max(errors)*2, min(errors)/2), ylim=(min(bounds)/2, 2),
           xlabel=r"Input sup error $\delta$ (decreasing)", ylabel="Distance / certified upper bound")
    ax.set_xticks(errors, ["1/16", "1/256", "1/4096"])
    ax.grid(which="major", color="#e5eaf0")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.83), fontsize=9, frameon=False)
    ax.set_title("B  Small perturbations stay close", loc="left", weight="bold", fontsize=13, pad=15)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    item = report["same_h0_different_hierarchy"]
    witness = item["readable_obstruction"]
    counts = [witness["source_inclusion_image_size"], witness["target_component_count"]]
    ax.bar([0, 1], counts, width=0.52, color=["#2864dc", "#16866f"])
    for i, count in enumerate(counts):
        ax.text(i, count+0.08, str(count), ha="center", weight="bold", fontsize=17)
    ax.set(ylim=(0, 4.15), xticks=[0, 1],
           xticklabels=["Chain:\nimage size", "Balanced:\ntarget size"],
           yticks=[0, 1, 2, 3, 4], ylabel="Components", xlabel=r"Probe at $\varepsilon=1/4$")
    ax.text(0.5, 3.65, r"$3 > 2$ blocks any interleaving", ha="center", fontsize=11)
    ax.grid(axis="y", color="#e5eaf0")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("C  Same H0, distinct hierarchies", loc="left", weight="bold", fontsize=13, pad=15)

    fig.text(0.055, 0.105,
             "B: both comparisons allow additive alignment; green is a certified upper bound, not an optimized distance.", fontsize=11)
    fig.text(0.055, 0.055,
             "C: a rank obstruction gives a lower bound. This is a finite-data core; COT decorations and continuous-flow recovery remain open.",
             fontsize=10, color="#627389")
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"band_certificates.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="read a saved report (default: build the analytic examples)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/band_connectivity"))
    args = parser.parse_args()
    if args.input is None:
        from ..examples.band_report import build_report
        report = build_report()
    else:
        report = json.loads(args.input.read_text(encoding="utf-8"))
    render(report, args.output_dir)
    print(f"Wrote {args.output_dir / 'band_certificates.png'} and SVG")


if __name__ == "__main__":
    main()
