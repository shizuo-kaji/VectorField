"""Illustrate a single band-landscape pixel using the existing raw hierarchy pair."""

import argparse
from pathlib import Path

from ..overview_landscape import landscape_slice
from ..persistence import lower_star_h0
from .intervals import hierarchy_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/scalable_overview"))
    output = parser.parse_args().output_dir
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": ["IPAexGothic", "DejaVu Sans"],
                         "font.size": 11, "axes.unicode_minus": False,
                         "svg.fonttype": "path"})
    fig, axes = plt.subplots(3, 2, figsize=(12, 10),
                             gridspec_kw={"height_ratios": [1, 1.05, 1.2]})
    fig.subplots_adjust(left=.09, right=.97, top=.84, bottom=.12,
                        hspace=.68, wspace=.26)
    ink, blue, orange, teal = "#203247", "#3563b4", "#dc772d", "#20836d"
    fig.text(.06, .95, "ヒートマップの青丸を、接続 → バー → 色へ分解する", fontsize=21, color=ink)
    fig.text(.06, .90, "中心 c = 3.5 を固定。注目する半径 r = 2 は、エネルギー帯域 [1.5, 5.5] に対応。",
             fontsize=12, color=ink)
    radii = np.linspace(0, 3, 301)
    for col, (example, name, expected, ncomp) in enumerate(zip(
        hierarchy_examples(), ("chain：順次つながる階層", "balanced：二組が先につながる階層"),
        ([(.5, 2.5), (1.5, 2.5)], [(.5, 2.5)]), (3, 2)
    )):
        values = example.values[10:17]
        active = [abs(h-3.5) <= 2 for h in values]
        ph = lower_star_h0([abs(h-3.5) for h in example.values], example.edges)
        pairs = [(p.birth, p.death) for p in ph.finite_pairs]
        assert pairs == expected and ph.essential_births == (.5,)
        layers, _ = landscape_slice(example.values, example.edges, 3.5, radii, (1, 2))
        probe, _ = landscape_slice(example.values, example.edges, 3.5, [2], (1, 2))
        assert probe == [[.5], [.5 if col == 0 else 0]]

        ax = axes[0, col]
        ax.set_title(f"① {name}\n帯域内の接続成分：{ncomp} 個", loc="left", pad=10, color=ink)
        ax.plot(range(7), [0]*7, color="#d3d9df", linestyle=":", linewidth=2, zorder=0)
        for i in range(6):
            if active[i] and active[i+1]:
                ax.plot([i, i+1], [0, 0], color=teal, linewidth=6, zorder=1)
        ax.scatter(range(7), [0]*7, s=650,
                   c=[teal if a else "#e8ebef" for a in active], zorder=2)
        for i, h in enumerate(values):
            ax.text(i, 0, str(h), ha="center", va="center", fontsize=14,
                    color="white" if active[i] else "#83919f", zorder=3)
        ax.text(3, -.55, "数字 = 元の H 値　緑 = 帯域内　灰 = 帯域外", ha="center", fontsize=10)
        ax.set(xlim=(-.55, 6.55), ylim=(-.85, .55))
        ax.axis("off")

        ax = axes[1, col]
        ax.set_title("② 半径 r を増やしたときの H₀ barcode", loc="left", pad=12, color=ink)
        ax.axvline(2, color="#24abc8", linestyle="--", linewidth=1.5, zorder=0)
        for idx, (birth, death) in enumerate(pairs):
            y = 2-idx
            ax.plot([birth, death], [y, y], linewidth=5, color=blue)
            ax.scatter([birth], [y], s=40, color=blue, zorder=4)
            ax.scatter([death], [y], s=40, facecolors="white", edgecolors=blue, zorder=4)
            ax.text((birth+death)/2, y+.2, f"[{birth:g}, {death:g})", ha="center", fontsize=10)
        if len(pairs) == 1:
            ax.text(1.5, 1, "2本目の有限バーはない", color="#7b8796", ha="center", fontsize=10)
        ax.annotate("", xy=(3.06, 0), xytext=(.5, 0),
                    arrowprops={"arrowstyle": "->", "color": "#83919f", "lw": 2, "linestyle": "--"})
        ax.scatter([.5], [0], color="#83919f", s=35)
        ax.text(1.5, .18, "[0.5, ∞)　色の計算から除外", color="#647487", ha="center", fontsize=10)
        ax.set(xlim=(0, 3.1), ylim=(-.4, 2.7), yticks=[0, 1, 2],
               yticklabels=["残り続ける1本", "有限バー2", "有限バー1"], xlabel="帯域半径 r")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)

        ax = axes[2, col]
        ax.set_title("③ バーを山形に変換 → 高い順に λ₁, λ₂", loc="left", pad=12, color=ink)
        ax.plot(radii, layers[0], color=blue, linewidth=2.6, label="λ₁（最大値）")
        ax.plot(radii, layers[1], color=orange, linewidth=3, label="λ₂（2番目）")
        ax.axvline(2, color="#24abc8", linestyle="--", linewidth=1.5)
        ax.scatter([2], [probe[1][0]], s=90, color=orange, edgecolors="white", zorder=5)
        ax.text(2.08, probe[1][0]+.1, f"λ₂ = {probe[1][0]:g}", color=orange, fontsize=15)
        ax.set(xlim=(0, 3.1), ylim=(-.08, 1.18), xlabel="帯域半径 r", ylabel="landscape値")
        ax.legend(loc="upper right", frameon=False, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.06, .055, "有限バー [b,d) の山の高さは max(0, min(r−b, d−r))。前の λ₂ ヒートマップは、この値を色にしたもの。",
             fontsize=11, color=ink)
    fig.text(.06, .022, "①は元の3×9 raw格子の中央7頂点。周囲の H=8 は r≤2.5 では帯域外のため省略。粒子の軌道を表す線ではありません。",
             fontsize=10, color="#718196")
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(output/f"reading_one_pixel.{suffix}", dpi=170, facecolor="white")
    plt.close(fig)
    print("Verified both c=3.5 barcodes and lambda_2(3.5,2); wrote reading_one_pixel.png/.svg")


if __name__ == "__main__":
    main()
