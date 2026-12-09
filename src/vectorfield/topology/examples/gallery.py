"""Comparable flow, connected-band, glyph and compact-text display candidates.

The topology comes from exact analytic examples, never from drawn contours.
Floating point root solving is used only to place points on known level sets.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

from .analytic import visual_examples

INK = "#203247"
MUTED = "#718196"
PALETTE = ("#2465bf", "#d77822", "#13856d")
OUTER = "#326973"
MERGED = "#8657ab"
JAPANESE_TITLES = {
    "single": "単渦",
    "double_equal": "対称な二渦",
    "double_unequal": "深さの異なる二渦",
    "triple_nested": "二段階に接続する三渦",
    "triple_equal": "同じ高さで接続する三渦",
}


def number(value):
    value = float(value)
    if abs(value - round(value)) < 1e-10:
        return str(round(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def exact_number(value):
    return str(Fraction(value))


def metadata(example):
    centers = sorted((p for p in example.critical_points if p.kind == "center"), key=lambda p: p.x)
    names = {p.id: chr(65 + i) for i, p in enumerate(centers)}
    colors, labels = {}, {}
    for band in example.bands:
        if len(band.center_ids) == 1:
            labels[band.id] = names[band.center_ids[0]]
            colors[band.id] = PALETTE[ord(labels[band.id])-65]
        elif band.target == example.root_id:
            labels[band.id], colors[band.id] = "O", OUTER
        else:
            labels[band.id] = "".join(sorted(names[c] for c in band.center_ids))
            colors[band.id] = MERGED
    return centers, names, labels, colors


def extent(example):
    roots = [float(p.x) for p in example.critical_points]
    left, right = min(roots)-1, max(roots)+1
    while float(example.potential(left)) <= float(example.cap):
        left -= max(1, abs(left))
    while float(example.potential(right)) <= float(example.cap):
        right += max(1, abs(right))
    return left, right


def level_ranges(example, height):
    """Rendering only: intersect a known polynomial on its monotone pieces."""
    left, right = extent(example)
    cuts = [left] + [float(p.x) for p in example.critical_points] + [right]
    intersections = []
    for a, b in itertools.pairwise(cuts):
        fa, fb = float(example.potential(a))-height, float(example.potential(b))-height
        if abs(fa) < 1e-11:
            intersections.append(a)
        if abs(fb) < 1e-11:
            intersections.append(b)
        if fa * fb < 0:
            lo, hi, flo = a, b, fa
            for _ in range(65):
                mid = (lo+hi)/2
                fm = float(example.potential(mid))-height
                if flo * fm <= 0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            intersections.append((lo+hi)/2)
    points = []
    for x in sorted(intersections):
        if not points or abs(x-points[-1]) > 1e-9:
            points.append(x)
    return [(a, b) for a, b in itertools.pairwise(points)
            if float(example.potential((a+b)/2)) < height-1e-12]


def level_curve(example, height, low, high, count=241):
    xs = [low+(high-low)*(1-math.cos(math.pi*i/(count-1)))/2 for i in range(count)]
    ys = [math.sqrt(max(0, height-float(example.potential(x)))) for x in xs]
    return xs+xs[::-1], ys+[-y for y in ys[::-1]]


def draw_flow(ax, example, *, thumbnail=False):
    centers, names, _labels, colors = metadata(example)
    residual = 0.0
    for band in example.bands:
        for fraction in (0.23, 0.58, 0.84):
            height = float(band.lower + Fraction(str(fraction))*(band.upper-band.lower))
            matching_components = 0
            for a, b in level_ranges(example, height):
                enclosed = {p.id for p in centers if a < float(p.x) < b}
                if enclosed != set(band.center_ids):
                    continue
                matching_components += 1
                xs, ys = level_curve(example, height, a, b)
                residual = max(residual, max(abs(float(example.potential(x))+y*y-height)
                                             for x, y in zip(xs, ys)))
                ax.plot(xs, ys, color=colors[band.id], lw=1.25, alpha=0.9)
                if fraction == 0.58:
                    # Upper half of X_H=(2y,-V') points to increasing x.
                    k = 100
                    ax.annotate("", xy=(xs[k+7], ys[k+7]), xytext=(xs[k-7], ys[k-7]),
                                arrowprops={"arrowstyle": "-|>", "color": colors[band.id],
                                            "lw": 1, "mutation_scale": 9})
            assert matching_components == 1, (example.id, band.id, height, matching_components)
    saddles = [p for p in example.critical_points if p.kind == "saddle"]
    for height in sorted({float(p.height) for p in saddles}):
        saddle_xs = [float(p.x) for p in saddles if abs(float(p.height)-height) < 1e-11]
        for a, b in level_ranges(example, height):
            if not any(a-1e-8 <= x <= b+1e-8 for x in saddle_xs):
                continue
            xs, ys = level_curve(example, height, a, b)
            ax.plot(xs, ys, color=INK, lw=1, alpha=0.8)
    boundary_ranges = level_ranges(example, float(example.cap))
    for a, b in boundary_ranges:
        xs, ys = level_curve(example, float(example.cap), a, b)
        ax.plot(xs, ys, color=MUTED, linestyle=(0, (4, 3)), lw=1.2)
    for i, point in enumerate(centers):
        x = float(point.x)
        ax.scatter([x], [0], s=25, color=PALETTE[i], zorder=4)
        if not thumbnail:
            ax.text(x, -0.17, names[point.id], color=PALETTE[i], ha="center", va="top", fontsize=10,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})
    ax.scatter([float(p.x) for p in saddles], [0]*len(saddles), marker="D", s=22, c=INK, zorder=4)
    a, b = boundary_ranges[0][0], boundary_ranges[-1][1]
    ax.set(xlim=(a-0.13*(b-a), b+0.13*(b-a)), ylim=(-1.65, 1.65))
    ax.set_aspect("equal")
    ax.axis("off")
    return residual


def node_positions(example, *, geometric_height):
    centers, _names, _, _ = metadata(example)
    nodes = {node.id: node for node in example.nodes}
    center_x = {p.id: float(i) for i, p in enumerate(centers)}
    positions = {}

    def visit(node_id):
        node = nodes[node_id]
        children = [visit(child) for child in node.children]
        x = sum(center_x[c] for c in node.center_ids)/len(node.center_ids)
        y = float(node.height) if geometric_height else (0 if not children else 1+max(p[1] for p in children))
        positions[node_id] = (x, y)
        return positions[node_id]

    visit(example.root_id)
    return positions


def marker(ax, x, y, kind, *, color=INK, size=35):
    symbol = {"center": "o", "boundary": "s"}.get(kind, "D")
    ax.scatter([x], [y], marker=symbol, s=size, facecolor="white" if kind == "boundary" else color,
               edgecolor=color, linewidth=1.1, zorder=5)


def draw_bars(ax, example):
    _, _, labels, colors = metadata(example)
    nodes = {node.id: node for node in example.nodes}
    outgoing = {band.source: band for band in example.bands}
    ordered = []

    def visit(node_id):
        for child in nodes[node_id].children:
            visit(child)
        if node_id in outgoing:
            ordered.append(outgoing[node_id])

    # A subtree occupies consecutive lanes; connectors do not cross other bands.
    visit(example.root_id)
    xs = {band.id: i for i, band in enumerate(ordered)}
    for band in ordered:
        x = xs[band.id]
        ax.plot([x, x], [float(band.lower), float(band.upper)], color=colors[band.id], lw=5,
                solid_capstyle="butt", zorder=3)
        for node_id, y in ((band.source, band.lower), (band.target, band.upper)):
            marker(ax, x, float(y), nodes[node_id].kind, color=colors[band.id], size=25)
    for node in example.nodes:
        touching = [xs[b.id] for b in ordered if node.id in (b.source, b.target)]
        if len(touching) > 1:
            ax.plot([min(touching), max(touching)], [float(node.height)]*2, color=MUTED, lw=1, zorder=1)
    ax.set(xlim=(-0.5, max(0.5, len(ordered)-0.5)), ylim=(-0.15, 2.13),
           xticks=list(xs.values()), xticklabels=[labels[b.id] for b in ordered], ylabel="H")
    levels = sorted({0.0, float(example.cap)} | {float(n.height) for n in example.nodes})
    ax.set_yticks(levels, [number(h) for h in levels])
    ax.tick_params(axis="both", length=0, labelsize=9)
    ax.grid(axis="y", color="#e8edf2", linewidth=0.8)
    for label, band in zip(ax.get_xticklabels(), ordered):
        label.set_color(colors[band.id])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#cdd6df")


def draw_glyph(ax, example, *, numeric=True):
    _, names, labels, colors = metadata(example)
    positions = node_positions(example, geometric_height=False)
    for band in example.bands:
        x0, y0 = positions[band.source]
        x1, y1 = positions[band.target]
        ax.plot([x0, x1], [y0, y1], color=colors[band.id], lw=2.6, solid_capstyle="round")
        if len(band.center_ids) > 1:
            ax.text((x0+x1)/2+0.12, (y0+y1)/2, labels[band.id], color=colors[band.id], fontsize=10)
    for node in example.nodes:
        x, y = positions[node.id]
        marker(ax, x, y, node.kind, size=42)
        if node.kind == "center":
            label = names[node.center_ids[0]]
            if numeric:
                label += "\n"+number(node.height)
            ax.text(x, y-0.18, label, ha="center", va="top", fontsize=10)
        elif numeric:
            ax.text(x-0.16, y, number(node.height), ha="right", va="center", fontsize=9)
        if len(node.critical_ids) > 1:
            ax.text(x+0.17, y+0.11, "鞍点"+str(len(node.critical_ids)), ha="left", fontsize=8, color=MUTED)
    xs, ys = zip(*positions.values())
    ax.set(xlim=(min(xs)-0.7, max(xs)+0.75), ylim=(-0.75, max(ys)+0.45))
    ax.axis("off")


def compact_expression(example, *, exact=False):
    _, _, labels, _ = metadata(example)
    incoming = {band.target: [] for band in example.bands}
    for band in example.bands:
        incoming[band.target].append(band)
    fmt = exact_number if exact else number

    def branch(band):
        text = f"{labels[band.id]}[{fmt(band.lower)},{fmt(band.upper)}]"
        children = sorted(incoming.get(band.source, []), key=lambda b: labels[b.id])
        if children:
            text += "{" + " | ".join(branch(child) for child in children) + "}"
        return text

    return " | ".join(branch(band) for band in incoming[example.root_id])


def save(fig, directory, name):
    for extension in ("png", "svg"):
        fig.savefig(directory / f"{name}.{extension}", dpi=170, facecolor="white")


def gallery(examples, directory, name, title, start_index):
    import matplotlib.pyplot as plt

    rows = len(examples)
    fig, axes = plt.subplots(rows, 3, figsize=(13.8, 2.85*rows+1.85), squeeze=False,
                             gridspec_kw={"width_ratios": [1.75, 1, 0.85]})
    fig.subplots_adjust(left=0.055, right=0.96, top=1-1.05/(2.85*rows+1.85),
                        bottom=0.8/(2.85*rows+1.85), wspace=0.38, hspace=0.65)
    fig.text(0.055, 0.965, title, fontsize=20, weight="bold", color=INK, va="top")
    for ax, heading in zip(axes[0], ("流れ場  /  色で対応する軌道帯", "A  接続付きバー", "B  コンパクトな木")):
        position = ax.get_position()
        fig.text(position.x0, position.y1+0.03, heading, fontsize=11, color=MUTED)
    residuals = {}
    for row, example in enumerate(examples):
        number_id = f"{start_index+row:02d}"
        axes[row, 0].set_title(f"{number_id}  {JAPANESE_TITLES.get(example.id, example.title)}",
                              loc="left", fontsize=13, color=INK, pad=4)
        residuals[example.id] = draw_flow(axes[row, 0], example)
        draw_bars(axes[row, 1], example)
        draw_glyph(axes[row, 2], example)
    fig.text(0.055, 0.045, "● 中心   ◆ 鞍点の接続   □ 領域境界 H=2   → 流れの向き    ／    バーの縦軸はエネルギー H", fontsize=10, color=INK)
    fig.text(0.055, 0.018, "解析式から分かる構造の表示案。PHのbirth/deathや保証半径ではありません。COT記号・巡回順序の自動付与は未実装。", fontsize=8.8, color=MUTED)
    save(fig, directory, name)
    plt.close(fig)
    return residuals


def compact_cards(examples, directory):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(14, 9.5))
    fig.text(0.04, 0.96, "C  コンパクト表示：小さな木 ＋ 数値付き階層表記", fontsize=20, color=INK)
    fig.text(0.04, 0.915, "一覧・論文の表・データセットのサムネイル向け。色と A / B / C / O は流れ場の図と共通。", fontsize=11, color=MUTED)
    for i, example in enumerate(examples):
        col, row = i % 3, i // 3
        x, y, w, h = 0.04+col*0.315, 0.50-row*0.375, 0.295, 0.34
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                             edgecolor="#dce4ed", facecolor="#fafcfe", transform=fig.transFigure, zorder=-1)
        fig.add_artist(box)
        fig.text(x+0.012, y+h-0.035, f"{i+1:02d}  {JAPANESE_TITLES.get(example.id, example.title)}", fontsize=12, color=INK)
        ax = fig.add_axes([x+0.025, y+0.10, w-0.05, h-0.16])
        draw_glyph(ax, example, numeric=False)
        expression = compact_expression(example)
        # Wrap only for display; the exact one-line expression is kept in JSON.
        if len(expression) > 48:
            expression = expression.replace("{", "{\n  ", 1)
            expression = expression.replace("} | C", "}\n  | C")
        fig.text(x+0.012, y+0.074, expression, fontsize=8.8, color=INK, fontfamily="DejaVu Sans", va="top")
    x, y = 0.67, 0.125
    fig.text(x+0.005, y+0.28, "読み方", fontsize=13, weight="bold", color=INK, va="top")
    fig.text(x+0.005, y+0.235, "A[a,b]：軌道帯 A の高さ範囲\n{… | …}：下側につながる帯の集合\nO：複数の渦を囲む外側の帯\nAB：A と B の両方を囲む帯", fontsize=11, color=INK, linespacing=1.8, va="top")
    fig.text(x+0.005, y+0.032, "この括弧記法は仮の表示形式です。\n左右順序をCOTの巡回順序とは扱いません。", fontsize=9, color=MUTED)
    fig.text(0.04, 0.055, "木の枝長は表示上の配置。高さは [a,b] に保持。図中の小数は丸め表示、JSONには正確な有理数を保存。", fontsize=10, color=MUTED)
    fig.text(0.04, 0.025, "一般のcycleにはこの木の表記を適用しません。PH型の標準分解・この表記の安定な編集距離を主張するものではありません。", fontsize=9, color=MUTED)
    save(fig, directory, "compact_candidates")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/visual_gallery"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["IPAexGothic", "DejaVu Sans"], "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "axes.unicode_minus": False,
                         "svg.fonttype": "path"})
    examples = visual_examples()
    residuals = gallery(examples[:3], args.output_dir, "flow_and_structure_basic", "流れ場とPCOT表示案  /  基本の3例", 1)
    residuals.update(gallery(examples[3:], args.output_dir, "flow_and_structure_nested", "流れ場とPCOT表示案  /  接続階層の2例", 4))
    compact_cards(examples, args.output_dir)
    report = {"schema": "persistent-cot.visual-candidates/v1",
              "topology_source": "exact analytic critical points; rendering does not infer topology",
              "flow_convention": "X_H=(H_y,-H_x)=(2y,-V'(x))",
              "boundary": "regular level H=2; truncation boundary, not feature death",
              "examples": [dict(example.to_dict(), compact_expression=compact_expression(example, exact=True),
                                rendering_level_residual=residuals[example.id]) for example in examples]}
    (args.output_dir / "examples.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(f"Wrote 3 PNG/SVG sheets and examples.json to {args.output_dir}")
    print(f"Maximum drawn-level residual: {max(residuals.values()):.3g}")


if __name__ == "__main__":
    main()
