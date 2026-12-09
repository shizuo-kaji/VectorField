"""Export and display one exact orbit-tree -> quotient -> graph-ML pipeline.

All five inputs are already established analytic disk examples.  The master
schema contains heights and incidence, never a saved COT word.  Decoder output
is kept only in diagnostics.  A certificate bounds Reeb distance on the known
continuous heighted graph; it does not establish a full COT or ML stability
theorem.  Rendering the source flow is a separate analytic view.
"""

from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path

from ..orbit_tree import OrbitTree, from_visual_example
from ..tree_coarsening import coarsen, coarsening_hierarchy, refinement_map
from .analytic import visual_examples

BUDGETS = tuple(map(Fraction, (0, Fraction(1, 8), Fraction(1, 4), Fraction(1, 2), 1, 2)))
DISPLAY_BUDGETS = (Fraction(0), Fraction(1, 8), Fraction(1, 2), Fraction(2))
INK = "#203247"
MUTED = "#65768a"
BLUE = "#2465bf"
ORANGE = "#df7f20"
EDGE = "#8b9bae"
GRID = "#e9eef3"
TITLES = {
    "single": "単渦",
    "double_equal": "対称な二渦",
    "double_unequal": "深さの異なる二渦",
    "triple_nested": "二段階に接続する三渦",
    "triple_equal": "同じ高さで接続する三渦",
}


def _decode_diagnostic(decoder):
    """Diagnostics are never consumed by the primary-object codec."""
    try:
        return {"decode_status": "interior_recovered", "interior_word": decoder(),
                "reason": None, "scope": "restricted rooted interior word; no boundary-root word"}
    except ValueError as error:
        return {"decode_status": "rejected", "interior_word": None,
                "reason": str(error), "scope": "no inference of unresolved or unsupported interior structure"}


def build_report():
    """Build exact primary data and certify every exported quotient/map."""
    report = {
        "schema": "persistent-cot.structural-coarsening-demo/v1",
        "pipeline": "analytic source -> master OrbitTree -> certified quotient -> display and graph ML",
        "source_scope": "known H(x,y)=V(x)+y^2 on a closed disk with regular upper boundary",
        "metric_scope": "Reeb interleaving upper bounds for known continuous heighted graphs only",
        "reducer_stability": "hard-bin discontinuity counterexample; pipeline/approximation baseline only",
        "not_claimed": ["full COT-decorated stability", "nonexpansiveness of the bin map",
                        "optimal distance", "raw-sample interpolation or continuous recovery",
                        "ML output stability", "fixed-vector losslessness"],
        "schedule": {"budgets": [str(epsilon) for epsilon in BUDGETS],
                     "positive_base": "1/8", "ratio": 2,
                     "all_schedule_levels_saved": True,
                     "continuous_epsilon_breakpoints_enumerated": False},
        "examples": [],
    }
    models = {}
    for example in visual_examples():
        primary = from_visual_example(example)
        master_payload = primary.to_dict()
        # The entire pipeline below reads the lossless primary payload, not the
        # analytic example's kind/children/COT fields or a stored diagnostic.
        master = OrbitTree.from_dict(json.loads(json.dumps(master_payload)))
        assert master == primary
        levels = coarsening_hierarchy(master, BUDGETS)
        assert levels[0].tree == master
        assert levels[0].vertex_map == tuple(range(len(master.heights)))
        saved_levels = []
        for level in levels:
            assert level.verify(master)
            assert level == coarsen(master, level.epsilon), "direct and staged quotient differ"
            assert OrbitTree.from_dict(level.tree.to_dict()) == level.tree
            ml = level.to_ml_graph()
            assert len(ml["x"]) == len(level.tree.heights)
            assert tuple(zip(*ml["edge_index"])) == level.tree.edges
            assert all(row[0] == float(height) for row, height in zip(ml["x"], level.tree.heights))
            assert sum(row[4] for row in ml["x"]) == 1
            saved_levels.append({
                "coarse": level.to_dict(), "ml_graph": ml,
                "diagnostics": _decode_diagnostic(level.decode_exact_interior),
                "counts": {"vertices": len(level.tree.heights), "edges": len(level.tree.edges),
                           "contracted_blocks": sum(len(block.source_ids) > 1 for block in level.blocks)},
            })
        maps = []
        for fine, coarse in itertools.pairwise(levels):
            mapping = refinement_map(fine, coarse)
            assert tuple(mapping[v] for v in fine.vertex_map) == coarse.vertex_map
            maps.append({"from_epsilon": str(fine.epsilon), "to_epsilon": str(coarse.epsilon),
                         "vertex_map": list(mapping)})
        # All triples audit coherence, beyond consecutive source-map checks.
        for i in range(len(levels)):
            for j in range(i + 1, len(levels)):
                first = refinement_map(levels[i], levels[j])
                for k in range(j + 1, len(levels)):
                    second = refinement_map(levels[j], levels[k])
                    assert tuple(second[v] for v in first) == refinement_map(levels[i], levels[k])
        report["examples"].append({
            "id": example.id, "title": TITLES[example.id],
            "master_tree": master_payload,
            "analytic_source_view": {
                "hamiltonian": "V(x)+y^2", "coefficient_order": "ascending",
                "coefficients": [str(value) for value in example.coefficients],
                "critical_roots": [str(value) for value in example.critical_roots],
                "cap": str(example.cap), "flow_convention": "X_H=(2y,-V'(x))",
                "role": "source flow rendering only; quotient and graph ML read master_tree",
            },
            "diagnostics": _decode_diagnostic(master.decode_interior_word),
            "levels": saved_levels, "refinement_maps": maps,
            "validation": {"master_json_roundtrip": True, "certificates_verified": True,
                           "direct_equals_staged": True, "refinement_maps_commute": True,
                           "all_triple_compositions": True, "ml_uses_same_quotient": True},
        })
        models[example.id] = (example, master, levels)
    nested = models["triple_nested"][2]
    selected = [level for level in nested if level.epsilon in DISPLAY_BUDGETS]
    assert tuple(len(level.tree.heights) for level in selected) == (6, 5, 3, 2)
    return report, models


def _positions(tree):
    """A planar rooted-tree layout derived only from heights and incidence.

    Horizontal positions are display choices, not physical coordinates or COT
    cyclic order.  Equal subtrees may use IDs to choose an otherwise arbitrary
    display order; IDs never enter numerical ML features or distances.
    """
    children = tree.children
    forms = {}
    minimum = {}
    for vertex in sorted(range(len(tree.heights)), key=tree.heights.__getitem__):
        forms[vertex] = (tree.heights[vertex], tuple(sorted(forms[c] for c in children[vertex])))
        minimum[vertex] = min((minimum[c] for c in children[vertex]), default=tree.heights[vertex])
    positions = {}
    next_leaf = 0

    def visit(vertex):
        nonlocal next_leaf
        ordered = sorted(children[vertex], key=lambda child: (minimum[child], forms[child], child))
        if ordered:
            x = sum(visit(child) for child in ordered) / len(ordered)
        else:
            x = float(next_leaf)
            next_leaf += 1
        positions[vertex] = (x, float(tree.heights[vertex]))
        return x

    visit(tree.boundary)
    if next_leaf == 1:
        positions = {vertex: (0.5, y) for vertex, (_, y) in positions.items()}
        return positions, (-0.25, 1.45)
    return positions, (-0.45, next_leaf - 1 + 0.9)


def _draw_tree(ax, coarse, *, show_ylabel=False):
    tree = coarse.tree
    positions, xlimits = _positions(tree)
    for lower, upper in tree.edges:
        x0, y0 = positions[lower]
        x1, y1 = positions[upper]
        ax.plot([x0, x1], [y0, y1], color=EDGE, lw=2.1, zorder=2)
    for vertex, block in enumerate(coarse.blocks):
        x, y = positions[vertex]
        boundary = vertex == tree.boundary
        contracted = len(block.source_ids) > 1
        color = ORANGE if contracted else BLUE
        if contracted:
            low, high = float(block.low), float(block.high)
            ax.plot([x, x], [low, high], color=ORANGE, lw=6, alpha=0.35,
                    solid_capstyle="butt", zorder=3)
            cap = 0.055 * (xlimits[1] - xlimits[0])
            ax.plot([x-cap, x+cap], [low, low], color=ORANGE, lw=1.7, zorder=3)
            ax.plot([x-cap, x+cap], [high, high], color=ORANGE, lw=1.7, zorder=3)
            ax.annotate(f"内部 {len(block.source_ids)} 点", (x, y), xytext=(11, 9),
                        textcoords="offset points", fontsize=10.5, color="#a85005", ha="left",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.5},
                        zorder=6)
        ax.scatter([x], [y], marker="s" if boundary else "o", s=67 if contracted else 43,
                   facecolor="white" if boundary else color, edgecolor=INK if boundary else color,
                   linewidth=1.5, zorder=5)
    ax.set(xlim=xlimits, ylim=(-0.12, 2.16), xticks=[], yticks=(0, 0.5, 1, 1.5, 2))
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.tick_params(axis="y", length=0, labelsize=10, colors=MUTED, labelleft=show_ylabel)
    if show_ylabel:
        ax.text(-0.01, 1.015, "H", transform=ax.transAxes, fontsize=11, color=INK,
                ha="right", va="bottom")
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#d5dde6")


def _save(fig, directory, name):
    for extension in ("png", "svg"):
        fig.savefig(directory / f"{name}.{extension}", dpi=170, facecolor="white")


def draw_pipeline(models, directory):
    import matplotlib.pyplot as plt

    from .gallery import draw_flow

    example, master, levels = models["triple_nested"]
    selected = [level for level in levels if level.epsilon in DISPLAY_BUDGETS]
    fig = plt.figure(figsize=(17, 7.6))
    grid = fig.add_gridspec(1, 5, left=0.025, right=0.965, bottom=0.26, top=0.78,
                           width_ratios=(1.6, 1, 1, 1, 1), wspace=0.40)
    axes = [fig.add_subplot(grid[0, index]) for index in range(5)]
    fig.text(0.035, 0.94, "外部接続を残して、主表現を段階的に縮約する", fontsize=21,
             weight="bold", color=INK)
    fig.text(0.035, 0.885, "解析的な三渦の参照実装。hard-bin方式には入力不連続の反例があり、安定縮約としては不採用。", fontsize=12, color=MUTED)
    residual = draw_flow(axes[0], example, thumbnail=True)
    axes[0].set_title("元の流れ場\n解析式からの別ビュー", fontsize=12, color=INK, pad=19)
    for index, (ax, coarse) in enumerate(zip(axes[1:], selected)):
        _draw_tree(ax, coarse, show_ylabel=index == 0)
        heading = "主表現" if coarse.epsilon == 0 else "縮約"
        ax.set_title(f"{heading}  {len(coarse.tree.heights)} 点\n" + rf"$\varepsilon={coarse.epsilon}$",
                     fontsize=13, color=INK, pad=17)
        actual = float(coarse.actual_error)
        ax.text(0.5, -0.08, f"実際の高さ誤差 δ ≈ {actual:.3f}", transform=ax.transAxes,
                ha="center", fontsize=10, color=MUTED)
    for before, after in itertools.pairwise(axes):
        gap = (before.get_position().x1 + after.get_position().x0) / 2
        fig.text(gap, 0.55, "→", ha="center", va="center", fontsize=23, color=MUTED)
    fig.text(0.035, 0.175, "木の図： 青＝元の点    橙＝複数点を縮約    橙の縦線＝元の高さ範囲    □＝保護した物理境界", fontsize=12, color=INK)
    fig.text(0.035, 0.135, "「内部 n 点」は元主表現の頂点数。内部接続は省略され、元の COT は縮約した商だけからは復元できません。", fontsize=10.5, color=MUTED)
    fig.text(0.035, 0.100, "木の縦軸は共通のエネルギー H。横位置は図の配置であり、物理位置・巡回順序ではありません。", fontsize=10.5, color=MUTED)
    fig.text(0.035, 0.067, "描画と graph ML 入力は同じ商から生成。接続口・元の点への写像・exact な高さ範囲を JSON に保存。", fontsize=10.5, color=INK)
    fig.text(0.035, 0.029, "δ は既知の連続 orbit graph に対する Reeb 距離の上界。一般 COT の安定性や ML 出力の安定性の保証ではありません。", fontsize=10, color=MUTED)
    _save(fig, directory, "coarsening_pipeline")
    plt.close(fig)
    return {"source_example": example.id, "source_view_level_residual": residual,
            "display_budgets": [str(level.epsilon) for level in selected],
            "display_node_counts": [len(level.tree.heights) for level in selected],
            "master_vertex_count": len(master.heights),
            "horizontal_layout": "arbitrary rooted-tree layout derived only from primary incidence and heights"}


def draw_size_error(models, directory):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(16, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.73, bottom=0.24, wspace=0.22)
    fig.text(0.055, 0.91, "5 例で見る、縮約の大きさと証明された高さ誤差", fontsize=18, color=INK, weight="bold")
    for ax, (identifier, (_, _, levels)) in zip(axes, models.items()):
        errors = [float(level.actual_error) for level in levels]
        sizes = [len(level.tree.heights) for level in levels]
        ax.plot(errors, sizes, color=EDGE, lw=1.5, zorder=2)
        seen = set()
        for level, error, size in zip(levels, errors, sizes):
            key = (error, size)
            if key in seen:
                continue
            seen.add(key)
            ax.scatter([error], [size], c=ORANGE if level.has_contractions else BLUE,
                       s=45, zorder=3)
        ax.set_title(TITLES[identifier], fontsize=11, color=INK, pad=11)
        ax.set(xlim=(-0.035, 0.54), ylim=(1.7, 6.35), xticks=(0, 0.25, 0.5), yticks=(2, 3, 4, 5, 6))
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#d5dde6")
        ax.tick_params(length=0, labelsize=10)
        ax.set_xlabel("高さ誤差 δ の証明書", fontsize=10, labelpad=8)
    axes[0].set_ylabel("商の頂点数", fontsize=11)
    fig.text(0.055, 0.115, "予算 ε = 0, 1/8, 1/4, 1/2, 1, 2 の全段を計算。同じ誤差・同じ点数の段は図上で重なります。", fontsize=10.5, color=INK)
    fig.text(0.055, 0.05, "横軸は実際の高さ変化 δ（Reeb 距離の上界）であり、最適距離ではありません。境界は全段で一つの点として保護。", fontsize=10, color=MUTED)
    _save(fig, directory, "five_examples_size_error")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/structural_coarsening"))
    parser.add_argument("--data-only", action="store_true", help="write and verify JSON without Matplotlib")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report, models = build_report()
    if not args.data_only:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": ["IPAexGothic", "DejaVu Sans"], "font.size": 11,
                             "text.color": INK, "axes.labelcolor": INK,
                             "axes.unicode_minus": False, "svg.fonttype": "path"})
        report["rendering"] = draw_pipeline(models, args.output_dir)
        draw_size_error(models, args.output_dir)
    (args.output_dir / "examples.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verified 5 master trees, 30 quotients, refinement maps, and graph ML exports: {args.output_dir}")
    if not args.data_only:
        print("Wrote coarsening_pipeline and five_examples_size_error as PNG/SVG.")


if __name__ == "__main__":
    main()
