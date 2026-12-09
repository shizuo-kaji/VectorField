"""A floating-point overview baseline, not a complete PCOT invariant.

For each energy center c, compute H0 of the raw induced subgraphs
{|h-c| <= r}, then sample the finite-bar persistence landscapes in r.
No interpolated vertex or critical value enters the filtration.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .examples.intervals import hierarchy_examples
from .persistence import lower_star_h0


def landscape_slice(values, edges, center, radii, ranks=(1, 4, 16)):
    """Return selected finite landscape layers and separate essential births."""
    ranks, radii = tuple(ranks), tuple(radii)
    if isinstance(center, bool) or not math.isfinite(center):
        raise ValueError("energy center must be finite")
    if any(isinstance(r, bool) or not math.isfinite(r) or r < 0 for r in radii):
        raise ValueError("band radii must be finite and nonnegative")
    if any(type(k) is not int or k < 1 for k in ranks):
        raise ValueError("landscape ranks must be positive integers")
    result = lower_star_h0([abs(float(h)-center) for h in values], edges)
    layers = [[] for _ in ranks]
    for radius in radii:
        tents = sorted((max(0.0, min(radius-p.birth, p.death-radius))
                        for p in result.finite_pairs), reverse=True)
        for row, rank in zip(layers, ranks):
            row.append(tents[rank-1] if rank <= len(tents) else 0.0)
    return layers, result.essential_births


def atlas(values, edges, centers, radii, ranks=(1, 4, 16)):
    """Data axes are [landscape layer][energy center][band radius]."""
    values, edges = tuple(values), tuple(edges)
    centers, radii, ranks = tuple(centers), tuple(radii), tuple(ranks)
    data, essential = [[] for _ in ranks], []
    for center in centers:
        layers, births = landscape_slice(values, edges, center, radii, ranks)
        for output, layer in zip(data, layers):
            output.append(layer)
        essential.append(births)
    return {"ranks": list(ranks), "centers": list(centers), "radii": list(radii),
            "landscapes": data, "essential_births": essential}


def periodic_grid(n):
    points = [(2*math.pi*i/n, 2*math.pi*j/n) for j in range(n) for i in range(n)]
    edges = set()
    for j in range(n):
        for i in range(n):
            v = j*n+i
            for w in (j*n+(i+1)%n, ((j+1)%n)*n+i):
                edges.add(tuple(sorted((v, w))))
    return points, tuple(sorted(edges))


def field(points, frequency, phase):
    return [0.9*math.cos(frequency*x+phase)*math.cos(frequency*y)
            +0.25*math.sin(2*x-y-phase) for x, y in points]


def _sup_difference(left, right):
    return max(abs(a-b) for ls, rs in zip(left, right)
               for lr, rr in zip(ls, rs) for a, b in zip(lr, rr))


def build_report(n=24):
    start = time.perf_counter()
    points, edges = periodic_grid(n)
    centers = [-1.2+0.1*i for i in range(25)]
    radii = [0.075*i for i in range(33)]
    samples = []
    for frequency in (2, 4, 6):
        for index in range(12):
            phase = index*math.pi/12
            values = field(points, frequency, phase)
            payload = atlas(values, edges, centers, radii)
            # Fixed convex averaging gives a small stable summary, with further loss.
            signature = [sum(layer[c][r] for layer in payload["landscapes"] for r in range(len(radii)))
                         /(len(payload["ranks"])*len(radii)) for c in range(len(centers))]
            samples.append({"frequency": frequency, "phase": phase, "atlas": payload,
                            "signature": signature})

    base = field(points, 4, 0.0)
    noisy = [h+0.02*math.sin(7*x+5*y) for h, (x, y) in zip(base, points)]
    original = samples[12]["atlas"]
    perturbed = atlas(noisy, edges, centers, radii)
    input_error = max(abs(a-b) for a, b in zip(base, noisy))
    output_error = _sup_difference(original["landscapes"], perturbed["landscapes"])
    assert output_error <= input_error+1e-12

    # A known pair with identical ordinary H0 but different band connectivity.
    first, second = hierarchy_examples()
    probe_centers, probe_radii = [i/8 for i in range(65)], [i/16 for i in range(65)]
    first_atlas = atlas(first.values, first.edges, probe_centers, probe_radii, ranks=(1, 2))
    second_atlas = atlas(second.values, second.edges, probe_centers, probe_radii, ranks=(1, 2))
    chain_slice, _ = landscape_slice(first.values, first.edges, 3.5, [2.0], (2,))
    balanced_slice, _ = landscape_slice(second.values, second.edges, 3.5, [2.0], (2,))
    assert chain_slice == [[0.5]] and balanced_slice == [[0.0]]
    translated = atlas([float(v)+3 for v in first.values], first.edges,
                       [c+3 for c in probe_centers], probe_radii, ranks=(1, 2))
    assert translated["landscapes"] == first_atlas["landscapes"]
    return {"schema": "persistent-cot.band-landscape-overview/v1",
            "scope": "synthetic raw graphs; floating-point PH summary; not a COT classification",
            "number_model": "binary floating point baseline; no certified rounding-error bound",
            "interval_convention": "closed band |h-c| <= r; finite H0 bars; essential births saved separately",
            "grid": {"n": n, "vertices": n*n, "edges": len(edges), "adjacency": "periodic axial"},
            "samples": samples,
            "stability_check": {"input_sup_error": input_error, "sampled_landscape_sup_error": output_error,
                                "passes_with_arithmetic_tolerance": True},
            "same_h0_hierarchy": {"chain": first_atlas, "balanced": second_atlas,
                                  "lambda_2_at_c3_5_r2": [0.5, 0.0]},
            "elapsed_seconds": time.perf_counter()-start}


def render(report, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize

    plt.rcParams.update({"font.family": ["IPAexGothic", "DejaVu Sans"], "font.size": 10,
                         "axes.unicode_minus": False, "svg.fonttype": "path"})
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.2))
    fig.subplots_adjust(left=0.055, right=0.94, bottom=0.13, top=0.83, hspace=0.57, wspace=0.46)
    fig.text(0.055, 0.955, "大量表示の試作：木を全て描かず、帯域の接続を面で見る", fontsize=20, color="#203247")
    fig.text(0.055, 0.90, "合成36標本・固定24×24周期格子。上：1つの流れの要約 ／ 下：標本群と識別性の確認", fontsize=11, color="#718196")
    n = report["grid"]["n"]
    points, _ = periodic_grid(n)
    values = np.array(field(points, 4, 0)).reshape(n, n)
    ax = axes[0, 0]
    step = 2*math.pi/n
    # Values live at i*step, not (i+1/2)*step. Repeat the periodic end samples.
    wrapped = np.pad(values, ((0, 1), (0, 1)), mode="wrap")
    ax.imshow(wrapped, origin="lower", extent=(-step/2, 2*math.pi+step/2, -step/2, 2*math.pi+step/2), interpolation="nearest",
              cmap="RdBu_r", vmin=-1.15, vmax=1.15, alpha=0.8)
    xs, ys = np.meshgrid(np.linspace(0, 2*math.pi, 20, endpoint=False), np.linspace(0, 2*math.pi, 20, endpoint=False))
    hx = -3.6*np.sin(4*xs)*np.cos(4*ys)+0.5*np.cos(2*xs-ys)
    hy = -3.6*np.cos(4*xs)*np.sin(4*ys)-0.25*np.cos(2*xs-ys)
    ax.quiver(xs, ys, hy, -hx, color="#203247", alpha=0.65, width=0.004)
    ax.set_title("1つの複雑な流れ：解析式の矢印", loc="left", pad=12)
    ax.set(xlabel="x", ylabel="y", xlim=(0, 2*math.pi), ylim=(0, 2*math.pi),
           xticks=[0, math.pi, 2*math.pi], xticklabels=["0", "π", "2π"],
           yticks=[0, math.pi, 2*math.pi], yticklabels=["0", "π", "2π"])
    sample = report["samples"][12]["atlas"]
    all_selected = [sample["landscapes"][i] for i in (0, 2)]
    max_value = max(float(np.max(a)) for a in all_selected)
    norm = Normalize(0, max_value)
    for ax, layer, rank in zip(axes[0, 1:], all_selected, (1, 16)):
        im = ax.imshow(np.array(layer).T, origin="lower", aspect="auto", interpolation="nearest",
                       extent=(-1.25, 1.25, -0.0375, 2.4375), cmap="viridis", norm=norm)
        ax.set(xlabel="帯域中心 c（エネルギー）", ylabel="帯域半径 r", ylim=(0, 2.4))
        ax.set_title(f"第{rank} landscape層  λ{rank}(c,r)", loc="left", pad=12)
        fig.colorbar(im, ax=ax, shrink=0.83, label="landscape値")

    ax = axes[1, 0]
    signatures = np.array([case["signature"] for case in report["samples"]])
    im = ax.imshow(signatures, origin="upper", aspect="auto", interpolation="nearest",
                   extent=(-1.25, 1.25, 36.5, 0.5), cmap="viridis")
    ax.set_title("36標本を一覧：固定した層・半径の平均", loc="left", pad=12)
    ax.set(xlabel="帯域中心 c", ylabel="標本（既知の生成条件順）", yticks=[1, 12, 24, 36])
    for y in (12.5, 24.5):
        ax.axhline(y, color="white", linewidth=0.8)
    fig.colorbar(im, ax=ax, shrink=0.83, label="固定重み平均")
    pair = report["same_h0_hierarchy"]
    for ax, name, title in zip(axes[1, 1:], ("chain", "balanced"), ("同じH0・異なる階層：chain", "同じH0・異なる階層：balanced")):
        layer = np.array(pair[name]["landscapes"][1]).T
        im = ax.imshow(layer, origin="lower", aspect="auto", interpolation="nearest",
                       extent=(-0.0625, 8.0625, -0.03125, 4.03125), cmap="magma", vmin=0, vmax=0.75)
        ax.scatter([3.5], [2], s=55, facecolors="none", edgecolors="#45d7ff", linewidths=1.5)
        ax.set(xlabel="帯域中心 c", ylabel="帯域半径 r", xlim=(0, 8), ylim=(0, 4))
        ax.set_title(title+" / λ2", loc="left", pad=12)
        fig.colorbar(im, ax=ax, shrink=0.83)
    fig.text(0.055, 0.065, "c を固定し |H−c| のH0 persistenceを計算。色はlandscape値。青丸では chain=0.5、balanced=0。", fontsize=11, color="#203247")
    fig.text(0.055, 0.028, "俯瞰用の部分情報：COT型・巡回順序・cycleは未符号化。浮動小数による試作で、連続流れの復元保証とは別です。", fontsize=10, color="#718196")
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"scalable_overview.{suffix}", dpi=165, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/scalable_overview"))
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = build_report()
    (args.output_dir / "overview.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    if not args.data_only:
        render(report, args.output_dir)
    print(f"Wrote {args.output_dir}; 36 synthetic samples; {report['elapsed_seconds']:.2f}s computation")
    print(report["stability_check"])


if __name__ == "__main__":
    main()
