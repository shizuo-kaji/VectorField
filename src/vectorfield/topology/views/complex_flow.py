"""Reproducible large-flow figures derived from one exact orbit tree.

The source is an explicitly defined C2 Hamiltonian, not an interpolated
measurement. Floating evaluation is used only for drawing known level curves.
PD/PI discard attachments; connected bars retain this restricted merge tree.
Neither branch coordinates nor sorted matrix pixels are a stable PCOT metric.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from math import pi, sqrt
from pathlib import Path
from time import perf_counter

from ..branch_display import (
    decompose_branches,
    pd_collision_examples,
    reconstruct_from_atoms,
    reconstruct_tree,
)
from ..examples.complex_flow import make_complex_flow
from ..orbit_tree import OrbitTree
from ..tree_view_features import cophenetic_matrix, persistence_image

INK = "#203247"
MUTED = "#66788b"
BLUE = "#276bb0"
TEAL = "#267b80"
ORANGE = "#d65d23"
GRID = "#e6edf2"


def potential_array(flow, q):
    """Vectorized evaluation of the explicitly specified polynomial pieces."""
    import numpy as np
    q = np.asarray(q, dtype=float)
    values = np.asarray(flow.critical_heights, dtype=float)
    last = len(values) - 1
    idx = np.clip(np.floor(q).astype(int), 0, last - 1)
    t = q - idx
    delta = np.abs(values[idx + 1] - values[idx])
    k = float(flow.kappa)
    result = values[idx] + np.where(idx % 2 == 0, 1, -1) * (
        k * (t**2 / 2 - t**3 / 3)
        + (30 * delta - 5 * k) * (t**3 / 3 - t**4 / 2 + t**5 / 5))
    result = np.where(q < 0, values[0] + k * q**2 / 2, result)
    return np.where(q > last, values[-1] + k * (q - last)**2 / 2, result)


def spiral(flow, q, p):
    """Orientation-preserving, injective embedding on the whole source disk.

    F=(r cos(theta),r sin(theta)), theta=omega*(q+offset),
    r=R+a*(q+offset)-c*p; det DF=c*omega*r>0.
    Pitch 2.4 exceeds total radial tube width 2*c*sqrt(cap-min V).
    Physical X_H(F(z))=DF(z)X_H0(z)/det DF(z), not DF alone.
    """
    import numpy as np
    q, p = np.asarray(q, dtype=float), np.asarray(p, dtype=float)
    offset = -flow.canonical_bounds()[0] + 1
    omega, a, c, radius = 2 * pi / 64, 2.4 / 64, 0.48, 2.1
    theta = omega * (q + offset)
    r = radius + a * (q + offset) - c * p
    return np.column_stack((r * np.cos(theta), r * np.sin(theta)))


def physical_vector_field(flow, q, p):
    """Return physical velocity at F(q,p), including the Jacobian correction."""
    import numpy as np
    q, p = np.broadcast_arrays(np.asarray(q, dtype=float), np.asarray(p, dtype=float))
    q, p = q.ravel(), p.ravel()
    offset = -flow.canonical_bounds()[0] + 1
    omega, a, c = 2 * pi / 64, 2.4 / 64, .48
    theta = omega * (q + offset)
    r = 2.1 + a * (q + offset) - c * p
    dq = np.column_stack((a * np.cos(theta) - omega * r * np.sin(theta),
                          a * np.sin(theta) + omega * r * np.cos(theta)))
    dp = np.column_stack((-c * np.cos(theta), -c * np.sin(theta)))
    vprime = np.array([flow.derivative(float(x)) for x in q])
    return (dq * (2 * p)[:, None] - dp * vprime[:, None]) / (c * omega * r[:, None])


def level_intervals(flow, height):
    """Known monotone pieces locate exact-topology level components.

    Root positions are bisected for drawing only. No root estimate enters the
    exact tree, branch pairs, matrix, or exported primary object.
    """
    h = float(height)
    left, right = flow.canonical_bounds()
    qs = [left, *map(float, range(len(flow.critical_heights))), right]
    hs = [float(flow.cap), *map(float, flow.critical_heights), float(flow.cap)]
    chunks = []
    for a, b, va, vb in zip(qs, qs[1:], hs, hs[1:]):
        if min(va, vb) > h:
            continue
        if max(va, vb) <= h:
            segment = (a, b)
        else:
            lo, hi = a, b
            increasing = vb > va
            for _ in range(38):
                mid = (lo + hi) / 2
                if (flow.potential(mid) < h) == increasing:
                    lo = mid
                else:
                    hi = mid
            root = (lo + hi) / 2
            segment = (a, root) if va <= h else (root, b)
        if chunks and abs(chunks[-1][1] - segment[0]) < 1e-9:
            chunks[-1] = (chunks[-1][0], segment[1])
        else:
            chunks.append(segment)
    return chunks


def closed_level_curve(flow, height, interval, step=.045):
    import numpy as np
    a, b = interval
    q = np.linspace(a, b, max(12, int((b - a) / step) + 2))
    # Include all critical q exactly; a saddle contact cannot be skipped.
    critical = np.arange(max(0, int(np.ceil(a))), min(len(flow.critical_heights), int(b) + 1))
    q = np.unique(np.concatenate((q, critical)))
    p = np.sqrt(np.maximum(0, float(height) - potential_array(flow, q)))
    xy = spiral(flow, np.concatenate((q, q[::-1])), np.concatenate((p, -p[::-1])))
    return np.vstack((xy, xy[0]))


def flow_curves(flow):
    import numpy as np
    regular = []
    for h in np.linspace(.025, float(flow.cap) - .025, 28):
        regular.extend((h, closed_level_curve(flow, h, interval))
                       for interval in level_intervals(flow, h))
    local = []
    for q in range(0, len(flow.critical_heights), 2):
        adjacent = [flow.critical_heights[j] for j in (q - 1, q + 1)
                    if 0 <= j < len(flow.critical_heights)]
        barrier = min(adjacent) if adjacent else flow.cap
        h = flow.critical_heights[q] + Fraction(1, 3) * (barrier - flow.critical_heights[q])
        interval = next(x for x in level_intervals(flow, h) if x[0] <= q <= x[1])
        local.append(closed_level_curve(flow, h, interval))
    boundary = closed_level_curve(flow, flow.cap, flow.canonical_bounds())
    return regular, local, boundary


def leaf_branch_map(tree, display):
    by_birth = {b.birth: b.id for b in display.branches}
    return {i: by_birth[tree.heights[i]] for i, children in enumerate(tree.children) if not children}


def verify_drawing_geometry(flow):
    """Numerical checks of display evaluation, separate from exact topology."""
    import numpy as np
    left, right = flow.canonical_bounds()
    q = np.linspace(left, right, 2049)
    oracle = np.array([flow.potential(float(x)) for x in q])
    evaluation_error = float(np.max(np.abs(potential_array(flow, q) - oracle)))
    assert evaluation_error < 1e-10
    q = np.linspace(.173, len(flow.critical_heights) - 1.271, 129)
    p = .4 * np.sqrt(float(flow.cap) - potential_array(flow, q))
    velocities = physical_vector_field(flow, q, p)
    e = 1e-5
    dq = (spiral(flow, q + e, p) - spiral(flow, q - e, p)) / (2 * e)
    dp = (spiral(flow, q, p + e) - spiral(flow, q, p - e)) / (2 * e)
    worst_velocity_error, worst_tangency = 0., 0.
    for i, x in enumerate(q):
        jac = np.column_stack((dq[i], dp[i]))
        canonical_gradient = np.array([flow.derivative(float(x)), 2 * p[i]])
        physical_gradient = np.linalg.solve(jac.T, canonical_gradient)
        independent = np.array([physical_gradient[1], -physical_gradient[0]])
        worst_velocity_error = max(worst_velocity_error, float(np.max(np.abs(independent - velocities[i]))))
        worst_tangency = max(worst_tangency, abs(float(physical_gradient @ velocities[i])))
    assert worst_velocity_error < 1e-6 and worst_tangency < 1e-6
    max_endpoint_error = 0.
    for h in (.123, .287, .451, .693, 1.1):
        for a, b in level_intervals(flow, h):
            max_endpoint_error = max(max_endpoint_error, abs(flow.potential(a) - h), abs(flow.potential(b) - h))
    assert max_endpoint_error < 1e-8
    return {"vectorized_potential_max_error": evaluation_error,
            "velocity_vs_independent_finite_difference_max_error": worst_velocity_error,
            "physical_gradient_dot_velocity_max_error": worst_tangency,
            "level_endpoint_height_max_error": max_endpoint_error,
            "scope": "drawing and velocity checks; exact topology uses rational critical data"}


def selected_chain(display):
    """Choose a deep attachment path for explanation, without deleting bars."""
    chains = []
    for branch in display.branches:
        chain, current = [], branch.id
        while current is not None:
            chain.append(current)
            current = display.branches[current].parent_survivor
        chains.append(chain)
    return max(chains, key=lambda c: (len(c), float(display.branches[c[0]].display_end
                                                   - display.branches[c[0]].birth)))


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=170, facecolor="white")
    fig.savefig(folder / f"{name}.svg", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def draw_field(flow, display, curves, folder):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
    regular, local, boundary = curves
    fig = plt.figure(figsize=(15, 11))
    fig.text(.045, .955, "128個の渦を持つ Hamiltonian flow", fontsize=25, weight="bold")
    fig.text(.045, .916, "127個の鞍点が、浅い渦・深い渦を多段階に接続する。主表現は256頂点・255辺。", fontsize=13, color=MUTED)
    ax = fig.add_axes((.035, .15, .68, .73))
    zoom = fig.add_axes((.745, .46, .23, .38))
    center = spiral(flow, np.arange(0, len(flow.critical_heights), 2), np.zeros(flow.n_wells))
    saddles = spiral(flow, np.arange(1, len(flow.critical_heights), 2), np.zeros(flow.n_wells - 1))
    selected = selected_chain(display)[0]
    leaf = next(i for i, b in leaf_branch_map(flow.tree, display).items() if b == selected)
    marker = spiral(flow, [leaf], [0])[0]
    # A physical close-up of the outer turn, fixed by a source well.
    focus = center[min(flow.n_wells - 1, int(flow.n_wells * .80))]
    for target in (ax, zoom):
        target.fill(boundary[:, 0], boundary[:, 1], color="#f0f8f7", zorder=0)
        colors = [plt.cm.viridis(.22 + .65 * h / float(flow.cap)) for h, _ in regular]
        target.add_collection(LineCollection([c for _, c in regular], colors=colors,
                                            linewidths=.42 if target is ax else .7, alpha=.70))
        target.add_collection(LineCollection(local, colors=TEAL, linewidths=.65, alpha=.9))
        target.plot(boundary[:, 0], boundary[:, 1], color=INK, lw=.8)
        target.scatter(center[:, 0], center[:, 1], s=11 if target is ax else 28, c=BLUE, zorder=4)
        target.scatter(saddles[:, 0], saddles[:, 1], s=11 if target is ax else 28, marker="x", c=ORANGE, linewidths=.8, zorder=5)
        # Curve direction follows q increasing on p>0, hence X_H, after F.
        for curve in local:
            j = max(1, len(curve) // 6)
            target.annotate("", xy=curve[j + 1], xytext=curve[j - 1],
                            arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": .7,
                                        "mutation_scale": 5 if target is ax else 8})
        target.set_aspect("equal")
        target.axis("off")
    ax.autoscale_view()
    ax.scatter(*marker, s=100, facecolors="none", edgecolors=ORANGE, lw=1.7, zorder=10)
    half = 1.65
    ax.add_patch(Rectangle(focus - half, 2 * half, 2 * half, fill=False, edgecolor=ORANGE, lw=1.2))
    zoom.set_xlim(focus[0] - half, focus[0] + half)
    zoom.set_ylim(focus[1] - half, focus[1] + half)
    zoom.set_title("橙の枠の拡大", color=ORANGE, fontsize=14, pad=12)
    fig.text(.75, .375, "● 渦中心：128個\n× 鞍点：127個\n線：既知の等Hamiltonian曲線\n矢印：流れの向き", fontsize=12, linespacing=1.8)
    fig.text(.75, .19, "H₀(q,p) = V(q) + p²\nH = H₀ ∘ F⁻¹\nF：重なりのない渦巻き状の座標変換", fontsize=11, linespacing=1.8, color=MUTED)
    fig.text(.045, .085, "Vは明示的な区分多項式。HはC²、流れはC¹。臨界値と接続は有理数で構成し、標本補間から推定していません。", fontsize=11, color=MUTED)
    fig.text(.045, .047, "定常2次元流れの多数の渦・接続を調べる人工例です。乱流や、全COTパターンを含む例ではありません。", fontsize=11, color=MUTED)
    save(fig, folder, "complex_flow")


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a4b2c0")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=.6, zorder=0)


def draw_pd(ax, display, selected=None, *, connection_color=False):
    limit = float(display.boundary_height)
    branches = [b for b in display.branches if b.death is not None]
    ax.plot([0, limit], [0, limit], color="#b9c4ce", lw=1)
    colors = ([float(display.branches[b.parent_survivor].birth) for b in branches]
              if connection_color else [float(b.lifetime) for b in branches])
    points = ax.scatter([float(b.birth) for b in branches], [float(b.death) for b in branches],
               c=colors, cmap="plasma" if connection_color else "viridis", vmin=0,
               vmax=.32 if connection_color else limit,
               s=21, alpha=.85, edgecolors="white", linewidths=.35, zorder=3)
    if selected is not None:
        b = display.branches[selected]
        ax.scatter(float(b.birth), float(b.death), s=120, facecolors="none", edgecolors=ORANGE, lw=1.8, zorder=4)
    ax.set(xlim=(-.025, limit), ylim=(-.025, limit), xlabel="birth：成分が生まれる H", ylabel="death：他の成分へ合流する H")
    style_axis(ax)
    return points


def draw_barcode(ax, display, *, rows=None, chain=(), label_rows=False):
    import matplotlib.pyplot as plt
    order = tuple(rows) if rows is not None else display.depth_first_order()
    row = {branch: i for i, branch in enumerate(order)}
    cap = float(display.boundary_height)
    for b in display.branches:
        y = row[b.id]
        if b.parent_survivor is not None:
            ax.plot([float(b.death)] * 2, [y, row[b.parent_survivor]], color="#9babb9", lw=.5, alpha=.45, zorder=1)
        color = plt.cm.viridis(float(b.display_end - b.birth) / cap)
        ax.plot([float(b.birth), float(b.display_end)], [y, y], color=color,
                lw=1.2 if len(order) > 20 else 3, zorder=2)
        if b.death is None:
            ax.plot(float(b.display_end), y, marker=">", color=INK, ms=5, clip_on=False)
    for ident in chain:
        b = display.branches[ident]
        y = row[ident]
        ax.plot([float(b.birth), float(b.display_end)], [y, y], color=ORANGE, lw=2, zorder=5)
        if b.parent_survivor is not None:
            target = row[b.parent_survivor]
            ax.plot([float(b.death)] * 2, [y, target], color=ORANGE, lw=1.1, zorder=4)
            ax.scatter(float(b.death), target, s=15, color=ORANGE, zorder=6)
    ax.set(xlim=(-.02, cap + .035), ylim=(len(order) - .5, -.7), xlabel="Hamiltonian H", ylabel="主表現の階層に沿った枝の行")
    if label_rows:
        ax.set_yticks(range(len(order)), [f"birth={display.branches[i].birth}" for i in order])
    else:
        ax.set_yticks([0, len(order) // 2, len(order) - 1], [1, len(order) // 2 + 1, len(order)])
    style_axis(ax)
    ax.yaxis.grid(False)


def draw_overview(flow, display, leaves, matrix, pi_image, folder):
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.subplots_adjust(left=.075, right=.95, top=.855, bottom=.19, hspace=.58, wspace=.30)
    fig.text(.055, .955, "同じ主表現から作る、4つの俯瞰表示", fontsize=25, weight="bold")
    fig.text(.055, .913, "128渦・127合流。文字を表示せず、寿命の分布と接続の階層を読み分ける。", fontsize=13, color=MUTED)
    selected = selected_chain(display)
    ax = axes[0, 0]
    points = draw_pd(ax, display, selected[0], connection_color=True)
    fig.colorbar(points, ax=ax, pad=.025, fraction=.035, label="合流先の枝のbirth β")
    ax.set_title("A  接続PD：127点＋親birthの色", loc="left", fontsize=16, pad=12)
    ax.text(0, -.27, "点=(birth, death)、色=親のbirth。色を除くと通常のPD。", transform=ax.transAxes, fontsize=10, color=MUTED)
    ax = axes[0, 1]
    draw_barcode(ax, display, chain=selected)
    ax.set_title("B  接続付き barcode：128本", loc="left", fontsize=16, pad=12)
    ax.text(0, -.25, "縦線が合流先。橙は1本の枝から親をたどる経路。", transform=ax.transAxes, fontsize=10, color=MUTED)
    ax = axes[1, 0]
    mat = np.asarray(matrix, dtype=float)
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=float(flow.cap), interpolation="nearest", aspect="auto")
    ax.set_title("C  合流高さの行列：128×128", loc="left", fontsize=16, pad=12)
    ax.set(xlabel="渦中心 j：階層順", ylabel="渦中心 i：同じ順序")
    ax.set_xticks([0, 31, 63, 95, 127], [1, 32, 64, 96, 128])
    ax.set_yticks([0, 31, 63, 95, 127], [1, 32, 64, 96, 128])
    fig.colorbar(im, ax=ax, pad=.025, fraction=.035, label="2つの成分が初めて合流する H")
    ax.text(0, -.27, "非対角＝合流H、対角＝birth。暗いブロックは早くまとまる群。", transform=ax.transAxes, fontsize=10, color=MUTED)
    ax = axes[1, 1]
    cap = float(flow.cap)
    im = ax.imshow(pi_image, origin="lower", extent=(0, cap, 0, cap), aspect="auto", cmap="magma", interpolation="nearest")
    ax.set_title("D  Persistence image：32×32", loc="left", fontsize=16, pad=12)
    ax.set(xlabel="birth", ylabel="寿命 death − birth")
    fig.colorbar(im, ax=ax, pad=.025, fraction=.035, label="寿命で重み付けした画素積分")
    ax.text(0, -.25, "固定1024数値へ集約。大量の標本・ML用。接続先は失う。", transform=ax.transAxes, fontsize=10, color=MUTED)
    fig.text(.055, .063, "Aの数値(b,d,β)とBの親接続は、この限定treeを復元可能。Cは階層を保持。Dは親接続を除いたH₀ PHの要約。", fontsize=11, color=INK)
    fig.text(.055, .028, "最古の1成分はdeath=∞：Bでは境界H=1.2まで描き、右向き三角で打ち切りを表示。画面座標の安定性は別課題。", fontsize=10.5, color=MUTED)
    save(fig, folder, "overview_views")


def draw_tree(ax, tree):
    leaves, _ = cophenetic_matrix(tree)
    xs = {v: i for i, v in enumerate(leaves)}
    for v in sorted(range(len(tree.heights)), key=tree.heights.__getitem__):
        if tree.children[v]:
            xs[v] = sum(xs[c] for c in tree.children[v]) / len(tree.children[v])
    for a, b in tree.edges:
        ax.plot([xs[a], xs[b]], [float(tree.heights[a]), float(tree.heights[b])], color=BLUE, lw=2)
    for v in range(len(tree.heights)):
        ax.scatter(xs[v], float(tree.heights[v]), s=45, marker="s" if v == tree.boundary else "o", color=INK)
        ax.annotate(str(tree.heights[v]), (xs[v], float(tree.heights[v])), xytext=(7, 0), textcoords="offset points", fontsize=10)
    ax.set(xticks=[], ylabel="H", ylim=(-.4, 7.5))
    style_axis(ax)


def draw_collision(folder):
    import matplotlib.pyplot as plt
    first, second = pd_collision_examples()
    da, db = decompose_branches(first), decompose_branches(second)
    assert da.finite_pairs() == db.finite_pairs()
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.subplots_adjust(left=.065, right=.96, top=.82, bottom=.15, wspace=.36, hspace=.4)
    fig.text(.045, .94, "PDが同じでも、接続構造は異なる", fontsize=25, weight="bold")
    fig.text(.045, .89, "同じ3点 (3,4), (2,5), (1,6) と、同じessential birth=0。接続を保存する表示が必要。", fontsize=12, color=MUTED)
    for col, (tree, data, title) in enumerate(((first, da, "連鎖型"), (second, db, "二群型"))):
        draw_tree(axes[0, col], tree)
        axes[0, col].set_title(title, fontsize=15)
        draw_barcode(axes[1, col], data, chain=tuple(range(4)), label_rows=True)
        axes[1, col].set_ylabel("")
    draw_pd(axes[0, 2], da)
    axes[0, 2].set_title("両方とも同じPD", fontsize=15)
    axes[1, 2].axis("off")
    axes[1, 2].text(0, .95, "横棒だけでは区別できない。\n\n縦の合流線を残すと、\nどの枝がどの枝へ付くかが分かる。\n\nこの数値と接続から\n元の高さ付きtreeを復元できる。", fontsize=13, linespacing=1.5, va="top")
    fig.text(.045, .055, "復元の対象は今回のmerge tree。辺の途中のregular頂点は除く。全COTや安定な枝対応を保証するものではありません。", fontsize=11, color=MUTED)
    save(fig, folder, "same_pd_different_connections")


def build_data(n_wells=128, seed=20261203):
    start = perf_counter()
    flow = make_complex_flow(n_wells, seed)
    # All summaries consume the serialized-and-restored primary object only.
    primary = OrbitTree.from_dict(flow.tree.to_dict())
    display = decompose_branches(primary)
    reconstructed = reconstruct_tree(display)
    rebuilt_display = decompose_branches(reconstructed)
    assert rebuilt_display.boundary_height == display.boundary_height
    assert rebuilt_display.orientation == display.orientation
    assert [(b.birth, b.death, b.parent_survivor) for b in display.branches] == [
        (b.birth, b.death, b.parent_survivor) for b in rebuilt_display.branches]
    assert primary.decode_interior_word() == reconstructed.decode_interior_word()
    atoms = display.to_numeric_atoms()
    atom_tree = reconstruct_from_atoms(atoms)
    assert decompose_branches(atom_tree).to_numeric_atoms() == atoms
    leaves, matrix = cophenetic_matrix(primary)
    cap = float(flow.cap)
    pi_args = {"bounds": (0., cap, 0., cap), "resolution": 32, "sigma": .04, "weight_scale": cap}
    pi_image = persistence_image(display.finite_pairs(), **pi_args)
    runtime = perf_counter() - start
    max_p = sqrt(float(flow.cap - min(flow.critical_heights)))
    assert 2 * .48 * max_p < 2.4
    assert 2.1 + 2.4 / 64 - .48 * max_p > 0
    report = {
        "schema": "complex-flow-views-v1", "source": flow.to_dict(),
        "primary": primary.to_dict(), "connected_branches": display.to_dict(),
        "numeric_atoms": atoms,
        "leaf_order": list(leaves), "cophenetic_matrix": [[str(v) for v in row] for row in matrix],
        "persistence_image_parameters": pi_args, "persistence_image": pi_image,
        "essential_death": None, "essential_display_cap": str(flow.cap),
        "counts": {"centers": n_wells, "saddles": n_wells - 1,
                   "primary_vertices": len(primary.heights), "primary_edges": len(primary.edges),
                   "finite_pd_points": len(display.finite_pairs()), "bars": len(display.branches)},
        "embedding": {"omega": "2*pi/64", "radial_slope": 2.4 / 64, "p_coefficient": -.48,
                      "inner_radius": 2.1, "q_offset": -flow.canonical_bounds()[0] + 1,
                      "radial_pitch": 2.4, "max_tube_width": 2 * .48 * max_p,
                      "positive_determinant": True, "injective_on_disk": True,
                      "physical_velocity": "DF * X_H0 / det(DF)"},
        "validation": {"branch_reconstruction": True, "numeric_atoms_reconstruction": True,
                       "restricted_interior_word_equal": True,
                       "interpolation_used_for_primary": False},
        "computation_seconds_excluding_curves_rendering_and_serialization": runtime,
        "scope": "known C2 disk multiwell only; PD/PI ordinary H0; not a full stable PCOT invariant",
    }
    return report, flow, display, leaves, matrix, pi_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/complex_flow"))
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--wells", type=int, default=128)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report, flow, display, leaves, matrix, pi_image = build_data(args.wells)
    if not args.data_only:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": ["IPAexGothic", "DejaVu Sans"], "font.size": 11,
                             "text.color": INK, "axes.labelcolor": INK,
                             "axes.unicode_minus": False, "svg.fonttype": "path"})
        if args.wells != 128:
            raise ValueError("figure labels currently target 128 wells; use --data-only for other counts")
        curves = flow_curves(flow)
        report["drawing_geometry_checks"] = verify_drawing_geometry(flow)
        report["drawing_regular_level_components"] = len(curves[0])
        draw_field(flow, display, curves, args.output_dir)
        draw_overview(flow, display, leaves, matrix, pi_image, args.output_dir)
        draw_collision(args.output_dir)
        from .explorer import write_explorer
        write_explorer(display, args.output_dir / "explorer.html")
    (args.output_dir / "data.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / "compact_atoms.json").write_text(json.dumps(report["numeric_atoms"], indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False))
    print(f"Wrote verified primary/branch/matrix/image data to {args.output_dir}")


if __name__ == "__main__":
    main()
