"""Matplotlib visualizations for Measured PCOT (Flow-Area Barcode, Height x Core Area
PCOT Diagram, 2D Barrier Image, and Time-Series Vortex Tracking)."""

from __future__ import annotations

import numpy as np

from ..measured_pcot import (
    MeasuredReebGraph,
    MeasureNetwork,
    barrier_image,
    extract_reeb_vortex_features,
)
from ..measured_series import MeasuredSeriesTracking


def _layout_reeb_x(rg: MeasuredReebGraph) -> dict[int, float]:
    n = len(rg.nodes)
    if n == 0:
        return {}
    deg = [0] * n
    adj: list[list[int]] = [[] for _ in range(n)]
    for a in rg.arcs:
        deg[a.lo] += 1
        deg[a.hi] += 1
        adj[a.lo].append(a.hi)
        adj[a.hi].append(a.lo)

    leaves = [nd.node_id for nd in rg.nodes if deg[nd.node_id] <= 1]
    leaves.sort(key=lambda i: (0 if rg.nodes[i].kind == "min" else 1, rg.nodes[i].height, i))
    x_pos: dict[int, float] = {}
    if leaves:
        for idx, nid in enumerate(leaves):
            x_pos[nid] = float(idx)
    else:
        for idx, nd in enumerate(sorted(rg.nodes, key=lambda d: d.height)):
            x_pos[nd.node_id] = float(idx % 2)

    mid = 0.5 * (len(leaves) - 1) if leaves else 0.5
    for nd in rg.nodes:
        if nd.node_id not in x_pos:
            x_pos[nd.node_id] = mid

    leaf_set = set(leaves)
    for _ in range(40):
        new_x = dict(x_pos)
        for nd in rg.nodes:
            nid = nd.node_id
            if nid in leaf_set or not adj[nid]:
                continue
            new_x[nid] = float(np.mean([x_pos[nb] for nb in adj[nid]]))
        x_pos = new_x
    return x_pos


def draw_flow_area_barcode(
    ax,
    rg: MeasuredReebGraph,
    *,
    title: str = "Flow-Area Barcode (width = area density)",
    max_half_width: float = 0.38,
    n_profile_bins: int = 24,
    min_label_area: float = 0.03,
) -> None:
    """Draw the Flow-Area Barcode of a MeasuredReebGraph onto a Matplotlib Axes.

    Vertical axis: height h (stream function / energy).
    Each Reeb arc is rendered as a vertical ribbon spanning [h_lo, h_hi] whose width
    reflects local area density d nu / d h (orbital period density), with dashed
    horizontal connectors at saddles and blue/red/purple color coding for CCW min
    basins, CW max peaks, and interior shared bands.
    """
    n = len(rg.nodes)
    deg = [0] * n
    for a in rg.arcs:
        deg[a.lo] += 1
        deg[a.hi] += 1

    node_x_raw = _layout_reeb_x(rg)

    def _arc_sort_key(a):
        lo_nd = rg.nodes[a.lo]
        hi_nd = rg.nodes[a.hi]
        is_min_leaf = deg[a.lo] == 1 and lo_nd.kind == "min"
        is_max_leaf = deg[a.hi] == 1 and hi_nd.kind == "max"
        grp = 0 if is_min_leaf else (2 if is_max_leaf else 1)
        xc = 0.5 * (node_x_raw[a.lo] + node_x_raw[a.hi])
        return (grp, xc, lo_nd.height, hi_nd.height, a.arc_id)

    sorted_arcs = sorted(rg.arcs, key=_arc_sort_key)
    arc_x = {a.arc_id: float(lane) for lane, a in enumerate(sorted_arcs)}

    profiles: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    all_pos_dens: list[np.ndarray] = []
    for a in sorted_arcs:
        h0 = rg.nodes[a.lo].height
        h1 = rg.nodes[a.hi].height
        span = max(h1 - h0, 1e-9)
        all_h = list(a.points_h)
        all_m = list(a.points_m)
        if deg[a.lo] == 1:
            all_h.append(h0)
            all_m.append(rg.nodes[a.lo].own_mass)
        if deg[a.hi] == 1:
            all_h.append(h1)
            all_m.append(rg.nodes[a.hi].own_mass)
        hs = np.linspace(h0, h1, n_profile_bins)
        dh = span / max(1, n_profile_bins - 1)
        dens = np.zeros(n_profile_bins, dtype=float)
        if all_h:
            ah = np.asarray(all_h, dtype=float)
            am = np.asarray(all_m, dtype=float)
            bw = max(dh * 1.15, span * 0.09)
            K = np.exp(-0.5 * ((hs[:, None] - ah[None, :]) / bw) ** 2)
            col_sum = np.sum(K, axis=0) * dh
            col_sum = np.where(col_sum > 0, col_sum, 1.0)
            dens = K @ (am / col_sum)
        area = float(sum(all_m))
        profiles[a.arc_id] = (hs, dens, area)
        if dens.size and np.any(dens > 0):
            all_pos_dens.append(dens[dens > 0])

    ref_dens = (
        max(float(np.percentile(np.concatenate(all_pos_dens), 90)), 1e-12)
        if all_pos_dens
        else 1.0
    )

    for nd in rg.nodes:
        inc_arcs = [a.arc_id for a in rg.arcs if a.lo == nd.node_id or a.hi == nd.node_id]
        if len(inc_arcs) >= 2:
            xs = [arc_x[aid] for aid in inc_arcs]
            ax.plot(
                [min(xs), max(xs)],
                [nd.height, nd.height],
                color="#444444",
                linestyle="--",
                linewidth=1.1,
                alpha=0.75,
                zorder=1,
            )
            for xv in xs:
                ax.scatter([xv], [nd.height], color="#222222", s=16, zorder=4)

    for a in sorted_arcs:
        x0 = arc_x[a.arc_id]
        hs, dens, area = profiles[a.arc_id]
        ratio = np.clip(dens / ref_dens, 0.0, 1.2) / 1.2
        hw = max_half_width * np.sqrt(ratio)
        hw_vis = np.maximum(hw, 0.01) if area >= 0.003 else np.full_like(hw, 0.012)

        lo_nd = rg.nodes[a.lo]
        hi_nd = rg.nodes[a.hi]
        if deg[a.lo] == 1 and lo_nd.kind == "min":
            color = "#2b6cb0"
        elif deg[a.hi] == 1 and hi_nd.kind == "max":
            color = "#c53030"
        else:
            color = "#6b46c1"

        ax.fill_betweenx(
            hs, x0 - hw_vis, x0 + hw_vis, color=color, alpha=0.68, edgecolor=color, lw=0.8, zorder=2
        )
        ax.plot([x0, x0], [lo_nd.height, hi_nd.height], color="#1a202c", lw=0.5, alpha=0.45, zorder=3)

        if deg[a.lo] == 1:
            mk = "s" if lo_nd.touches_boundary else "o"
            ax.scatter([x0], [lo_nd.height], color=color, edgecolor="black", s=34, marker=mk, zorder=5)
        if deg[a.hi] == 1:
            mk = "s" if hi_nd.touches_boundary else "^"
            ax.scatter([x0], [hi_nd.height], color=color, edgecolor="black", s=34, marker=mk, zorder=5)

        if area >= min_label_area:
            ymid = 0.5 * (lo_nd.height + hi_nd.height)
            ax.text(
                x0,
                ymid,
                f"{100 * area:.0f}%",
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="white",
                bbox={"boxstyle": "round,pad=0.12", "fc": "black", "alpha": 0.45, "ec": "none"},
                zorder=6,
            )

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylabel("Height $h$ (stream function / energy)")
    ax.set_xlabel("Orbit bands (shaded width $\\propto \\sqrt{d\\nu/dh}$)")
    ax.set_xticks(range(len(sorted_arcs)))
    ax.set_xticklabels([f"b{i}" for i in range(len(sorted_arcs))], fontsize=8)
    ax.grid(axis="y", alpha=0.25)


def draw_height_area_diagram(
    ax,
    rg: MeasuredReebGraph,
    *,
    prune_volume: float | None = None,
    title: str = "Height ($\\Delta h$) × Core Area ($A_{\\mathrm{eff}}$) PCOT Diagram",
) -> None:
    """Plot vortex features in (height persistence dh, effective core area A_eff = V / dh)."""
    feats = extract_reeb_vortex_features(rg)
    if not feats:
        ax.set_title(title)
        return
    max_dh = max(f.dh for f in feats) * 1.15 + 1e-6
    max_a = max(f.effective_area for f in feats) * 1.25 + 0.02

    dh_g = np.linspace(max_dh * 0.02, max_dh, 200)
    vols = sorted({f.excess_volume for f in feats if f.excess_volume > 0})
    guide_vols = []
    if prune_volume is not None and prune_volume > 0:
        guide_vols.append((prune_volume, "--"))
    if vols:
        for q in (0.5, 0.85):
            vq = float(np.quantile(vols, q))
            if vq > 0 and (prune_volume is None or abs(vq - prune_volume) > 0.1 * vq):
                guide_vols.append((vq, ":"))
    for vc, sty in guide_vols:
        ax.plot(dh_g, vc / dh_g, color="#666666", ls=sty, lw=1.0 if sty == "--" else 0.8, alpha=0.65)

    for f in feats:
        col = "#2b6cb0" if f.sign < 0 else "#c53030"
        mk = "^" if f.sign > 0 else "o"
        is_pruned = prune_volume is not None and f.excess_volume < prune_volume
        ax.scatter(
            [f.dh],
            [f.effective_area],
            color="none" if is_pruned else col,
            edgecolor=col,
            s=90 if not is_pruned else 55,
            lw=1.6 if is_pruned else 0.9,
            marker=mk,
            zorder=5,
        )

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Height persistence $\\Delta h$ (flux)")
    ax.set_ylabel("Effective core area $A_{\\mathrm{eff}} = V / \\Delta h$")
    ax.set_xlim(0.0, max_dh)
    ax.set_ylim(-0.01 * max_a, max_a)
    ax.grid(alpha=0.25)


def draw_barrier_image(
    ax,
    mn: MeasureNetwork,
    *,
    res: int = 24,
    max_dh: float | None = None,
    max_eb: float | None = None,
    title: str = "2D PCOT Barrier Image",
    cmap: str = "magma",
):
    """Draw the 2D PCOT Barrier Image (|dh|, excess barrier E_f = w_f - |dh|)."""
    mdh = max(float(np.abs(mn.heights[:, None] - mn.heights[None, :]).max()), 1e-6) if max_dh is None else max_dh
    eb_raw = np.maximum(0.0, mn.W - np.abs(mn.heights[:, None] - mn.heights[None, :]))
    meb = max(float(eb_raw.max()), 1e-6) if max_eb is None else max_eb
    img = barrier_image(mn, res=res, max_dh=mdh, max_eb=meb)
    im = ax.imshow(img.T, origin="lower", extent=[0, mdh, 0, meb], aspect="auto", cmap=cmap)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("$|h(x) - h(y)|$")
    ax.set_ylabel("Excess saddle barrier $E_f(x,y)$")
    return im


def draw_tracking_diagram(
    ax,
    tracking: MeasuredSeriesTracking,
    *,
    title: str = "FGW Vortex Tracking Over Time (width $\\propto$ area)",
) -> None:
    """Plot tracked vortex/band trajectories across time with merge/split event markers."""
    for tr in tracking.tracks:
        col = "#2b6cb0" if tr.sign < 0 else ("#c53030" if tr.sign > 0 else "#6b46c1")
        ts = np.asarray(tr.times, dtype=float)
        ys = np.asarray(tr.heights_mid, dtype=float)
        areas = np.asarray(tr.areas, dtype=float)
        if len(ts) == 1:
            ax.scatter(ts, ys, color=col, s=30 + 300 * areas[0], edgecolor="black", lw=0.6, zorder=4)
            continue
        for i in range(len(ts) - 1):
            lw = 1.0 + 10.0 * 0.5 * (areas[i] + areas[i + 1])
            ax.plot(ts[i : i + 2], ys[i : i + 2], color=col, lw=lw, alpha=0.82, solid_capstyle="round", zorder=3)
        ax.scatter(ts, ys, color=col, s=18 + 180 * areas, edgecolor="black", lw=0.5, zorder=4)

    # Highlight merge and split events
    for st in tracking.steps:
        s1 = tracking.arc_summaries[st.step]
        s2 = tracking.arc_summaries[st.step + 1]
        for ev in st.events:
            if ev.kind == "merge":
                tgt = s2[ev.target_arcs[0]]
                yt = 0.5 * (tgt.lo_height + tgt.hi_height)
                for sid in ev.source_arcs:
                    ys = 0.5 * (s1[sid].lo_height + s1[sid].hi_height)
                    ax.plot([ev.time_from, ev.time_to], [ys, yt], color="#222222", ls="--", lw=1.0, zorder=2)
                ax.scatter([ev.time_to], [yt], marker="v", s=95, color="#f6ad55", edgecolor="black", zorder=6)
            elif ev.kind == "split":
                src = s1[ev.source_arcs[0]]
                ys = 0.5 * (src.lo_height + src.hi_height)
                for tid in ev.target_arcs:
                    yt = 0.5 * (s2[tid].lo_height + s2[tid].hi_height)
                    ax.plot([ev.time_from, ev.time_to], [ys, yt], color="#222222", ls=":", lw=1.0, zorder=2)
                ax.scatter([ev.time_from], [ys], marker="^", s=95, color="#68d391", edgecolor="black", zorder=6)

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Band midpoint height $h$")
    ax.grid(alpha=0.25)
