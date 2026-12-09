"""Time-series FGW vortex tracking and Fused GW barycenters for Measured PCOT."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._measured_ot import fgw_barycenter_solve
from .measured_pcot import (
    MeasuredReebGraph,
    MeasureNetwork,
    coorbit_w1_distance,
    mpcot_fgw_coupling,
    mpcot_fgw_distance,
    reeb_to_measure_network,
)

# ---------------------------------------------------------------------------
# 1. Time-Series Vortex Tracking via Frame-to-Frame FGW Optimal Transport
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArcSummary:
    """Compact summary of one Reeb arc in a time frame."""

    arc_id: int
    role: str  # "min_leaf", "max_leaf", "interior"
    sign: int  # -1 for min_leaf, +1 for max_leaf, 0 for interior
    lo_height: float
    hi_height: float
    dh: float
    area: float
    touches_boundary: bool


@dataclass(frozen=True)
class TrackingEvent:
    """Topological mass-transfer event between frame t and frame t + 1."""

    step: int
    time_from: float
    time_to: float
    kind: str  # "continue", "merge", "split", "birth", "death"
    source_arcs: tuple[int, ...]
    target_arcs: tuple[int, ...]
    transferred_mass: float


@dataclass(frozen=True)
class TrackingStep:
    """Optimal transport coupling and arc-level transfer between consecutive frames."""

    step: int
    time_from: float
    time_to: float
    tlb_distance: float
    fgw_distance: float
    coorbit_distance: float
    node_coupling: np.ndarray  # shape (K_t, K_{t+1})
    arc_transfer: np.ndarray  # shape (A_t, A_{t+1})
    events: tuple[TrackingEvent, ...]


@dataclass(frozen=True)
class VortexTrack:
    """Continuous trajectory of a tracked Reeb arc across time."""

    track_id: int
    role: str
    sign: int
    frame_indices: tuple[int, ...]
    times: tuple[float, ...]
    arc_ids: tuple[int, ...]
    areas: tuple[float, ...]
    dhs: tuple[float, ...]
    heights_mid: tuple[float, ...]


@dataclass(frozen=True)
class MeasuredSeriesTracking:
    """Full tracking report across an ordered sequence of MeasuredReebGraphs."""

    times: tuple[float, ...]
    graphs: tuple[MeasuredReebGraph, ...]
    networks: tuple[MeasureNetwork, ...]
    arc_summaries: tuple[tuple[ArcSummary, ...], ...]
    steps: tuple[TrackingStep, ...]
    tracks: tuple[VortexTrack, ...]

    @property
    def step_fgw_distances(self) -> np.ndarray:
        return np.array([s.fgw_distance for s in self.steps], dtype=float)

    @property
    def step_tlb_distances(self) -> np.ndarray:
        return np.array([s.tlb_distance for s in self.steps], dtype=float)

    @property
    def step_coorbit_distances(self) -> np.ndarray:
        return np.array([s.coorbit_distance for s in self.steps], dtype=float)

    def events_by_kind(self, kind: str) -> list[TrackingEvent]:
        return [ev for st in self.steps for ev in st.events if ev.kind == kind]


def _summarize_arcs(rg: MeasuredReebGraph) -> tuple[ArcSummary, ...]:
    deg = [0] * len(rg.nodes)
    for a in rg.arcs:
        deg[a.lo] += 1
        deg[a.hi] += 1
    out: list[ArcSummary] = []
    for a in rg.arcs:
        lo_nd = rg.nodes[a.lo]
        hi_nd = rg.nodes[a.hi]
        is_min = deg[a.lo] == 1 and lo_nd.kind == "min"
        is_max = deg[a.hi] == 1 and hi_nd.kind == "max"
        if is_min and not is_max:
            role, sign = "min_leaf", -1
        elif is_max and not is_min:
            role, sign = "max_leaf", 1
        elif is_min and is_max:
            role, sign = "interior", 0
        else:
            role, sign = "interior", 0
        out.append(
            ArcSummary(
                arc_id=a.arc_id,
                role=role,
                sign=sign,
                lo_height=lo_nd.height,
                hi_height=hi_nd.height,
                dh=hi_nd.height - lo_nd.height,
                area=rg.arc_mass(a.arc_id),
                touches_boundary=a.touches_boundary or lo_nd.touches_boundary or hi_nd.touches_boundary,
            )
        )
    return tuple(out)


def _aggregate_arc_transfer(
    m1: MeasureNetwork,
    m2: MeasureNetwork,
    T: np.ndarray,
    n_arcs_1: int,
    n_arcs_2: int,
) -> np.ndarray:
    """Aggregate node-level OT plan T onto (n_arcs_1, n_arcs_2) arc-level mass transfer."""
    mat = np.zeros((n_arcs_1, n_arcs_2), dtype=float)
    a1 = m1.arc_index
    a2 = m2.arc_index
    if a1 is None or a2 is None:
        return mat
    for i in range(len(a1)):
        ai = int(a1[i])
        if ai < 0 or ai >= n_arcs_1:
            continue
        for j in range(len(a2)):
            aj = int(a2[j])
            if aj < 0 or aj >= n_arcs_2:
                continue
            mat[ai, aj] += float(T[i, j])
    return mat


def track_measured_series(
    times: Sequence[float],
    graphs: Sequence[MeasuredReebGraph],
    *,
    min_excess_volume: float = 0.0,
    max_arcs: int | None = 28,
    arc_bins: int = 3,
    alpha: float = 0.30,
    use_boundary: bool = True,
    cap_scale: float | None = None,
    min_transfer_fraction: float = 0.25,
    min_arc_mass: float = 0.005,
) -> MeasuredSeriesTracking:
    """Track vortex/orbit bands across a time series via numerical FGW couplings.

    For each consecutive pair (t, t + 1):
      - Solves FGW coupling T_t in Pi(nu_t, nu_{t+1}).
      - Aggregates T_t onto Reeb arcs to detect continuations, merges, splits, births, deaths.
      - Chains primary continuations into persistent VortexTrack trajectories.
    """
    t_tuple = tuple(float(t) for t in times)
    if len(t_tuple) != len(graphs) or len(graphs) < 1:
        raise ValueError("times and graphs must have identical non-empty lengths")
    if any(t_tuple[i] >= t_tuple[i + 1] for i in range(len(t_tuple) - 1)):
        raise ValueError("times must be strictly increasing")

    proc_graphs: list[MeasuredReebGraph] = []
    networks: list[MeasureNetwork] = []
    summaries: list[tuple[ArcSummary, ...]] = []
    for rg in graphs:
        if min_excess_volume > 0.0 or (max_arcs is not None and len(rg.arcs) > max_arcs):
            rg_use, _ = rg.coarsen(min_excess_volume=min_excess_volume, max_arcs=max_arcs)
        else:
            rg_use = rg
        proc_graphs.append(rg_use)
        networks.append(reeb_to_measure_network(rg_use, arc_bins=arc_bins))
        summaries.append(_summarize_arcs(rg_use))

    steps: list[TrackingStep] = []
    # Track assignment: (frame_idx, arc_id) -> track_id
    arc_to_track: dict[tuple[int, int], int] = {}
    track_points: dict[int, list[tuple[int, ArcSummary]]] = {}
    next_tid = 0

    # Initialize tracks at frame 0 for all significant arcs
    for arc_s in summaries[0]:
        if arc_s.area >= min_arc_mass:
            arc_to_track[(0, arc_s.arc_id)] = next_tid
            track_points[next_tid] = [(0, arc_s)]
            next_tid += 1

    for k in range(len(proc_graphs) - 1):
        m1, m2 = networks[k], networks[k + 1]
        s1, s2 = summaries[k], summaries[k + 1]
        tlb_d, fgw_d, T = mpcot_fgw_coupling(
            m1,
            m2,
            alpha=alpha,
            use_boundary=use_boundary,
            cap_scale=cap_scale,
            p=2,
            n_restarts=2,
        )
        cw1 = coorbit_w1_distance(m1, m2)
        transfer = _aggregate_arc_transfer(m1, m2, T, len(s1), len(s2))

        # Identify significant directed links a -> b among significant arcs
        out_links: dict[int, list[tuple[int, float]]] = {a.arc_id: [] for a in s1}
        in_links: dict[int, list[tuple[int, float]]] = {b.arc_id: [] for b in s2}
        for a in s1:
            if a.area < min_arc_mass:
                continue
            row_tot = max(float(transfer[a.arc_id].sum()), 1e-15)
            for b in s2:
                if b.area < min_arc_mass:
                    continue
                col_tot = max(float(transfer[:, b.arc_id].sum()), 1e-15)
                val = float(transfer[a.arc_id, b.arc_id])
                if val <= 0.0:
                    continue
                f_fwd = val / row_tot
                f_bwd = val / col_tot
                if max(f_fwd, f_bwd) >= min_transfer_fraction and val >= 0.35 * min_arc_mass:
                    out_links[a.arc_id].append((b.arc_id, val))
                    in_links[b.arc_id].append((a.arc_id, val))

        events: list[TrackingEvent] = []
        used_sources: set[int] = set()
        used_targets: set[int] = set()

        # 1. Merges: >= 2 significant sources feeding one target
        for b in s2:
            srcs = in_links[b.arc_id]
            if len(srcs) >= 2:
                src_ids = tuple(sorted(sid for sid, _ in srcs))
                tot_m = float(sum(v for _, v in srcs))
                events.append(
                    TrackingEvent(k, t_tuple[k], t_tuple[k + 1], "merge", src_ids, (b.arc_id,), tot_m)
                )
                used_sources.update(src_ids)
                used_targets.add(b.arc_id)
                # Dominant incoming source continues its track ID into merged target
                dom_src = max(srcs, key=lambda x: x[1])[0]
                if (k, dom_src) in arc_to_track:
                    tid = arc_to_track[(k, dom_src)]
                    arc_to_track[(k + 1, b.arc_id)] = tid
                    track_points[tid].append((k + 1, b))

        # 2. Splits: one source feeding >= 2 significant targets
        for a in s1:
            tgts = out_links[a.arc_id]
            if len(tgts) >= 2:
                tgt_ids = tuple(sorted(tid for tid, _ in tgts))
                tot_m = float(sum(v for _, v in tgts))
                events.append(
                    TrackingEvent(k, t_tuple[k], t_tuple[k + 1], "split", (a.arc_id,), tgt_ids, tot_m)
                )
                used_sources.add(a.arc_id)
                used_targets.update(tgt_ids)
                # Dominant target inherits source's track; secondary targets start new tracks
                dom_tgt = max(tgts, key=lambda x: x[1])[0]
                for tid_arc, _ in tgts:
                    if (k + 1, tid_arc) in arc_to_track:
                        continue
                    if tid_arc == dom_tgt and (k, a.arc_id) in arc_to_track:
                        tid = arc_to_track[(k, a.arc_id)]
                        arc_to_track[(k + 1, tid_arc)] = tid
                        track_points[tid].append((k + 1, s2[tid_arc]))
                    else:
                        arc_to_track[(k + 1, tid_arc)] = next_tid
                        track_points[next_tid] = [(k + 1, s2[tid_arc])]
                        next_tid += 1

        # 3. Clean 1-to-1 continuations
        for a in s1:
            if a.arc_id in used_sources or len(out_links[a.arc_id]) != 1:
                continue
            b_id, val = out_links[a.arc_id][0]
            if b_id in used_targets or len(in_links[b_id]) != 1:
                continue
            events.append(
                TrackingEvent(k, t_tuple[k], t_tuple[k + 1], "continue", (a.arc_id,), (b_id,), val)
            )
            used_sources.add(a.arc_id)
            used_targets.add(b_id)
            if (k, a.arc_id) in arc_to_track:
                tid = arc_to_track[(k, a.arc_id)]
                arc_to_track[(k + 1, b_id)] = tid
                track_points[tid].append((k + 1, s2[b_id]))
            else:
                arc_to_track[(k + 1, b_id)] = next_tid
                track_points[next_tid] = [(k + 1, s2[b_id])]
                next_tid += 1

        # 4. Deaths (significant sources with no outgoing match)
        for a in s1:
            if a.area >= min_arc_mass and a.arc_id not in used_sources and not out_links[a.arc_id]:
                events.append(
                    TrackingEvent(k, t_tuple[k], t_tuple[k + 1], "death", (a.arc_id,), (), a.area)
                )

        # 5. Births (significant targets with no incoming match)
        for b in s2:
            if b.area >= min_arc_mass and b.arc_id not in used_targets and not in_links[b.arc_id]:
                events.append(
                    TrackingEvent(k, t_tuple[k], t_tuple[k + 1], "birth", (), (b.arc_id,), b.area)
                )
            if b.area >= min_arc_mass and (k + 1, b.arc_id) not in arc_to_track:
                arc_to_track[(k + 1, b.arc_id)] = next_tid
                track_points[next_tid] = [(k + 1, b)]
                next_tid += 1

        steps.append(
            TrackingStep(
                step=k,
                time_from=t_tuple[k],
                time_to=t_tuple[k + 1],
                tlb_distance=tlb_d,
                fgw_distance=fgw_d,
                coorbit_distance=cw1,
                node_coupling=T,
                arc_transfer=transfer,
                events=tuple(events),
            )
        )

    tracks: list[VortexTrack] = []
    for tid in sorted(track_points):
        pts = track_points[tid]
        # Representative role/sign from majority across track
        roles = [p[1].role for p in pts]
        role = max(set(roles), key=roles.count)
        signs = [p[1].sign for p in pts]
        sign = max(set(signs), key=signs.count)
        tracks.append(
            VortexTrack(
                track_id=tid,
                role=role,
                sign=sign,
                frame_indices=tuple(p[0] for p in pts),
                times=tuple(t_tuple[p[0]] for p in pts),
                arc_ids=tuple(p[1].arc_id for p in pts),
                areas=tuple(p[1].area for p in pts),
                dhs=tuple(p[1].dh for p in pts),
                heights_mid=tuple(0.5 * (p[1].lo_height + p[1].hi_height) for p in pts),
            )
        )

    return MeasuredSeriesTracking(
        times=t_tuple,
        graphs=tuple(proc_graphs),
        networks=tuple(networks),
        arc_summaries=tuple(summaries),
        steps=tuple(steps),
        tracks=tuple(tracks),
    )


# ---------------------------------------------------------------------------
# 2. Fused Gromov-Wasserstein Barycenter (Mean Flow / Geodesic Interpolation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MPCOTBarycenterResult:
    """Frechet mean (FGW barycenter) of an ensemble of Measured PCOT MeasureNetworks."""

    barycenter: MeasureNetwork
    weights: np.ndarray
    couplings: tuple[np.ndarray, ...]
    frechet_history: tuple[float, ...]
    distances_to_inputs: tuple[float, ...]
    alpha: float
    cap_scale: float | None = None

    @property
    def mean_distance(self) -> float:
        return float(np.sum(self.weights * np.asarray(self.distances_to_inputs, dtype=float)))


def mpcot_barycenter(
    networks: Sequence[MeasureNetwork],
    *,
    weights: Sequence[float] | None = None,
    n_support: int = 24,
    alpha: float = 0.25,
    use_boundary: bool = True,
    cap_scale: float | None = None,
    max_iter: int = 20,
    tol: float = 1e-6,
    init_index: int | None = None,
) -> MPCOTBarycenterResult:
    """Estimate a fixed-support FGW barycenter by alternating coupling and network updates.

    The support size and initial network can affect this local estimate.
    """
    n_samples = len(networks)
    if n_samples == 0:
        raise ValueError("networks must be non-empty")
    if n_support < 2:
        raise ValueError("n_support must be >= 2")

    w = np.ones(n_samples, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n_samples,) or np.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("weights must be non-negative with positive sum")
    w = w / w.sum()

    def _fwd(x: np.ndarray) -> np.ndarray:
        return x if cap_scale is None else cap_scale * np.tanh(x / cap_scale)

    def _inv(y: np.ndarray) -> np.ndarray:
        if cap_scale is None:
            return y
        scaled = np.clip(y / cap_scale, -0.999, 0.999)
        return cap_scale * np.arctanh(scaled)

    has_bnd = use_boundary and any(m.has_boundary for m in networks)
    structures = [_fwd(m.W) for m in networks]
    masses_list = [m.masses for m in networks]

    if alpha > 0.0:
        features: list[np.ndarray] | None = []
        for m in networks:
            cols = [_fwd(m.h_centered)]
            if has_bnd:
                cols.append(_fwd(m.boundary_dist))
            features.append(np.column_stack(cols))
    else:
        features = None

    C_bary, F_bary, p_bary, couplings, history = fgw_barycenter_solve(
        structures,
        features,
        masses_list,
        w,
        n_support=n_support,
        feat_weight=alpha,
        max_iter=max_iter,
        tol=tol,
        init_index=init_index,
    )

    # Map back to physical height units (exact identity when cap_scale is None)
    W_phys = np.maximum(0.0, _inv(C_bary))
    np.fill_diagonal(W_phys, 0.0)
    W_phys = 0.5 * (W_phys + W_phys.T)

    if F_bary is not None:
        h_cent = _inv(F_bary[:, 0])
        h_cent = h_cent - float(np.sum(p_bary * h_cent))
        bnd_dist = np.maximum(0.0, _inv(F_bary[:, 1])) if has_bnd else np.zeros(n_support)
    else:
        # Estimate centered heights from couplings when alpha == 0
        h_cent = np.zeros(n_support, dtype=float)
        bnd_dist = np.zeros(n_support, dtype=float)
        inv_p = 1.0 / p_bary
        for k, m in enumerate(networks):
            h_cent += float(w[k]) * ((couplings[k] @ m.h_centered) * inv_p)
            if has_bnd:
                bnd_dist += float(w[k]) * ((couplings[k] @ m.boundary_dist) * inv_p)
        h_cent -= float(np.sum(p_bary * h_cent))

    # Reconstruct approximate B_minus / B_plus consistent with W_phys and h_cent
    # (for a tree, B_minus - B_plus = W and B_minus >= max(h_i, h_j), B_plus <= min(h_i, h_j))
    hi_pair = np.maximum(h_cent[:, None], h_cent[None, :])
    lo_pair = np.minimum(h_cent[:, None], h_cent[None, :])
    excess = np.maximum(0.0, W_phys - (hi_pair - lo_pair))
    B_minus = hi_pair + 0.5 * excess
    B_plus = lo_pair - 0.5 * excess

    bary_net = MeasureNetwork(
        heights=h_cent.copy(),
        masses=p_bary,
        W=W_phys,
        B_minus=B_minus,
        B_plus=B_plus,
        h_centered=h_cent,
        boundary_dist=bnd_dist,
        has_boundary=has_bnd,
        arc_index=np.full(n_support, -1, dtype=int),
        node_kind=("barycenter",) * n_support,
    )

    dists = tuple(
        float(
            mpcot_fgw_distance(
                bary_net,
                m,
                alpha=alpha,
                use_boundary=use_boundary,
                cap_scale=cap_scale,
                p=2,
                n_restarts=2,
            )
        )
        for m in networks
    )

    return MPCOTBarycenterResult(
        barycenter=bary_net,
        weights=w,
        couplings=tuple(couplings),
        frechet_history=tuple(history),
        distances_to_inputs=dists,
        alpha=alpha,
        cap_scale=cap_scale,
    )


def mpcot_geodesic(
    m1: MeasureNetwork,
    m2: MeasureNetwork,
    lam: float,
    *,
    alpha: float = 0.25,
    use_boundary: bool = True,
    cap_scale: float | None = None,
    coupling: np.ndarray | None = None,
    support_tol: float = 0.0,
) -> MeasureNetwork:
    """Interpolate uncapped networks on the support of a supplied or estimated FGW coupling.

    A globally optimal coupling with its full positive support yields a
    constant-speed FGW geodesic. The default solver estimates a coupling.
    Positive `support_tol` discards small entries and renormalizes the rest,
    changing the marginals. The nonlinear capped metric is unsupported because
    interpolating capped features need not yield valid centered network heights.
    """
    t = float(lam)
    if not 0.0 <= t <= 1.0:
        raise ValueError("lam must lie in [0, 1]")
    if cap_scale is not None:
        raise ValueError("mpcot_geodesic supports the uncapped FGW metric only (cap_scale=None)")
    if not np.isfinite(support_tol) or support_tol < 0.0:
        raise ValueError("support_tol must be finite and non-negative")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")

    if coupling is None:
        _, _, T = mpcot_fgw_coupling(
            m1, m2, alpha=alpha, use_boundary=use_boundary, cap_scale=cap_scale, p=2, n_restarts=3
        )
    else:
        T = np.asarray(coupling, dtype=float)
        if (
            T.shape != (len(m1.masses), len(m2.masses))
            or not np.all(np.isfinite(T))
            or np.any(T < 0.0)
            or not np.allclose(T.sum(axis=1), m1.masses, rtol=1e-8, atol=1e-9)
            or not np.allclose(T.sum(axis=0), m2.masses, rtol=1e-8, atol=1e-9)
        ):
            raise ValueError("coupling must be finite, non-negative and have the network marginals")

    nz = np.argwhere(T > support_tol)
    if len(nz) == 0:
        raise ValueError("support_tol removed the entire coupling")
    idx1 = nz[:, 0]
    idx2 = nz[:, 1]
    masses = T[idx1, idx2].astype(float)
    masses /= masses.sum()

    W_lam = (1.0 - t) * m1.W[np.ix_(idx1, idx1)] + t * m2.W[np.ix_(idx2, idx2)]
    np.fill_diagonal(W_lam, 0.0)
    W_lam = 0.5 * (W_lam + W_lam.T)

    heights = (1.0 - t) * m1.h_centered[idx1] + t * m2.h_centered[idx2]
    height_origin = float(masses @ heights)
    h_lam = heights - height_origin

    has_bnd = use_boundary and (m1.has_boundary or m2.has_boundary)
    bnd_lam = (
        (1.0 - t) * m1.boundary_dist[idx1] + t * m2.boundary_dist[idx2]
        if has_bnd
        else np.zeros(len(masses), dtype=float)
    )
    # Express both inputs' barrier levels in the same centered height coordinates.
    mean1 = float(m1.masses @ m1.heights)
    mean2 = float(m2.masses @ m2.heights)
    ix1, ix2 = np.ix_(idx1, idx1), np.ix_(idx2, idx2)
    Bm_lam = (1.0 - t) * (m1.B_minus[ix1] - mean1) + t * (m2.B_minus[ix2] - mean2)
    Bp_lam = (1.0 - t) * (m1.B_plus[ix1] - mean1) + t * (m2.B_plus[ix2] - mean2)

    return MeasureNetwork(
        heights=h_lam.copy(),
        masses=masses,
        W=W_lam,
        B_minus=Bm_lam - height_origin,
        B_plus=Bp_lam - height_origin,
        h_centered=h_lam,
        boundary_dist=bnd_lam,
        has_boundary=has_bnd,
        arc_index=np.full(len(masses), -1, dtype=int),
        node_kind=("geodesic",) * len(masses),
    )
