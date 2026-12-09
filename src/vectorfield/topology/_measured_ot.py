"""NumPy/SciPy optimal transport and Fused Gromov-Wasserstein solvers.

Provides exact 1D Wasserstein distances, exact linear EMD via SciPy HiGHS,
multi-start conditional-gradient (Frank-Wolfe) quadratic Fused GW, and
Peyre-Cuturi-Solomon FGW barycenters with zero extra third-party dependencies.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def wasserstein_1d(
    u: np.ndarray,
    v: np.ndarray,
    u_weights: np.ndarray,
    v_weights: np.ndarray,
    *,
    p: int = 1,
) -> float:
    """Exact 1D Wasserstein-1 distance (p=1) or squared Wasserstein-2 distance (p=2)."""
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    uw = np.asarray(u_weights, dtype=float)
    vw = np.asarray(v_weights, dtype=float)

    uo = np.argsort(u_arr, kind="mergesort")
    vo = np.argsort(v_arr, kind="mergesort")
    us = u_arr[uo]
    vs = v_arr[vo]
    uc = np.cumsum(uw[uo])
    vc = np.cumsum(vw[vo])
    uc /= uc[-1]
    vc /= vc[-1]
    uc[-1] = 1.0
    vc[-1] = 1.0

    # Common quantile breakpoints (exact step-function integration)
    qs = np.unique(np.concatenate(([0.0], uc, vc)))
    dq = np.diff(qs)
    keep = dq > 0.0
    if not np.any(keep):
        return 0.0
    q_lo = qs[:-1][keep]
    q_hi = qs[1:][keep]
    dq = dq[keep]
    mid = 0.5 * (q_lo + q_hi)

    iu = np.minimum(np.searchsorted(uc, mid, side="left"), len(us) - 1)
    iv = np.minimum(np.searchsorted(vc, mid, side="left"), len(vs) - 1)
    diff = np.abs(us[iu] - vs[iv])
    if p == 1:
        return float(np.sum(dq * diff))
    if p == 2:
        return float(np.sum(dq * (diff**2)))
    raise ValueError(f"Unsupported Wasserstein order p={p}")


def solve_emd(p: np.ndarray, q: np.ndarray, cost: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact linear optimal transport plan T in Pi(p, q) minimizing <cost, T> via HiGHS."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()
    M = np.asarray(cost, dtype=float)
    n, m = M.shape

    if n == 1:
        T = q_arr.reshape(1, m).copy()
        return T, float(np.sum(T * M))
    if m == 1:
        T = p_arr.reshape(n, 1).copy()
        return T, float(np.sum(T * M))

    # Build sparse full-row-rank equality constraints: n row sums + (m - 1) col sums.
    n_vars = n * m
    # Row constraints: for i in 0..n-1, vars i*m .. i*m + m - 1 sum to p[i]
    row_r = np.repeat(np.arange(n), m)
    row_c = np.arange(n_vars)
    # Column constraints: for j in 0..m-2, vars i*m + j sum to q[j]
    col_j = np.tile(np.arange(m - 1), n)
    col_i = np.repeat(np.arange(n), m - 1)
    col_r = n + col_j
    col_c = col_i * m + col_j

    rows = np.concatenate((row_r, col_r))
    cols = np.concatenate((row_c, col_c))
    data = np.ones(len(rows), dtype=float)
    A_eq = csr_matrix((data, (rows, cols)), shape=(n + m - 1, n_vars))
    b_eq = np.concatenate((p_arr, q_arr[:-1]))

    res = linprog(M.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"Linear optimal transport failed: {res.message}")
    T = np.maximum(0.0, res.x.reshape(n, m))
    # Renormalize tiny solver tolerance drift
    t_sum = T.sum()
    if t_sum > 0:
        T /= t_sum
    return T, float(np.sum(T * M))


def fgw_objective_sq(
    C1: np.ndarray,
    C2: np.ndarray,
    M_sq: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    T: np.ndarray,
    feat_weight: float,
) -> float:
    """Exact quadratic FGW objective:
    (1 - feat_weight) * sum (C1[i,k] - C2[j,l])^2 T[i,j] T[k,l] + feat_weight * <M_sq, T>.
    """
    # Condition on the second source index k. E[(a-X)^2] = (a-E[X])^2 + Var(X)
    # avoids subtracting nearly equal large squared norms for similar networks.
    i, j = np.nonzero(T)
    weights = T[i, j]
    gw_sq = 0.0
    for k, row in enumerate(T):
        support = np.flatnonzero(row)
        if support.size == 0:
            continue
        conditional = row[support] / row[support].sum()
        values = C2[:, support]
        mean = values @ conditional
        variance = ((values - mean[:, None]) ** 2) @ conditional
        gw_sq += p[k] * (weights @ ((C1[i, k] - mean[j]) ** 2) + q @ variance)
    return float((1.0 - feat_weight) * gw_sq + feat_weight * np.sum(M_sq * T))


def solve_fgw_cg(
    C1: np.ndarray,
    C2: np.ndarray,
    M_sq: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    *,
    feat_weight: float = 0.0,
    G0: np.ndarray | None = None,
    max_iter: int = 60,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Frank-Wolfe search with exact quadratic line search for a feasible FGW coupling."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()
    struct_w = 1.0 - feat_weight

    T = np.outer(p_arr, q_arr) if G0 is None else np.asarray(G0, dtype=float).copy()
    const_term = float(p_arr @ (C1**2) @ p_arr + q_arr @ (C2**2) @ q_arr)
    C1_T_C2 = C1 @ T @ C2.T

    def _obj(T_cur: np.ndarray, c1tc2: np.ndarray) -> float:
        gw_sq = max(0.0, const_term - 2.0 * float(np.sum(c1tc2 * T_cur)))
        if feat_weight > 0.0:
            return max(0.0, struct_w * gw_sq + feat_weight * float(np.sum(M_sq * T_cur)))
        return gw_sq

    cur_obj = _obj(T, C1_T_C2)

    for _ in range(max_iter):
        # Gradient up to row/col-constant terms that do not affect linear OT on Pi(p, q)
        grad = -4.0 * struct_w * C1_T_C2
        if feat_weight > 0.0:
            grad = grad + feat_weight * M_sq

        S, _ = solve_emd(p_arr, q_arr, grad)
        D = S - T
        # Exact 1D quadratic line search: L(T + gamma D) = cur_obj + b * gamma + a * gamma^2
        b = float(np.sum(grad * D))
        if b >= -tol:
            break

        C1_D_C2 = C1 @ D @ C2.T
        a = -2.0 * struct_w * float(np.sum(C1_D_C2 * D))
        if a > 1e-15:
            gamma = min(1.0, max(0.0, -b / (2.0 * a)))
        else:
            # Concave or linear along D with b < 0 => optimal step is gamma = 1
            gamma = 1.0

        T_new = T + gamma * D
        C1_T_C2_new = C1_T_C2 + gamma * C1_D_C2
        new_obj = _obj(T_new, C1_T_C2_new)

        if cur_obj - new_obj <= tol * max(1.0, cur_obj):
            if new_obj < cur_obj:
                T = T_new
                cur_obj = new_obj
            break

        T = T_new
        C1_T_C2 = C1_T_C2_new
        cur_obj = new_obj

    return T, max(0.0, cur_obj)


def fgw_barycenter_solve(
    structures: list[np.ndarray],
    features: list[np.ndarray] | None,
    masses_list: list[np.ndarray],
    weights: np.ndarray,
    *,
    n_support: int,
    feat_weight: float = 0.25,
    max_iter: int = 20,
    tol: float = 1e-6,
    init_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, list[np.ndarray], list[float]]:
    """Peyre-Cuturi-Solomon alternating block-coordinate FGW barycenter solver.

    Minimizes sum_k weights[k] * FGW_2( (C_bary, F_bary, p_bary), (C_k, F_k, p_k) )^2.
    Returns (C_bary, F_bary, p_bary, couplings, objective_history).
    """
    n_samples = len(structures)
    if n_samples == 0:
        raise ValueError("Need at least one MeasureNetwork to compute a barycenter")
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    p_bary = np.full(n_support, 1.0 / n_support, dtype=float)

    # Deterministic, structure-preserving adaptive support initialization:
    # starts from the template's exact masses (preserving small 1-2% vortex cores!)
    # and splits only the heaviest atoms until len == n_support (or compresses if larger).
    tpl_idx = int(np.argmax(w)) if init_index is None else int(init_index)
    C_tpl = structures[tpl_idx]
    p_tpl = masses_list[tpl_idx]
    ecc = C_tpl @ p_tpl
    if features is not None:
        order = np.lexsort((ecc, features[tpl_idx][:, 0]))
    else:
        order = np.argsort(ecc)

    if len(p_tpl) <= n_support:
        # Keep every template node at its exact mass, subdividing the heaviest nodes
        # so total support size reaches n_support without blurring small vortex cores.
        pick_list = list(order.tolist())
        masses_work = [float(p_tpl[idx]) for idx in pick_list]
        while len(pick_list) < n_support:
            heaviest = int(np.argmax(masses_work))
            half = 0.5 * masses_work[heaviest]
            masses_work[heaviest] = half
            pick_list.insert(heaviest + 1, pick_list[heaviest])
            masses_work.insert(heaviest + 1, half)
        pick = np.asarray(pick_list, dtype=int)
        p_bary = np.asarray(masses_work, dtype=float)
        p_bary /= p_bary.sum()
    else:
        # Template has more nodes than n_support: merge quantile slices preserving mass
        p_bary = np.full(n_support, 1.0 / n_support, dtype=float)
        cdf = np.cumsum(p_tpl[order])
        cdf /= cdf[-1]
        q_pts = (np.arange(n_support, dtype=float) + 0.5) / n_support
        pick = order[np.minimum(np.searchsorted(cdf, q_pts, side="left"), len(order) - 1)]

    C_bary = C_tpl[np.ix_(pick, pick)].copy()
    np.fill_diagonal(C_bary, 0.0)
    C_bary = 0.5 * (C_bary + C_bary.T)

    has_feat = features is not None and feat_weight > 0.0
    F_bary = features[tpl_idx][pick].copy() if has_feat else None

    # Initialize couplings smartly (exact template transport for tpl_idx,
    # feature/eccentricity-aligned EMD for all others) so Frank-Wolfe avoids flat local minima!
    ecc_bary = C_bary @ p_bary
    couplings: list[np.ndarray] = []
    for k in range(n_samples):
        if k == tpl_idx:
            # Exact mass-preserving transport from barycenter atoms back to their source template nodes
            T0 = np.zeros((n_support, len(p_tpl)), dtype=float)
            for i_b, src_idx in enumerate(pick):
                T0[i_b, src_idx] += p_bary[i_b]
            # Adjust tiny quantile-discretization residual via EMD on exact cost if needed
            col_err = np.max(np.abs(T0.sum(axis=0) - p_tpl))
            if col_err > 1e-9:
                M_init = (ecc_bary[:, None] - (structures[k] @ masses_list[k])[None, :]) ** 2
                if has_feat and F_bary is not None and features is not None:
                    M_init = M_init + np.mean((F_bary[:, None, :] - features[k][None, :, :]) ** 2, axis=-1)
                T0, _ = solve_emd(p_bary, masses_list[k], M_init)
            couplings.append(T0)
        else:
            ecc_k = structures[k] @ masses_list[k]
            M_init = (ecc_bary[:, None] - ecc_k[None, :]) ** 2
            if has_feat and F_bary is not None and features is not None:
                M_init = M_init + np.mean((F_bary[:, None, :] - features[k][None, :, :]) ** 2, axis=-1)
            T0, _ = solve_emd(p_bary, masses_list[k], M_init)
            couplings.append(T0)
    history: list[float] = []

    inv_p = 1.0 / p_bary
    inv_p_outer = np.outer(inv_p, inv_p)

    for _ in range(max_iter):
        new_couplings: list[np.ndarray] = []
        ecc_cur = C_bary @ p_bary
        for k in range(n_samples):
            Ck = structures[k]
            pk = masses_list[k]
            if has_feat and F_bary is not None and features is not None:
                diff = F_bary[:, None, :] - features[k][None, :, :]
                M_sq = np.mean(diff**2, axis=-1)
            else:
                M_sq = np.zeros((n_support, len(pk)), dtype=float)

            # Multi-start: previous coupling + feature/eccentricity EMD + uniform product
            M_align = (ecc_cur[:, None] - (Ck @ pk)[None, :]) ** 2
            if has_feat:
                M_align = M_align + M_sq
            G_align, _ = solve_emd(p_bary, pk, M_align)

            best_T, best_obj = solve_fgw_cg(
                C_bary, Ck, M_sq, p_bary, pk, feat_weight=feat_weight, G0=couplings[k]
            )
            for G_cand in (G_align, None):
                Tc, objc = solve_fgw_cg(
                    C_bary, Ck, M_sq, p_bary, pk, feat_weight=feat_weight, G0=G_cand
                )
                if objc < best_obj:
                    best_T, best_obj = Tc, objc
            new_couplings.append(best_T)

        couplings = new_couplings
        # Closed-form weighted update of C_bary and F_bary
        C_next = np.zeros_like(C_bary)
        for k in range(n_samples):
            C_next += float(w[k]) * (couplings[k] @ structures[k] @ couplings[k].T) * inv_p_outer
        C_next = 0.5 * (C_next + C_next.T)
        np.fill_diagonal(C_next, 0.0)
        C_next = np.maximum(0.0, C_next)

        F_next = None
        if has_feat and F_bary is not None and features is not None:
            F_next = np.zeros_like(F_bary)
            for k in range(n_samples):
                F_next += float(w[k]) * ((couplings[k] @ features[k]) * inv_p[:, None])

        # Re-evaluate true Frechet objective after update
        post_obj = 0.0
        for k in range(n_samples):
            if has_feat and F_next is not None and features is not None:
                diff = F_next[:, None, :] - features[k][None, :, :]
                M_sq = np.mean(diff**2, axis=-1)
            else:
                M_sq = np.zeros((n_support, len(masses_list[k])), dtype=float)
            post_obj += float(w[k]) * fgw_objective_sq(
                C_next, structures[k], M_sq, p_bary, masses_list[k], couplings[k], feat_weight
            )
        history.append(0.5 * math.sqrt(max(0.0, post_obj)))

        delta = float(np.linalg.norm(C_next - C_bary))
        if F_next is not None and F_bary is not None:
            delta += float(np.linalg.norm(F_next - F_bary))
        C_bary = C_next
        F_bary = F_next
        if delta < tol:
            break

    return C_bary, F_bary, p_bary, couplings, history
