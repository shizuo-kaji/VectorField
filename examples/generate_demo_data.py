"""Generate the interactive demo datasets with the installed vectorfield package.

Run `python examples/generate_demo_data.py` to export the periodic Navier–Stokes
simulation, the two synthetic velocity samples, FGW interpolation of a dipole
and quadrupole, and the barycenter of ten noisy dipoles.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vectorfield import (
    Grid2D,
    ScalarTopology,
    VectorField2D,
    VectorFieldSeries,
    VelocityTopology,
    read_field_csv,
)
from vectorfield.topology import (
    barrier_image,
    coorbit_cdf,
    coorbit_w1_distance,
    mpcot_barycenter,
    mpcot_fgw_coupling,
    mpcot_fgw_distance,
    mpcot_geodesic,
    track_measured_series,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "demo" / "data" / "demo_datasets.json"


def _r(val: float, digits: int = 4) -> float:
    return round(float(val), digits)


def _r_arr(arr: np.ndarray, digits: int = 4) -> list:
    return np.round(np.asarray(arr, dtype=float), digits).tolist()


def build_ns_merger_data() -> dict:
    """2/3-dealiased pseudo-spectral RK4 2D Navier-Stokes co-rotating vortex merger on T^2."""
    n = 32
    nu = 0.008
    dt = 0.02
    n_steps = 160
    save_every = 10  # 17 smooth frames t = 0.00 .. 3.20

    L = 2.0 * np.pi
    xs = np.linspace(0.0, L, n, endpoint=False)
    grid = Grid2D(xs, xs, periods=(L, L))
    X, Y = np.meshgrid(xs, xs)

    def periodic_r2(x0: float, y0: float) -> np.ndarray:
        dx = ((X - x0 + np.pi) % L) - np.pi
        dy = ((Y - y0 + np.pi) % L) - np.pi
        return dx**2 + dy**2

    omega = (
        6.0 * np.exp(-periodic_r2(np.pi - 0.85, np.pi) / (2.0 * 0.42**2))
        + 5.5 * np.exp(-periodic_r2(np.pi + 0.85, np.pi) / (2.0 * 0.42**2))
        - 4.0 * np.exp(-periodic_r2(0.7, 0.7) / (2.0 * 0.55**2))
    )
    omega -= omega.mean()

    kx = np.fft.fftfreq(n, d=L / (2.0 * np.pi * n))
    ky = np.fft.fftfreq(n, d=L / (2.0 * np.pi * n))
    KX, KY = np.meshgrid(kx, ky)
    K2 = KX**2 + KY**2
    inv_K2 = np.where(K2 > 0, 1.0 / np.where(K2 > 0, K2, 1.0), 0.0)
    k_cut = n / 3.0
    dealias = (np.abs(KX) < k_cut) & (np.abs(KY) < k_cut)

    def velocity_and_psi(w_hat: np.ndarray):
        psi_hat = w_hat * inv_K2
        psi_hat[0, 0] = 0.0
        u = np.fft.ifft2(1j * KY * psi_hat).real
        v = np.fft.ifft2(-1j * KX * psi_hat).real
        psi = np.fft.ifft2(psi_hat).real
        return u, v, psi

    def rhs(w_hat: np.ndarray) -> np.ndarray:
        u, v, _ = velocity_and_psi(w_hat)
        wx = np.fft.ifft2(1j * KX * w_hat).real
        wy = np.fft.ifft2(1j * KY * w_hat).real
        adv_hat = np.fft.fft2(u * wx + v * wy)
        adv_hat = np.where(dealias, adv_hat, 0.0)
        return -adv_hat - nu * K2 * w_hat

    w_hat = np.fft.fft2(omega)
    times_list, vel_list, w_list, psi_list = [], [], [], []
    for step in range(n_steps + 1):
        if step % save_every == 0:
            u, v, psi = velocity_and_psi(w_hat)
            times_list.append(step * dt)
            vel_list.append(np.stack((u, v), axis=-1))
            w_list.append(np.fft.ifft2(w_hat).real)
            psi_list.append(psi)
        if step < n_steps:
            k1 = rhs(w_hat)
            k2 = rhs(w_hat + 0.5 * dt * k1)
            k3 = rhs(w_hat + 0.5 * dt * k2)
            k4 = rhs(w_hat + dt * k3)
            w_hat = w_hat + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    times = np.asarray(times_list)
    velocities = np.stack(vel_list, axis=0)
    vorticities = np.stack(w_list, axis=0)
    psis = np.stack(psi_list, axis=0)

    series = VectorFieldSeries(grid, times, velocities)
    trk_psi = series.track_measured_pcot(
        method="fft_hhd",
        min_excess_volume=0.003,
        max_arcs=16,
        arc_bins=3,
        alpha=0.25,
    )
    topo_t = ScalarTopology(grid, "pl-main")
    omega_graphs = [topo_t.measured_pcot(w) for w in vorticities]
    trk_w = track_measured_series(
        times.tolist(),
        omega_graphs,
        min_excess_volume=0.012,
        max_arcs=16,
        arc_bins=3,
        alpha=0.25,
        min_arc_mass=0.02,
    )

    enstrophy = [0.5 * float(np.mean(w**2)) for w in vorticities]

    def serialize_tracking(trk):
        tracks = [
            {
                "id": int(tr.track_id),
                "role": tr.role,
                "sign": int(tr.sign),
                "frames": [int(fi) for fi in tr.frame_indices],
                "times": [_r(t, 3) for t in tr.times],
                "arcIds": [int(a) for a in tr.arc_ids],
                "areas": [_r(a, 4) for a in tr.areas],
                "dhs": [_r(d, 4) for d in tr.dhs],
                "heightsMid": [_r(h, 4) for h in tr.heights_mid],
            }
            for tr in trk.tracks
        ]
        steps = []
        for st in trk.steps:
            evs = []
            s1 = trk.arc_summaries[st.step]
            s2 = trk.arc_summaries[st.step + 1]
            for ev in st.events:
                if ev.kind in ("merge", "split"):
                    src_h = [0.5 * (s1[i].lo_height + s1[i].hi_height) for i in ev.source_arcs]
                    tgt_h = [0.5 * (s2[i].lo_height + s2[i].hi_height) for i in ev.target_arcs]
                    evs.append(
                        {
                            "kind": ev.kind,
                            "timeFrom": _r(ev.time_from, 3),
                            "timeTo": _r(ev.time_to, 3),
                            "sourceArcs": [int(i) for i in ev.source_arcs],
                            "targetArcs": [int(i) for i in ev.target_arcs],
                            "sourceH": [_r(h, 4) for h in src_h],
                            "targetH": [_r(h, 4) for h in tgt_h],
                            "mass": _r(ev.transferred_mass, 4),
                        }
                    )
            steps.append(
                {
                    "step": int(st.step),
                    "timeMid": _r(0.5 * (st.time_from + st.time_to), 3),
                    "tlb": _r(st.tlb_distance, 5),
                    "fgw": _r(st.fgw_distance, 5),
                    "coorbit": _r(st.coorbit_distance, 5),
                    "events": evs,
                }
            )
        return {
            "tracks": tracks,
            "steps": steps,
            "betti1": [int(g.betti_1()) for g in trk.graphs],
            "nArcs": [len(g.arcs) for g in trk.graphs],
        }

    return {
        "n": n,
        "L": _r(L, 5),
        "times": [_r(t, 3) for t in times],
        "enstrophy": [_r(z, 5) for z in enstrophy],
        "omegaFrames": [_r_arr(w.ravel(), 3) for w in vorticities],
        "psiFrames": [_r_arr(p.ravel(), 4) for p in psis],
        "omegaTracking": serialize_tracking(trk_w),
        "psiTracking": serialize_tracking(trk_psi),
    }


def build_synthetic_fields() -> dict:
    data_dir = REPO_ROOT / "examples" / "data"
    wake = read_field_csv(data_dir / "synthetic_wake.csv")
    vortex = read_field_csv(data_dir / "synthetic_vortex.csv")

    # Natural HHD requires uniform spacing. Both methods use the displayed grid
    # so the plotted fields and their energy ratios describe the same samples.
    grid = vortex.grid
    uniform_grid = Grid2D(
        np.linspace(grid.x[0], grid.x[-1], len(grid.x)),
        np.linspace(grid.y[0], grid.y[-1], len(grid.y)),
    )

    def pack_field(field: VectorField2D) -> dict:
        hhd = VelocityTopology(field).measured_pcot(method="natural_hhd")
        lsq = VelocityTopology(field).measured_pcot(method="least_squares")
        ny, nx = field.grid.shape
        return {
            "ny": int(ny),
            "nx": int(nx),
            "x": _r_arr(field.grid.x, 4),
            "y": _r_arr(field.grid.y, 4),
            "u": _r_arr(field.u.ravel(), 4),
            "v": _r_arr(field.v.ravel(), 4),
            "hhd": {
                "psi": _r_arr(hhd.psi.ravel(), 4),
                "hamRatio": _r(hhd.hamiltonian_energy_ratio, 4),
                "gradRatio": _r(hhd.gradient_energy_ratio or 0.0, 4),
                "harmRatio": _r(hhd.harmonic_energy_ratio or 0.0, 4),
                "defaultPrune": _r(0.0025 * float(np.ptp(hhd.psi)), 5),
            },
            "lsq": {
                "psi": _r_arr(lsq.psi.ravel(), 4),
                "hamRatio": _r(lsq.hamiltonian_energy_ratio, 4),
                "resRatio": _r(lsq.residual_energy_ratio, 4),
                "defaultPrune": _r(0.0025 * float(np.ptp(lsq.psi)), 5),
            },
        }

    return {
        "syntheticWake": pack_field(wake),
        "syntheticVortex": pack_field(vortex.sample_grid(uniform_grid)),
    }


def build_barycenter_and_geodesic_data() -> dict:
    grid = Grid2D(np.linspace(-2.5, 2.5, 25), np.linspace(-2.5, 2.5, 25))
    X, Y = np.meshgrid(grid.x, grid.y)
    topo = ScalarTopology(grid, "pl-main")

    f_dip = (
        -1.5 * np.exp(-((X + 0.9) ** 2 + Y**2) / 0.6)
        + 1.5 * np.exp(-((X - 0.9) ** 2 + Y**2) / 0.6)
    )
    f_quad = (
        -1.4 * np.exp(-((X + 0.9) ** 2 + (Y + 0.9) ** 2) / 0.45)
        - 1.4 * np.exp(-((X - 0.9) ** 2 + (Y - 0.9) ** 2) / 0.45)
        + 1.4 * np.exp(-((X + 0.9) ** 2 + (Y - 0.9) ** 2) / 0.45)
        + 1.4 * np.exp(-((X - 0.9) ** 2 + (Y + 0.9) ** 2) / 0.45)
    )
    mn_dip = topo.measure_network(f_dip, min_excess_volume=0.002, arc_bins=3)
    mn_quad = topo.measure_network(f_quad, min_excess_volume=0.002, arc_bins=3)

    # Interpolate along the fitted, uncapped FGW coupling.
    _, d_dq, T_dq = mpcot_fgw_coupling(mn_dip, mn_quad, alpha=0.25, p=2, n_restarts=5)
    lambdas = [round(i / 10.0, 2) for i in range(11)]
    tau_grid = np.linspace(0.0, 3.2, 81)
    geo_frames = []
    for lam in lambdas:
        g_mn = mpcot_geodesic(mn_dip, mn_quad, lam, alpha=0.25, coupling=T_dq)
        d0 = mpcot_fgw_distance(g_mn, mn_dip, alpha=0.25, p=2, n_restarts=5)
        d1 = mpcot_fgw_distance(g_mn, mn_quad, alpha=0.25, p=2, n_restarts=5)
        cdf = coorbit_cdf(g_mn, tau_grid)
        bimg = barrier_image(g_mn, res=20, max_dh=3.2, max_eb=3.2)
        geo_frames.append(
            {
                "lambda": lam,
                "distToDipole": _r(d0, 5),
                "distToQuadrupole": _r(d1, 5),
                "cdf": _r_arr(cdf, 4),
                "barrierImage": _r_arr(bimg.ravel(), 5),
                "nodes": [
                    {
                        "h": _r(float(g_mn.heights[k]), 4),
                        "m": _r(float(g_mn.masses[k]), 5),
                        "hc": _r(float(g_mn.h_centered[k]), 4),
                    }
                    for k in range(len(g_mn.masses))
                ],
            }
        )

    # Ensemble FGW Barycenter denoising (ten noisy dipoles with two spikes each)
    rng = np.random.default_rng(2026)
    noisy_mns = []
    noisy_cdfs = []
    for _ in range(10):
        ang = rng.uniform(0, 2 * np.pi)
        ca, sa = np.cos(ang), np.sin(ang)
        xr = ca * X - sa * Y
        yr = sa * X + ca * Y
        fn = (
            -1.5 * np.exp(-((xr + 0.9) ** 2 + yr**2) / 0.6)
            + 1.5 * np.exp(-((xr - 0.9) ** 2 + yr**2) / 0.6)
            + rng.normal(0.0, 0.12, size=X.shape)
            + rng.uniform(-3.0, 3.0)
        )
        for _ in range(2):
            si, sj = int(rng.integers(2, 23)), int(rng.integers(2, 23))
            fn[si, sj] += float(rng.choice([-1.0, 1.0])) * rng.uniform(4.0, 7.0)
        mnn = topo.measure_network(fn, min_excess_volume=0.003, max_arcs=22, arc_bins=3)
        noisy_mns.append(mnn)
        noisy_cdfs.append(_r_arr(coorbit_cdf(mnn, tau_grid), 4))

    bary = mpcot_barycenter(noisy_mns, n_support=20, alpha=0.25, cap_scale=2.0, max_iter=15)
    d_bary_fgw = mpcot_fgw_distance(bary.barycenter, mn_dip, alpha=0.25, cap_scale=2.0, p=2)
    d_noisy_fgw = [mpcot_fgw_distance(m, mn_dip, alpha=0.25, cap_scale=2.0, p=2) for m in noisy_mns]
    d_bary_w1 = coorbit_w1_distance(bary.barycenter, mn_dip)
    d_noisy_w1 = [coorbit_w1_distance(m, mn_dip) for m in noisy_mns]

    return {
        "tauGrid": _r_arr(tau_grid, 4),
        "barrierRes": 20,
        "barrierMax": 3.2,
        "dipoleField": _r_arr(f_dip.ravel(), 3),
        "quadrupoleField": _r_arr(f_quad.ravel(), 3),
        "fieldN": 25,
        "geodesic": {
            "totalDistance": _r(d_dq, 6),
            "frames": geo_frames,
        },
        "barycenter": {
            "cleanCdf": _r_arr(coorbit_cdf(mn_dip, tau_grid), 4),
            "baryCdf": _r_arr(coorbit_cdf(bary.barycenter, tau_grid), 4),
            "noisyCdfs": noisy_cdfs,
            "baryBarrierImage": _r_arr(barrier_image(bary.barycenter, res=20, max_dh=3.2, max_eb=3.2).ravel(), 5),
            "baryDistFgw": _r(d_bary_fgw, 5),
            "meanNoisyDistFgw": _r(float(np.mean(d_noisy_fgw)), 5),
            "baryDistW1": _r(d_bary_w1, 5),
            "meanNoisyDistW1": _r(float(np.mean(d_noisy_w1)), 5),
            "history": [_r(v, 5) for v in bary.frechet_history],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[1/3] Computing 2D Navier-Stokes vortex merger + FGW tracking...")
    ns_data = build_ns_merger_data()
    print(f"      Done ({len(ns_data['times'])} frames, {time.perf_counter() - t0:.2f}s)")

    t1 = time.perf_counter()
    print("[2/3] Computing synthetic velocity fields (HHD vs LSQ)...")
    fields = build_synthetic_fields()
    print(f"      Done ({time.perf_counter() - t1:.2f}s)")

    t2 = time.perf_counter()
    print("[3/3] Computing FGW interpolation (Dipole->Quadrupole) & Barycenter denoising...")
    geo_data = build_barycenter_and_geodesic_data()
    print(f"      Done ({time.perf_counter() - t2:.2f}s)")

    payload = {
        "nsMerger": ns_data,
        "syntheticFields": fields,
        "geodesicAndBarycenter": geo_data,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(text) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
