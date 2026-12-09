"""Generate the 6-panel overview figure `docs/overview.png` for the README.

Each panel is produced directly by the `vectorfield` library:
  (a) Analytic vortex velocity & LIC texture (`synthetic_vortex.csv`)
  (b) Open-boundary Natural HHD of a counter-rotating pair (`synthetic_wake.csv`)
  (c) Semidiscrete optimal transport Laguerre cells & centroids
  (d) Velocity topology: equilibria, separatrices & planar COT (Duffing)
  (e) Measured PCOT: Flow-Area Barcode with 1-pixel spike separation
  (f) Time-series FGW vortex tracking on a 2D Navier-Stokes merger (T^2)

Run from repository root:
    PYTHONPATH=src python examples/generate_overview_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon

from vectorfield import (
    Grid2D,
    ScalarTopology,
    VectorField2D,
    VelocityTopology,
    natural_helmholtz_hodge_decomposition,
    plot_lic,
    plot_separatrices,
    plot_vector_field,
    read_field_csv,
    semidiscrete_transport,
)
from vectorfield.topology import track_measured_series
from vectorfield.topology.views.measured import (
    draw_flow_area_barcode,
    draw_tracking_diagram,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "examples" / "data"
OUT_PATH = REPO_ROOT / "docs" / "overview.png"


def _simulate_ns_merger(n: int = 32, nu: float = 0.008, dt: float = 0.02, n_steps: int = 160, save_every: int = 16):
    L = 2.0 * np.pi
    xs = np.linspace(0.0, L, n, endpoint=False)
    grid = Grid2D(xs, xs, periods=(L, L))
    X, Y = np.meshgrid(xs, xs)

    def pr2(x0: float, y0: float) -> np.ndarray:
        return (((X - x0 + np.pi) % L) - np.pi) ** 2 + (((Y - y0 + np.pi) % L) - np.pi) ** 2

    omega = (
        6.0 * np.exp(-pr2(np.pi - 0.85, np.pi) / (2 * 0.42**2))
        + 5.5 * np.exp(-pr2(np.pi + 0.85, np.pi) / (2 * 0.42**2))
        - 4.0 * np.exp(-pr2(0.7, 0.7) / (2 * 0.55**2))
    )
    omega -= omega.mean()

    kx = np.fft.fftfreq(n, d=L / (2 * np.pi * n))
    KX, KY = np.meshgrid(kx, kx)
    K2 = KX**2 + KY**2
    inv_K2 = np.where(K2 > 0, 1.0 / np.where(K2 > 0, K2, 1.0), 0.0)
    dealias = (np.abs(KX) < n / 3.0) & (np.abs(KY) < n / 3.0)

    def rhs(wh: np.ndarray) -> np.ndarray:
        ph = wh * inv_K2
        ph[0, 0] = 0.0
        u = np.fft.ifft2(1j * KY * ph).real
        v = np.fft.ifft2(-1j * KX * ph).real
        wx = np.fft.ifft2(1j * KX * wh).real
        wy = np.fft.ifft2(1j * KY * wh).real
        adv = np.where(dealias, np.fft.fft2(u * wx + v * wy), 0.0)
        return -adv - nu * K2 * wh

    wh = np.fft.fft2(omega)
    times, omegas = [], []
    for step in range(n_steps + 1):
        if step % save_every == 0:
            times.append(step * dt)
            omegas.append(np.fft.ifft2(wh).real)
        if step < n_steps:
            k1 = rhs(wh)
            k2 = rhs(wh + 0.5 * dt * k1)
            k3 = rhs(wh + 0.5 * dt * k2)
            k4 = rhs(wh + dt * k3)
            wh = wh + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return grid, times, omegas


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.9), facecolor="white", gridspec_kw={"height_ratios": [0.85, 1.0]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.895, bottom=0.08, wspace=0.27, hspace=0.42)

    # Row banners
    fig.text(
        0.055,
        0.935,
        "1. Field Representation, Decomposition & Optimal Transport",
        fontsize=11.0,
        fontweight="bold",
        color="#1e293b",
    )
    fig.text(
        0.055,
        0.495,
        "2. Flow & Scalar Topology: Separatrices, Planar COT, and Measured PCOT (MPCOT)",
        fontsize=11.0,
        fontweight="bold",
        color="#1e293b",
    )

    # --- (a) Synthetic vortex on a stretched grid ---
    ax = axes[0, 0]
    vortex = read_field_csv(DATA_DIR / "synthetic_vortex.csv")
    disp = Grid2D(
        np.linspace(vortex.grid.x[0], vortex.grid.x[-1], 240),
        np.linspace(vortex.grid.y[0], vortex.grid.y[-1], 120),
    )
    plot_lic(vortex.sample_grid(disp), ax=ax, seed=17, norm=Normalize(0.35, 0.65), title="(a) Synthetic Vortex (LIC)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # --- (b) Open-boundary Natural HHD of the synthetic wake ---
    ax = axes[0, 1]
    wake = read_field_csv(DATA_DIR / "synthetic_wake.csv")
    hhd = natural_helmholtz_hodge_decomposition(wake)
    x_wake, y_wake = np.meshgrid(wake.grid.x, wake.grid.y)
    ax.contourf(x_wake, y_wake, hhd.hamiltonian_potential, levels=18, cmap="RdBu_r")
    ax.contour(x_wake, y_wake, hhd.hamiltonian_potential, levels=10, colors="k", linewidths=0.45, alpha=0.45)
    ax.quiver(x_wake[::2, ::3], y_wake[::2, ::3], hhd.hamiltonian.u[::2, ::3], hhd.hamiltonian.v[::2, ::3], alpha=0.65)
    ax.set(aspect="equal", title="(b) Open-Boundary Natural HHD (Eddy ψ)", xlabel="x", ylabel="y")

    # --- (c) Semidiscrete Optimal Transport ---
    ax = axes[0, 2]
    sd_grid = Grid2D(np.linspace(0, 2, 21), np.linspace(0, 1, 11))
    sites = np.array(
        [[0.25, 0.25], [0.35, 0.75], [0.85, 0.30], [0.95, 0.72],
         [1.35, 0.28], [1.45, 0.75], [1.80, 0.30], [1.82, 0.78]]
    )
    masses = np.array([1.2, 0.8, 1.5, 1.0, 0.9, 1.4, 1.1, 1.1])
    plan = semidiscrete_transport(sd_grid, sites, masses=masses)
    cmap = plt.cm.tab10
    for idx, cell in enumerate(plan.cells):
        ax.add_patch(Polygon(cell, closed=True, facecolor=cmap(idx % 10), alpha=0.25, edgecolor="#334155", lw=0.9))
    disp_v = plan.site_to_centroid
    ax.scatter(sites[:, 0], sites[:, 1], color="#0f172a", s=22, zorder=4, label="site")
    ax.scatter(plan.centroids[:, 0], plan.centroids[:, 1], color="#dc2626", marker="^", s=24, zorder=4, label="centroid")
    ax.quiver(sites[:, 0], sites[:, 1], disp_v[:, 0], disp_v[:, 1], angles="xy", scale_units="xy", scale=1, width=0.006, zorder=5)
    ax.set(xlim=(0, 2), ylim=(0, 1), aspect="equal", title="(c) Semidiscrete OT (Laguerre Cells)", xlabel="x", ylabel="y")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True, framealpha=0.85)

    # --- (d) Velocity Topology: Equilibria, Separatrices & Planar COT ---
    ax = axes[1, 0]
    dgrid = Grid2D(np.linspace(-2, 2, 33), np.linspace(-1.5, 1.5, 33))
    Xd, Yd = np.meshgrid(dgrid.x, dgrid.y)
    duff = VectorField2D(Yd, Xd - Xd**3, grid=dgrid)
    vtopo = VelocityTopology(duff)
    traces = vtopo.connections()
    word = vtopo.planar_cot().word(abbreviated=True)
    plot_vector_field(duff, ax=ax, cmap="Blues", colorbar=False, density=0.75)
    plot_separatrices(traces, ax=ax, legend=False, title=f"(d) Separatrices & COT: {word}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # --- (e) Measured PCOT: Flow-Area Barcode (coherent eddies vs 1-px spike) ---
    ax = axes[1, 1]
    mgrid = Grid2D(np.linspace(-3, 3, 41), np.linspace(-3, 3, 41))
    Xm, Ym = np.meshgrid(mgrid.x, mgrid.y)
    psi = (
        -1.6 * np.exp(-((Xm + 1.3) ** 2 + (Ym + 0.8) ** 2) / (2 * 0.65**2))
        - 0.75 * np.exp(-((Xm + 0.2) ** 2 + (Ym - 1.3) ** 2) / (2 * 0.85**2))
        + 1.8 * np.exp(-((Xm - 1.2) ** 2 + (Ym - 0.6) ** 2) / (2 * 0.60**2))
        + 1.0 * np.exp(-((Xm - 1.3) ** 2 + (Ym + 1.3) ** 2) / (2 * 0.45**2))
    )
    psi[33, 6] = -2.8
    rg = ScalarTopology(mgrid, adjacency="pl-main").measured_pcot(psi)
    rg_c, _ = rg.coarsen(min_excess_volume=0.0005, max_arcs=9)
    draw_flow_area_barcode(
        ax,
        rg_c,
        title="(e) MPCOT Flow-Area Barcode (width ∝ √(dν/dh))",
        min_label_area=0.04,
    )
    ax.set_ylabel("Height ψ")
    ax.set_xlabel("Orbit bands (coarsened)")

    # --- (f) Time-Series FGW Vortex Tracking (2D NS Merger on Torus T^2) ---
    ax = axes[1, 2]
    tgrid, times, omegas = _simulate_ns_merger()
    ttopo = ScalarTopology(tgrid, adjacency="pl-main")
    graphs = [ttopo.measured_pcot(w) for w in omegas]
    trk = track_measured_series(
        times,
        graphs,
        min_excess_volume=0.012,
        max_arcs=16,
        arc_bins=3,
        alpha=0.25,
        min_arc_mass=0.02,
    )
    draw_tracking_diagram(ax, trk, title="(f) FGW Vortex Tracking (2D NS on T², β₁=1)")
    ax.set_xlabel("Time t")
    ax.set_ylabel("Band midpoint ω")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
