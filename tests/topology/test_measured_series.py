"""Tests for FGW time-series vortex tracking, barycenters, interpolation, and views."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from vectorfield import Grid2D, ScalarTopology, VectorFieldSeries
from vectorfield.topology import (
    coorbit_w1_distance,
    mpcot_barycenter,
    mpcot_fgw_coupling,
    mpcot_fgw_distance,
    mpcot_geodesic,
    path_1d_domain,
    raw_graph_to_measure_network,
    track_measured_series,
)
from vectorfield.topology.views.measured import (
    draw_barrier_image,
    draw_flow_area_barcode,
    draw_height_area_diagram,
    draw_tracking_diagram,
)


def test_fgw_vortex_tracking_detects_merger_and_split():
    grid = Grid2D(np.linspace(-2.5, 2.5, 21), np.linspace(-2.5, 2.5, 21))
    X, Y = np.meshgrid(grid.x, grid.y)
    topo = ScalarTopology(grid, "pl-main")

    # 1. Vortex merger: two CCW vortices approach from sep=1.3 -> 0.0 and coalesce!
    times_m = [0.0, 1.0, 2.0, 3.0, 4.0]
    seps = [1.3, 1.15, 0.85, 0.35, 0.0]
    graphs_m = []
    for d in seps:
        psi = (
            -1.4 * np.exp(-((X - d) ** 2 + Y**2) / 0.45)
            - 1.4 * np.exp(-((X + d) ** 2 + Y**2) / 0.45)
            + 0.08 * (X**2 + Y**2)
        )
        graphs_m.append(topo.measured_pcot(psi))

    trk_m = track_measured_series(times_m, graphs_m, min_excess_volume=0.005, arc_bins=3)
    assert len(trk_m.steps) == 4
    assert len(trk_m.tracks) >= 2
    assert len(trk_m.events_by_kind("merge")) >= 1
    assert np.all(trk_m.step_fgw_distances >= 0.0)
    # Check conservation of total mass in every step coupling
    for st in trk_m.steps:
        assert abs(st.node_coupling.sum() - 1.0) < 1e-9

    # 2. Pitchfork vortex split: single well splits into two wells as parameter a goes -0.4 -> +1.2
    times_s = [0.0, 1.0, 2.0, 3.0]
    alphas = [-0.4, 0.1, 0.7, 1.2]
    graphs_s = []
    for a in alphas:
        psi = 0.25 * X**4 - 0.5 * a * X**2 + 0.5 * Y**2
        graphs_s.append(topo.measured_pcot(psi))

    trk_s = track_measured_series(times_s, graphs_s, min_excess_volume=0.002, arc_bins=3)
    assert len(trk_s.events_by_kind("split")) >= 1


def test_vector_field_series_track_measured_pcot():
    tx = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    grid = Grid2D(tx, tx, periods=(2 * np.pi, 2 * np.pi))
    X, Y = np.meshgrid(grid.x, grid.y)
    times = [0.0, 0.5, 1.0]
    snaps = []
    for t in times:
        # Smoothly translating & strengthening Taylor-Green vortex on torus
        phase = 0.4 * t
        amp = 1.0 + 0.3 * t
        u = amp * np.sin(X - phase) * np.cos(Y)
        v = -amp * np.cos(X - phase) * np.sin(Y)
        snaps.append(np.stack((u, v), axis=-1))

    series = VectorFieldSeries(grid, times, np.stack(snaps, axis=0))
    trk = series.track_measured_pcot(method="fft_hhd", arc_bins=3)
    assert len(trk.steps) == 2
    # Translation on torus is an exact isometry; step distances reflect only amplitude growth (~0.15)
    assert np.all(trk.step_fgw_distances < 0.4)


def test_fgw_barycenter_denoising_and_geodesic_interpolation():
    grid = Grid2D(np.linspace(-2.5, 2.5, 21), np.linspace(-2.5, 2.5, 21))
    X, Y = np.meshgrid(grid.x, grid.y)
    topo = ScalarTopology(grid, "pl-main")

    # 1. Denoising ensemble: 6 noisy + spiky copies of a dipole
    psi_clean = (
        -1.5 * np.exp(-((X + 0.9) ** 2 + Y**2) / 0.6)
        + 1.5 * np.exp(-((X - 0.9) ** 2 + Y**2) / 0.6)
    )
    mn_clean = topo.measure_network(psi_clean, min_excess_volume=0.002, arc_bins=3)

    # 0. Exact self-barycenter recovery (adaptive weights avoid uniform quantization blur!)
    bary_self = mpcot_barycenter([mn_clean], weights=[1.0], n_support=16, alpha=0.25, max_iter=8)
    assert mpcot_fgw_distance(bary_self.barycenter, mn_clean, alpha=0.25) < 1e-6

    rng = np.random.default_rng(42)
    noisy_mns = []
    for _ in range(6):
        psi_n = psi_clean + rng.normal(0.0, 0.08, size=psi_clean.shape)
        # Inject an outlier spike at a random location
        si, sj = int(rng.integers(2, 19)), int(rng.integers(2, 19))
        psi_n[si, sj] += rng.choice([-1.0, 1.0]) * 4.0
        noisy_mns.append(topo.measure_network(psi_n, min_excess_volume=0.002, max_arcs=20, arc_bins=3))

    bary = mpcot_barycenter(noisy_mns, n_support=18, alpha=0.25, cap_scale=2.0, max_iter=12)
    assert len(bary.frechet_history) >= 1
    assert abs(bary.barycenter.masses.sum() - 1.0) < 1e-12
    d_bary_clean = mpcot_fgw_distance(bary.barycenter, mn_clean, alpha=0.25, cap_scale=2.0)
    mean_noisy_clean = float(
        np.mean([mpcot_fgw_distance(m, mn_clean, alpha=0.25, cap_scale=2.0) for m in noisy_mns])
    )
    assert d_bary_clean <= mean_noisy_clean + 0.02

    # 2. Coupling interpolation between a dipole (A) and quadrupole (B).
    psi_quad = (
        -1.4 * np.exp(-((X + 0.9) ** 2 + (Y + 0.9) ** 2) / 0.45)
        - 1.4 * np.exp(-((X - 0.9) ** 2 + (Y - 0.9) ** 2) / 0.45)
        + 1.4 * np.exp(-((X + 0.9) ** 2 + (Y - 0.9) ** 2) / 0.45)
        + 1.4 * np.exp(-((X - 0.9) ** 2 + (Y + 0.9) ** 2) / 0.45)
    )
    mn_a = mn_clean
    mn_b = topo.measure_network(psi_quad, min_excess_volume=0.002, arc_bins=3)
    _, d_ab, T_ab = mpcot_fgw_coupling(mn_a, mn_b, alpha=0.25)

    d_to_a, d_to_b = [], []
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        g_lam = mpcot_geodesic(mn_a, mn_b, lam, alpha=0.25, coupling=T_ab)
        d_to_a.append(mpcot_fgw_distance(g_lam, mn_a, alpha=0.25))
        d_to_b.append(mpcot_fgw_distance(g_lam, mn_b, alpha=0.25))
    assert d_to_a[0] < 1e-6 and d_to_b[-1] < 1e-6
    assert abs(d_to_a[-1] - d_ab) < 1e-5 and abs(d_to_b[0] - d_ab) < 1e-5
    assert d_to_a[0] < d_to_a[1] < d_to_a[2] < d_to_a[3] < d_to_a[4]
    assert d_to_b[0] > d_to_b[1] > d_to_b[2] > d_to_b[3] > d_to_b[4]
    assert coorbit_w1_distance(mn_a, mn_b) > 0.05


def test_geodesic_supports_uncapped_networks_and_preserves_centered_barriers():
    domain = path_1d_domain(2, weights=[0.8, 0.2], boundary=())
    a = raw_graph_to_measure_network(domain, [12, 12])
    b = raw_graph_to_measure_network(domain, [-4, -3])
    midpoint = mpcot_geodesic(a, b, 0.5, coupling=np.diag(a.masses))
    half = 0.5 * mpcot_fgw_distance(a, b)
    assert mpcot_fgw_distance(a, midpoint) == pytest.approx(half)
    assert mpcot_fgw_distance(midpoint, b) == pytest.approx(half)
    np.testing.assert_allclose(np.diag(midpoint.B_minus), midpoint.heights)
    np.testing.assert_allclose(np.diag(midpoint.B_plus), midpoint.heights)
    with pytest.raises(ValueError, match="uncapped"):
        mpcot_geodesic(a, b, 0.5, cap_scale=0.5)
    with pytest.raises(ValueError, match="marginals"):
        mpcot_geodesic(a, b, 0.5, coupling=np.eye(2))


def test_geodesic_keeps_small_positive_masses_by_default():
    domain = path_1d_domain(2, weights=[1 - 1e-10, 1e-10])
    network = raw_graph_to_measure_network(domain, [0, 2])
    midpoint = mpcot_geodesic(network, network, 0.5, coupling=np.diag(network.masses))
    np.testing.assert_array_equal(midpoint.masses, network.masses)


def test_measured_views_smoke():
    grid = Grid2D(np.linspace(-2, 2, 15), np.linspace(-2, 2, 15))
    X, Y = np.meshgrid(grid.x, grid.y)
    topo = ScalarTopology(grid, "pl-main")
    rg0 = topo.measured_pcot((X**2 - 1.0) ** 2 + Y**2)
    rg1 = topo.measured_pcot((X**2 - 0.5) ** 2 + Y**2)
    mn0 = rg0.to_measure_network(arc_bins=3)
    trk = track_measured_series([0.0, 1.0], [rg0, rg1], arc_bins=3)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    draw_flow_area_barcode(axes[0], rg0)
    draw_height_area_diagram(axes[1], rg0, prune_volume=0.01)
    draw_barrier_image(axes[2], mn0, res=12)
    draw_tracking_diagram(axes[3], trk)
    plt.close(fig)
