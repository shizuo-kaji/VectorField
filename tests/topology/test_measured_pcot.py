"""Tests for Measured Persistent COT (measured_pcot) and pure-SciPy OT engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vectorfield import Grid2D, ScalarTopology, VectorField2D, VelocityTopology, read_field_csv
from vectorfield.topology import (
    DiskPCOT,
    WeightedDomain,
    barrier_image,
    build_measured_reeb_graph,
    coarsen_measured_reeb,
    coorbit_w1_distance,
    disk_pcot_to_measured_reeb,
    domain_from_grid,
    extract_reeb_vortex_features,
    measured_reeb_to_disk_pcot,
    mpcot_fgw_distance,
    mpcot_tlb_distance,
    path_1d_domain,
    raw_graph_to_measure_network,
    signed_height_barrier_descriptor,
)
from vectorfield.topology._measured_ot import solve_emd, solve_fgw_cg, wasserstein_1d
from vectorfield.topology.examples.mixed_disk import mixed_disk_example
from vectorfield.topology.examples.ribbon import doublewell_example


def test_pure_scipy_ot_matches_pot_if_installed():
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(123)
    u = rng.normal(size=15)
    v = rng.normal(size=12)
    uw = rng.uniform(0.1, 1.0, size=15)
    uw /= uw.sum()
    vw = rng.uniform(0.1, 1.0, size=12)
    vw /= vw.sum()

    assert abs(wasserstein_1d(u, v, uw, vw, p=1) - float(ot.wasserstein_1d(u, v, uw, vw, p=1))) < 1e-12
    assert abs(wasserstein_1d(u, v, uw, vw, p=2) - float(ot.wasserstein_1d(u, v, uw, vw, p=2))) < 1e-12

    M = np.abs(u[:, None] - v[None, :]) ** 2
    T_sp, obj_sp = solve_emd(uw, vw, M)
    obj_ot = float(ot.emd2(uw, vw, M))
    assert abs(obj_sp - obj_ot) < 1e-10
    assert np.allclose(T_sp.sum(axis=1), uw, atol=1e-9)
    assert np.allclose(T_sp.sum(axis=0), vw, atol=1e-9)

    C1 = np.abs(u[:, None] - u[None, :])
    C2 = np.abs(v[:, None] - v[None, :])
    G0 = np.outer(uw, vw)
    _, obj_cg = solve_fgw_cg(C1, C2, M, uw, vw, feat_weight=0.3, G0=G0)
    _, log_ot = ot.gromov.fused_gromov_wasserstein(
        M, C1, C2, uw, vw, loss_fun="square_loss", alpha=0.7, G0=G0, log=True
    )
    assert abs(obj_cg - float(log_ot["fgw_dist"])) < 1e-6


def test_scalar_topology_measured_pcot_nonuniform_and_torus():
    # 1. Non-uniform bounded Grid2D with physical cell areas vs uniform counts
    x = np.array([0.0, 0.2, 0.6, 1.4, 2.5, 4.0])
    y = np.array([-2.0, -1.0, -0.3, 0.0, 0.5, 1.8])
    grid = Grid2D(x, y)
    X, Y = np.meshgrid(grid.x, grid.y)
    f = (X - 1.5) ** 2 + Y**2 - 1.2 * np.exp(-((X - 0.5) ** 2 + Y**2))

    topo_pl = ScalarTopology(grid, adjacency="pl-main")
    rg_area = topo_pl.measured_pcot(f, weights="area")
    rg_unif = topo_pl.measured_pcot(f, weights="uniform")
    assert abs(rg_area.total_mass() - 1.0) < 1e-12
    assert abs(rg_unif.total_mass() - 1.0) < 1e-12
    assert abs(rg_area.total_area - (4.0 * 3.8)) < 1e-12
    assert rg_area.betti_1() == 0
    # Different weights produce distinct MeasureNetworks on non-uniform grid
    assert coorbit_w1_distance(rg_area.to_measure_network(), rg_unif.to_measure_network()) > 1e-2

    # Raw axial adjacency works via measure_network() and rejects PL-only measured_pcot()
    topo_ax = ScalarTopology(grid, adjacency="axial")
    mn_ax = topo_ax.measure_network(f)
    assert len(mn_ax.masses) == grid.shape[0] * grid.shape[1]
    with pytest.raises(ValueError, match="triangulated"):
        topo_ax.measured_pcot(f)

    # 2. Periodic torus Grid2D produces genuine Reeb cycle betti_1 >= 1
    tx = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    ty = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    tgrid = Grid2D(tx, ty, periods=(2 * np.pi, 2 * np.pi))
    XT, YT = np.meshgrid(tgrid.x, tgrid.y)
    rg_torus = ScalarTopology(tgrid, "pl-main").measured_pcot(np.cos(XT) + 0.3 * np.sin(YT))
    assert abs(rg_torus.total_mass() - 1.0) < 1e-12
    assert rg_torus.betti_1() >= 1
    mn_t = rg_torus.to_measure_network(arc_bins=4)
    assert np.all(mn_t.W[:, :, None] <= mn_t.W[:, None, :] + mn_t.W[None, :, :] + 1e-12)


@pytest.mark.parametrize("p", [1, 2])
def test_fgw_bounds_integrate_nonuniform_row_masses(p):
    domain = path_1d_domain(2, weights=[0.8, 0.2], boundary=())
    a = raw_graph_to_measure_network(domain, [0.0, 0.0])
    b = raw_graph_to_measure_network(domain, [0.0, 1.0])
    # Every row in a is zero. All feasible couplings give the same FGW cost.
    structural_cost = 2 * 0.8 * 0.2
    feature_cost = 0.8 * 0.2**p + 0.2 * 0.8**p
    exact = 0.5 * (0.75 * structural_cost + 0.25 * feature_cost) ** (1 / p)
    lo, hi = mpcot_fgw_distance(a, b, p=p, return_bounds=True)
    np.testing.assert_allclose([lo, hi, mpcot_tlb_distance(a, b, p=p)], exact, atol=1e-12)
    assert mpcot_tlb_distance(a, b, p=p, n_quantiles=128) > hi


@pytest.mark.parametrize("p", [1, 2])
def test_exact_tlb_matches_pairwise_weighted_wasserstein(p):
    a = raw_graph_to_measure_network(path_1d_domain(4, [1, 4, 2, 3]), [0, 0, 2, 1])
    b = raw_graph_to_measure_network(path_1d_domain(3, [3, 2, 6]), [-1, 2, -1])
    costs = np.array([
        [wasserstein_1d(x, y, a.masses, b.masses, p=p) for y in b.W] for x in a.W
    ])
    _, expected = solve_emd(a.masses, b.masses, costs)
    assert mpcot_tlb_distance(a, b, alpha=0, p=p) == pytest.approx(0.5 * expected ** (1 / p))


def test_fgw_upper_bound_resolves_small_structural_changes():
    domain = path_1d_domain(2, [0.8, 0.2], boundary=())
    a = raw_graph_to_measure_network(domain, [0, 1])
    b = raw_graph_to_measure_network(domain, [0, 1 + 1e-9])
    lo, hi = mpcot_fgw_distance(a, b, alpha=0.0, return_bounds=True)
    expected = 0.5 * np.sqrt(2 * 0.8 * 0.2) * (b.W[0, 1] - 1)
    np.testing.assert_allclose([lo, hi], expected, rtol=1e-6, atol=0)


def test_stability_sandwich_twig_and_flat_plateau():
    # Twig counterexample (old endpoint bottleneck jumped to 0.5)
    star = WeightedDomain(4, ((0, 1), (1, 2), (1, 3)), (), np.full(4, 0.25), 4.0, frozenset({2}), "custom")
    h = np.array([0.0, 1.0, 2.0, 1.0])
    m_h = raw_graph_to_measure_network(star, h)

    for eps in (0.002, 0.02, 0.1):
        g = np.array([0.0, 1.0, 2.0, 1.0 - eps])
        m_g = raw_graph_to_measure_network(star, g)
        d_in = 0.5 * eps
        cw1 = coorbit_w1_distance(m_h, m_g)
        tlb1 = mpcot_tlb_distance(m_h, m_g, alpha=0.0, p=1, n_quantiles=None)
        tlb2 = mpcot_tlb_distance(m_h, m_g, alpha=0.0, p=2, n_quantiles=None)
        _, gw2 = mpcot_fgw_distance(m_h, m_g, alpha=0.0, p=2, return_bounds=True)
        assert 0.5 * cw1 <= tlb1 + 1e-12
        assert tlb1 <= tlb2 + 1e-9
        assert tlb2 <= gw2 + 1e-6
        assert gw2 <= d_in + 1e-6

        # Shift invariance
        m_g_shift = raw_graph_to_measure_network(star, g + 13.7)
        assert mpcot_tlb_distance(m_g, m_g_shift, alpha=0.3, p=2) < 1e-7
        assert mpcot_fgw_distance(m_g, m_g_shift, alpha=0.3, p=2) < 1e-7

    # 2D flat plateau stability
    grid = Grid2D(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7))
    X, Y = np.meshgrid(grid.x, grid.y)
    f0 = np.maximum(0.0, np.hypot(X, Y) - 0.5)
    dom = domain_from_grid(grid, adjacency="pl-main", weights="uniform")
    m0 = raw_graph_to_measure_network(dom, f0)
    rng = np.random.default_rng(7)
    f1 = f0 + 0.02 * rng.uniform(-1.0, 1.0, size=f0.shape)
    d_in = 0.5 * (float(np.max(f1 - f0)) - float(np.min(f1 - f0)))
    m1 = raw_graph_to_measure_network(dom, f1)
    assert coorbit_w1_distance(m0, m1) <= 2.0 * d_in + 1e-9
    assert mpcot_tlb_distance(m0, m1, alpha=0.0, p=2, n_quantiles=None) <= d_in + 1e-9


def test_five_well_sign_boundary_and_spike_robustness():
    # 1. 5-well counterexample
    pts_a = [10, 0, 8, 2, 7, 3, 9, 1, 6, 4, 10]
    pts_b = [10, 0, 8, 2, 9, 3, 7, 1, 6, 4, 10]

    def sample(ctrl):
        segs = [np.linspace(ctrl[i], ctrl[i + 1], 8, endpoint=False) for i in range(len(ctrl) - 1)]
        segs.append(np.array([ctrl[-1]], dtype=float))
        return np.concatenate(segs)

    fa, fb = sample(pts_a), sample(pts_b)
    dom1 = path_1d_domain(len(fa))
    mna = build_measured_reeb_graph(dom1, fa).to_measure_network(arc_bins=4)
    mnb = build_measured_reeb_graph(dom1, fb).to_measure_network(arc_bins=4)
    assert coorbit_w1_distance(mna, mnb) > 0.1
    assert mpcot_fgw_distance(mna, mnb, alpha=0.0, p=2) > 0.1
    assert np.linalg.norm(barrier_image(mna, res=12, max_dh=10, max_eb=10) - barrier_image(mnb, res=12, max_dh=10, max_eb=10)) > 1e-2
    assert np.linalg.norm(signed_height_barrier_descriptor(mna, w_max=10) - signed_height_barrier_descriptor(mnb, w_max=10)) > 1e-2

    # 2. Sign symmetry on W vs discrimination on Fused TLB
    grid = Grid2D(np.linspace(-2, 2, 13), np.linspace(-2, 2, 13))
    X, Y = np.meshgrid(grid.x, grid.y)
    f = (X**2 - 1.0) ** 2 + Y**2
    mn_p = ScalarTopology(grid, "pl-main").measure_network(f)
    mn_n = ScalarTopology(grid, "pl-main").measure_network(-f)
    assert mpcot_tlb_distance(mn_p, mn_n, alpha=0.0, p=2) < 1e-6
    assert mpcot_tlb_distance(mn_p, mn_n, alpha=0.25, p=2) > 0.5

    # 3. Bounded kernel spike resistance
    grid25 = Grid2D(np.linspace(-2, 2, 25), np.linspace(-2, 2, 25))
    X2, Y2 = np.meshgrid(grid25.x, grid25.y)
    fc = (X2**2 - 1.0) ** 2 + Y2**2
    fs = fc.copy()
    fs[5, 12] = -50.0
    mnc = ScalarTopology(grid25, "pl-main").measure_network(fc)
    mns = ScalarTopology(grid25, "pl-main").measure_network(fs)
    assert mpcot_tlb_distance(mnc, mns, alpha=0.0, cap_scale=2.0, p=1) < 0.03

    # Bounded excess-volume coarsening prunes the extreme -50 spike FIRST while keeping both real wells!
    rgs = ScalarTopology(grid25, "pl-main").measured_pcot(fs)
    feats = extract_reeb_vortex_features(rgs)
    spike_feats = [ft for ft in feats if ft.birth < -40.0]
    assert len(spike_feats) == 1 and spike_feats[0].effective_area < 0.005
    rg_c, _ = coarsen_measured_reeb(
        rgs, min_excess_volume=0.01, max_total_error=0.02, cap_scale=2.0, protect_boundary=True
    )
    assert abs(rg_c.total_mass() - 1.0) < 1e-12
    assert all(nd.height > -1.0 for nd in rg_c.nodes)
    assert len([nd for nd in rg_c.nodes if nd.kind == "min"]) == 2


def test_disk_pcot_roundtrip_bridge():
    for disk in (
        DiskPCOT.from_ribbon(doublewell_example().orbit),
        DiskPCOT.from_ribbon(mixed_disk_example().orbit),
    ):
        rg = disk_pcot_to_measured_reeb(disk)
        assert abs(rg.total_mass() - 1.0) < 1e-12
        restored = measured_reeb_to_disk_pcot(rg)
        assert restored.decode_boundary_cut_word() == disk.decode_boundary_cut_word()
        for band in range(len(disk.edges)):
            assert restored.decode_cut_word(band) == disk.decode_cut_word(band)

    # Torus Reeb graph with cycle cannot convert to DiskPCOT
    tx = np.linspace(0.0, 2 * np.pi, 10, endpoint=False)
    tgrid = Grid2D(tx, tx, periods=(2 * np.pi, 2 * np.pi))
    XT, _ = np.meshgrid(tgrid.x, tgrid.y)
    rg_torus = ScalarTopology(tgrid, "pl-main").measured_pcot(np.cos(XT))
    with pytest.raises(ValueError, match="connected tree"):
        rg_torus.to_disk_pcot()


def test_velocity_topology_measured_pcot_analytic_and_bundled_fields():
    # 1. Periodic Taylor-Green vortex (exact Hamiltonian on torus -> fft_hhd)
    tx = np.linspace(0.0, 2 * np.pi, 20, endpoint=False)
    tgrid = Grid2D(tx, tx, periods=(2 * np.pi, 2 * np.pi))
    X, Y = np.meshgrid(tgrid.x, tgrid.y)
    psi_true = np.sin(X) * np.sin(Y)
    u = np.sin(X) * np.cos(Y) + 0.5  # add constant harmonic mean flow u_0 = 0.5
    v = -np.cos(X) * np.sin(Y)
    field_tg = VectorField2D(u, v, grid=tgrid)
    res_tg = VelocityTopology(field_tg).measured_pcot(method="auto")
    assert res_tg.method == "fft_hhd"
    assert res_tg.harmonic_energy_ratio is not None and res_tg.harmonic_energy_ratio > 0.2
    assert res_tg.gradient_energy_ratio is not None and res_tg.gradient_energy_ratio < 1e-10
    assert np.allclose(res_tg.psi, psi_true, atol=1e-10)
    assert abs(res_tg.reeb.total_mass() - 1.0) < 1e-12

    # 2. Non-uniform Duffing exact Hamiltonian velocity -> least_squares
    x_nu = np.array([-2.0, -1.5, -1.0, -0.6, -0.2, 0.0, 0.3, 0.7, 1.0, 1.4, 2.0])
    y_nu = np.array([-1.5, -0.9, -0.4, 0.0, 0.4, 1.0, 1.5])
    ngrid = Grid2D(x_nu, y_nu)
    Xn, Yn = np.meshgrid(ngrid.x, ngrid.y)
    field_d = VectorField2D(Yn, -Xn * (Xn**2 - 1.0), grid=ngrid)
    res_d = VelocityTopology(field_d).measured_pcot(method="auto")
    assert res_d.method == "least_squares"
    assert res_d.hamiltonian_energy_ratio > 0.90
    assert abs(res_d.reeb.total_mass() - 1.0) < 1e-12

    # The synthetic wake has a uniform grid. The isolated vortex uses stretched axes.
    data = Path(__file__).resolve().parents[2] / "examples" / "data"
    for name, method in [("synthetic_wake", "natural_hhd"), ("synthetic_vortex", "least_squares")]:
        field = read_field_csv(data / f"{name}.csv")
        result = VelocityTopology(field).measured_pcot(method="auto")
        assert result.method == method
        assert abs(result.reeb.total_mass() - 1.0) < 1e-12
