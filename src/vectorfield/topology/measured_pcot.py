"""Measured Persistent COT (MPCOT): area-equipped Reeb graphs, optimal transport metrics,
certified excess-volume coarsening, vectorizations, and DiskPCOT / Grid2D bridges.

A scalar field f on a measured domain (M, mu) pushes both height h and area measure
nu = q_* mu onto its Reeb graph R_f = M / ~_f. Equipped with the Bauer-Ge-Wang
band-span metric w_f(u, v) = inf_{gamma: u~v} (max_gamma h - min_gamma h),
centered height h_tilde = h - E_nu[h], and boundary barrier beta(u) = w_f(u, B),
R_f becomes a canonical attributed metric measure space satisfying:

1. On a common weighted domain, with uncapped structure and alpha=0, the exact
   distances satisfy:
       0.5 * W_1(Law(w_f), Law(w_g)) <= TLB_1 <= TLB_2 <= d_{GW,2} <= inf_c ||f - g - c||_inf
2. With alpha=0 and p=1, capping band spans at scale tau bounds spike
   distortion by eta * tau when spans can change only for pairs with an
   endpoint in a set of mass eta. Centered height features can change globally.
3. Certified mass-preserving coarsening: contracting a leaf branch U to its saddle s
   distorts d_{GW,1} by at most its excess volume V(U) = int_U |h(s) - h(x)| d mu(x).
4. Continuous effective core area: A_eff(U) = V(U) / dh(U) avoids flat-background jumps.
5. Exact COT recovery on generic single-saddle Morse disks via DiskPCOT conversion.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from ._measured_ot import fgw_objective_sq, solve_emd, solve_fgw_cg, wasserstein_1d
from .disk_pcot import DiskPCOT
from .domain import RectilinearMesh

if TYPE_CHECKING:
    from ..core import Grid2D, VectorField2D


# ---------------------------------------------------------------------------
# 1. Weighted Domains & Grid2D Adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeightedDomain:
    """Discrete domain with explicit adjacency, optional triangulation, and vertex areas."""

    n_vertices: int
    edges: tuple[tuple[int, int], ...]
    triangles: tuple[tuple[int, int, int], ...]
    masses: np.ndarray  # strictly positive, sums to 1.0
    total_area: float
    boundary: frozenset[int]
    adjacency_kind: str
    weight_mode: str = "area"
    shape: tuple[int, ...] | None = None
    periodic: tuple[bool, ...] = ()
    orientation: int = 1


def _axis_cell_widths(coords: np.ndarray, period: float | None) -> np.ndarray:
    """Voronoi/trapezoidal dual-cell width for each sample along one axis."""
    n = len(coords)
    if period is not None:
        diffs = np.empty(n, dtype=float)
        diffs[:-1] = np.diff(coords)
        diffs[-1] = (coords[0] + period) - coords[-1]
        return 0.5 * (diffs + np.roll(diffs, 1))
    diffs = np.diff(coords)
    w = np.empty(n, dtype=float)
    w[0] = 0.5 * diffs[0]
    w[-1] = 0.5 * diffs[-1]
    if n > 2:
        w[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
    return w


def domain_from_grid(
    grid: Grid2D,
    *,
    adjacency: Literal["pl-main", "pl-anti", "axial", "eight"] = "pl-main",
    weights: Literal["area", "uniform"] = "area",
    orientation: int = 1,
) -> WeightedDomain:
    """Build a WeightedDomain from a VectorField Grid2D with explicit adjacency and weights."""
    if adjacency not in ("pl-main", "pl-anti", "axial", "eight"):
        raise ValueError("choose adjacency from pl-main, pl-anti, axial or eight")
    if weights not in ("area", "uniform"):
        raise ValueError("weights must be 'area' or 'uniform'")

    mesh = RectilinearMesh(
        grid.x, grid.y, tuple(p is not None for p in grid.periods), grid.periods, grid.boundary
    )
    ny, nx = grid.shape
    edges = tuple(mesh.iter_edges(adjacency))
    triangles: tuple[tuple[int, int, int], ...] = ()
    if adjacency == "pl-main":
        triangles = mesh.pl_triangles("main")
    elif adjacency == "pl-anti":
        triangles = mesh.pl_triangles("anti")

    if weights == "area":
        wx = _axis_cell_widths(grid.x, grid.periods[0])
        wy = _axis_cell_widths(grid.y, grid.periods[1])
        raw = np.outer(wy, wx).ravel()
    else:
        raw = np.ones(ny * nx, dtype=float)
    total = float(raw.sum())
    masses = raw / total

    boundary_nodes: set[int] = set()
    if grid.periods[1] is None:
        for i in range(nx):
            boundary_nodes.add(i)
            boundary_nodes.add((ny - 1) * nx + i)
    if grid.periods[0] is None:
        for j in range(ny):
            boundary_nodes.add(j * nx)
            boundary_nodes.add(j * nx + nx - 1)

    return WeightedDomain(
        n_vertices=ny * nx,
        edges=edges,
        triangles=triangles,
        masses=masses,
        total_area=total,
        boundary=frozenset(boundary_nodes),
        adjacency_kind=adjacency,
        weight_mode=weights,
        shape=(ny, nx),
        periodic=(grid.periods[1] is not None, grid.periods[0] is not None),
        orientation=orientation,
    )


def path_1d_domain(
    n: int,
    weights: np.ndarray | None = None,
    *,
    boundary: Iterable[int] | None = None,
) -> WeightedDomain:
    """1D path graph with optional vertex weights."""
    if n < 2:
        raise ValueError("n must be >= 2")
    edges = tuple((i, i + 1) for i in range(n - 1))
    raw = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    total = float(raw.sum())
    masses = raw / total
    bset = frozenset({0, n - 1} if boundary is None else boundary)
    return WeightedDomain(
        n_vertices=n,
        edges=edges,
        triangles=(),
        masses=masses,
        total_area=total,
        boundary=bset,
        adjacency_kind="path-1d",
        weight_mode="custom" if weights is not None else "uniform",
        shape=(n,),
        periodic=(False,),
    )


# ---------------------------------------------------------------------------
# 2. Exact Active-Contour Measured Reeb Graph (Disks, Boxes, AND Tori)
# ---------------------------------------------------------------------------


@dataclass
class ReebNode:
    """Critical (or boundary) node of a MeasuredReebGraph."""

    node_id: int
    height: float
    own_mass: float
    touches_boundary: bool
    kind: str  # "min", "max", "saddle", "regular"


@dataclass
class ReebArc:
    """Monotone orbit band connecting two ReebNodes with exact interior mass profile."""

    arc_id: int
    lo: int
    hi: int
    points_h: np.ndarray
    points_m: np.ndarray
    touches_boundary: bool

    @property
    def total_mass(self) -> float:
        return float(self.points_m.sum())


@dataclass
class MeasuredReebGraph:
    """Measured Reeb graph (R_f, h, nu, B, orientation)."""

    nodes: list[ReebNode]
    arcs: list[ReebArc]
    total_area: float
    orientation: int = 1
    adjacency_kind: str = "pl-main"
    weight_mode: str = "area"
    coarsening_error_bound: float = 0.0

    def total_mass(self) -> float:
        return float(
            sum(nd.own_mass for nd in self.nodes) + sum(arc.total_mass for arc in self.arcs)
        )

    def n_components(self) -> int:
        if not self.nodes:
            return 0
        adj: dict[int, list[int]] = {nd.node_id: [] for nd in self.nodes}
        for arc in self.arcs:
            adj[arc.lo].append(arc.hi)
            adj[arc.hi].append(arc.lo)
        seen: set[int] = set()
        comps = 0
        for nid in adj:
            if nid in seen:
                continue
            comps += 1
            q = deque([nid])
            seen.add(nid)
            while q:
                u = q.popleft()
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w)
                        q.append(w)
        return comps

    def betti_1(self) -> int:
        """First Betti number (number of independent Reeb cycles; 0 for trees)."""
        return len(self.arcs) - len(self.nodes) + self.n_components()

    def arc_mass(self, arc_id: int) -> float:
        """Total normalized mass carried on arc (interior points + leaf own_mass if leaf)."""
        deg = [0] * len(self.nodes)
        for a in self.arcs:
            deg[a.lo] += 1
            deg[a.hi] += 1
        a = self.arcs[arc_id]
        m = a.total_mass
        if deg[a.lo] == 1:
            m += self.nodes[a.lo].own_mass
        if deg[a.hi] == 1:
            m += self.nodes[a.hi].own_mass
        return float(m)

    def coarsen(
        self,
        *,
        min_excess_volume: float = 0.0,
        max_total_error: float | None = None,
        max_arcs: int | None = None,
        protect_boundary: bool = False,
        cap_scale: float | None = None,
    ) -> tuple[MeasuredReebGraph, list[VortexFeature]]:
        return coarsen_measured_reeb(
            self,
            min_excess_volume=min_excess_volume,
            max_total_error=max_total_error,
            max_arcs=max_arcs,
            protect_boundary=protect_boundary,
            cap_scale=cap_scale,
        )

    def vortex_features(self) -> list[VortexFeature]:
        return extract_reeb_vortex_features(self)

    def to_measure_network(self, *, arc_bins: int = 4) -> MeasureNetwork:
        return reeb_to_measure_network(self, arc_bins=arc_bins)

    def to_disk_pcot(self, *, boundary_node: int | None = None) -> DiskPCOT:
        return measured_reeb_to_disk_pcot(self, boundary_node=boundary_node)


def _build_1d_measured_reeb(domain: WeightedDomain, vals: np.ndarray) -> MeasuredReebGraph:
    n = domain.n_vertices
    runs_h: list[float] = []
    runs_m: list[float] = []
    runs_b: list[bool] = []
    i = 0
    while i < n:
        h = float(vals[i])
        m = float(domain.masses[i])
        b = i in domain.boundary
        j = i + 1
        while j < n and float(vals[j]) == h:
            m += float(domain.masses[j])
            b = b or (j in domain.boundary)
            j += 1
        runs_h.append(h)
        runs_m.append(m)
        runs_b.append(b)
        i = j

    r = len(runs_h)
    if r == 1:
        return MeasuredReebGraph(
            nodes=[ReebNode(0, runs_h[0], runs_m[0], runs_b[0], "min")],
            arcs=[],
            total_area=domain.total_area,
            orientation=domain.orientation,
            adjacency_kind=domain.adjacency_kind,
            weight_mode=domain.weight_mode,
        )

    crit_indices: list[int] = [0]
    for k in range(1, r - 1):
        if (runs_h[k] < runs_h[k - 1] and runs_h[k] < runs_h[k + 1]) or (
            runs_h[k] > runs_h[k - 1] and runs_h[k] > runs_h[k + 1]
        ):
            crit_indices.append(k)
    crit_indices.append(r - 1)

    nodes: list[ReebNode] = []
    for nid, k in enumerate(crit_indices):
        h = runs_h[k]
        left_hi = k > 0 and runs_h[k - 1] > h
        right_hi = k < r - 1 and runs_h[k + 1] > h
        left_lo = k > 0 and runs_h[k - 1] < h
        right_lo = k < r - 1 and runs_h[k + 1] < h
        if (left_hi or k == 0) and (right_hi or k == r - 1):
            kind = "min"
        elif (left_lo or k == 0) and (right_lo or k == r - 1):
            kind = "max"
        else:
            kind = "saddle"
        nodes.append(ReebNode(nid, h, runs_m[k], runs_b[k], kind))

    arcs: list[ReebArc] = []
    for aid in range(len(crit_indices) - 1):
        c0, c1 = crit_indices[aid], crit_indices[aid + 1]
        lo_id, hi_id = (aid, aid + 1) if runs_h[c0] < runs_h[c1] else (aid + 1, aid)
        inner = list(range(c0 + 1, c1))
        pts_h = np.asarray([runs_h[k] for k in inner], dtype=float)
        pts_m = np.asarray([runs_m[k] for k in inner], dtype=float)
        bnd = any(runs_b[k] for k in inner)
        arcs.append(ReebArc(aid, lo_id, hi_id, pts_h, pts_m, bnd))

    return MeasuredReebGraph(
        nodes=nodes,
        arcs=arcs,
        total_area=domain.total_area,
        orientation=domain.orientation,
        adjacency_kind=domain.adjacency_kind,
        weight_mode=domain.weight_mode,
    )


def build_measured_reeb_graph(
    domain: WeightedDomain,
    values: np.ndarray,
) -> MeasuredReebGraph:
    """Exact active-contour PL Measured Reeb Graph on triangulated 2D domains or 1D paths.

    Conserves total vertex area exactly, supports disks/rectangles with boundaries as
    well as periodic cylinders/tori with Reeb cycles, and contracts flat plateaus
    cleanly after Simulation-of-Simplicity sweep.
    """
    vals = np.asarray(values, dtype=float).ravel()
    if vals.shape[0] != domain.n_vertices:
        raise ValueError(f"Expected {domain.n_vertices} scalar samples, got {vals.shape[0]}")
    if not np.all(np.isfinite(vals)):
        raise ValueError("Scalar values must be finite")

    if domain.adjacency_kind == "path-1d":
        return _build_1d_measured_reeb(domain, vals)
    if not domain.triangles:
        raise ValueError(
            "build_measured_reeb_graph requires a triangulated PL domain ('pl-main' or 'pl-anti') "
            f"or 'path-1d'; got {domain.adjacency_kind!r}. For raw non-interpolated graphs, use "
            "raw_graph_to_measure_network()."
        )

    n = domain.n_vertices
    order = np.argsort(vals, kind="mergesort")
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)

    inc_tris: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
    lower_nbrs: list[list[int]] = [[] for _ in range(n)]
    upper_nbrs: list[list[int]] = [[] for _ in range(n)]

    for u, v in domain.edges:
        if rank[u] < rank[v]:
            upper_nbrs[u].append(v)
            lower_nbrs[v].append(u)
        else:
            upper_nbrs[v].append(u)
            lower_nbrs[u].append(v)

    for t0, t1, t2 in domain.triangles:
        tri = tuple(sorted((t0, t1, t2), key=lambda x: rank[x]))
        a, b, c = tri
        inc_tris[a].append(tri)
        inc_tris[b].append(tri)
        inc_tris[c].append(tri)

    active_adj: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
    edge_arc: dict[tuple[int, int], int] = {}

    def _add_active_edge(e: tuple[int, int], arc_id: int = -1) -> None:
        if e not in active_adj:
            active_adj[e] = {}
        edge_arc[e] = arc_id

    def _link_edges(e1: tuple[int, int], e2: tuple[int, int]) -> None:
        active_adj[e1][e2] = active_adj[e1].get(e2, 0) + 1
        active_adj[e2][e1] = active_adj[e2].get(e1, 0) + 1

    def _unlink_edges(e1: tuple[int, int], e2: tuple[int, int]) -> None:
        d1 = active_adj.get(e1)
        if d1 is not None and e2 in d1:
            if d1[e2] <= 1:
                del d1[e2]
            else:
                d1[e2] -= 1
        d2 = active_adj.get(e2)
        if d2 is not None and e1 in d2:
            if d2[e1] <= 1:
                del d2[e1]
            else:
                d2[e1] -= 1

    def _remove_active_edge(e: tuple[int, int]) -> None:
        nbrs = list(active_adj.pop(e, {}).keys())
        for nb in nbrs:
            d = active_adj.get(nb)
            if d is not None:
                d.pop(e, None)
        edge_arc.pop(e, None)

    def _is_link_connected(verts: list[int], tris_v: list[tuple[int, int, int]]) -> bool:
        if len(verts) <= 1:
            return len(verts) == 1
        vset = set(verts)
        ladj: dict[int, list[int]] = {u: [] for u in vset}
        for a, b, c in tris_v:
            in_t = [x for x in (a, b, c) if x in vset]
            if len(in_t) == 2:
                ladj[in_t[0]].append(in_t[1])
                ladj[in_t[1]].append(in_t[0])
        seen = {verts[0]}
        q = deque([verts[0]])
        while q:
            cur = q.popleft()
            for nxt in ladj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return len(seen) == len(vset)

    nodes: list[ReebNode] = []
    arc_lo: list[int] = []
    arc_hi: list[int] = []
    arc_pts_h: list[list[float]] = []
    arc_pts_m: list[list[float]] = []
    arc_bnd: list[bool] = []

    def new_node(h: float, m: float, bnd: bool, kind: str) -> int:
        nid = len(nodes)
        nodes.append(ReebNode(nid, h, m, bnd, kind))
        return nid

    def new_arc(lo_nid: int) -> int:
        aid = len(arc_lo)
        arc_lo.append(lo_nid)
        arc_hi.append(-1)
        arc_pts_h.append([])
        arc_pts_m.append([])
        arc_bnd.append(False)
        return aid

    for step in range(n):
        v = int(order[step])
        hv = float(vals[v])
        mv = float(domain.masses[v])
        bv = v in domain.boundary
        lo_ns = lower_nbrs[v]
        hi_ns = upper_nbrs[v]
        tris_v = inc_tris[v]

        in_edges = [(u, v) for u in lo_ns]
        out_edges = [(v, w) for w in hi_ns]

        is_regular = False
        reg_arc = -1
        if in_edges and out_edges:
            in_arcs = {edge_arc[e] for e in in_edges}
            if (
                len(in_arcs) == 1
                and _is_link_connected(lo_ns, tris_v)
                and _is_link_connected(hi_ns, tris_v)
            ):
                is_regular = True
                reg_arc = next(iter(in_arcs))

        if is_regular:
            for e in out_edges:
                _add_active_edge(e, reg_arc)
            for a, b, c in tris_v:
                if a == v:
                    _link_edges((v, b), (v, c))
                elif b == v:
                    _unlink_edges((a, v), (a, c))
                    _link_edges((a, c), (v, c))
                else:
                    _unlink_edges((a, v), (b, v))
            for e in in_edges:
                _remove_active_edge(e)

            arc_pts_h[reg_arc].append(hv)
            arc_pts_m[reg_arc].append(mv)
            if bv:
                arc_bnd[reg_arc] = True
            continue

        old_arcs = {edge_arc[e] for e in in_edges}
        kind = "min" if not in_edges else ("max" if not out_edges else "saddle")
        nid = new_node(hv, mv, bv, kind)

        for e in out_edges:
            _add_active_edge(e, -1)

        seed_edges: list[tuple[int, int]] = list(out_edges)
        for a, b, c in tris_v:
            if a == v:
                _link_edges((v, b), (v, c))
            elif b == v:
                _unlink_edges((a, v), (a, c))
                _link_edges((a, c), (v, c))
                seed_edges.append((a, c))
            else:
                _unlink_edges((a, v), (b, v))

        for e in in_edges:
            _remove_active_edge(e)

        for aid in old_arcs:
            arc_hi[aid] = nid

        seen_e: set[tuple[int, int]] = set()
        for se in seed_edges:
            if se not in active_adj or se in seen_e:
                continue
            comp_edges: list[tuple[int, int]] = []
            q = deque([se])
            seen_e.add(se)
            while q:
                ce = q.popleft()
                comp_edges.append(ce)
                for ne in active_adj[ce]:
                    if ne not in seen_e:
                        seen_e.add(ne)
                        q.append(ne)
            new_aid = new_arc(nid)
            for ce in comp_edges:
                edge_arc[ce] = new_aid

    raw_arcs: list[ReebArc] = []
    for aid in range(len(arc_lo)):
        if arc_hi[aid] == -1:
            raise RuntimeError(f"Unclosed Reeb arc {aid}")
        raw_arcs.append(
            ReebArc(
                arc_id=aid,
                lo=arc_lo[aid],
                hi=arc_hi[aid],
                points_h=np.asarray(arc_pts_h[aid], dtype=float),
                points_m=np.asarray(arc_pts_m[aid], dtype=float),
                touches_boundary=arc_bnd[aid],
            )
        )

    raw_graph = MeasuredReebGraph(
        nodes=nodes,
        arcs=raw_arcs,
        total_area=domain.total_area,
        orientation=domain.orientation,
        adjacency_kind=domain.adjacency_kind,
        weight_mode=domain.weight_mode,
    )
    return _contract_zero_height_arcs(raw_graph)


def _contract_zero_height_arcs(rg: MeasuredReebGraph) -> MeasuredReebGraph:
    n = len(rg.nodes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    zero_arcs: list[ReebArc] = []
    pos_arcs: list[ReebArc] = []
    for arc in rg.arcs:
        if rg.nodes[arc.lo].height == rg.nodes[arc.hi].height:
            zero_arcs.append(arc)
            ra, rb = find(arc.lo), find(arc.hi)
            if ra != rb:
                parent[rb] = ra
        else:
            pos_arcs.append(arc)

    if not zero_arcs:
        return rg

    groups: dict[int, list[int]] = {}
    for nd in rg.nodes:
        groups.setdefault(find(nd.node_id), []).append(nd.node_id)

    root_to_new: dict[int, int] = {}
    new_nodes: list[ReebNode] = []
    for new_id, (r, members) in enumerate(sorted(groups.items())):
        root_to_new[r] = new_id
        h = rg.nodes[members[0]].height
        m = sum(rg.nodes[i].own_mass for i in members)
        bnd = any(rg.nodes[i].touches_boundary for i in members)
        new_nodes.append(ReebNode(new_id, h, m, bnd, "regular"))

    for arc in zero_arcs:
        nid = root_to_new[find(arc.lo)]
        nd = new_nodes[nid]
        nd.own_mass += arc.total_mass
        nd.touches_boundary = nd.touches_boundary or arc.touches_boundary

    new_arcs: list[ReebArc] = []
    up_deg = [0] * len(new_nodes)
    dn_deg = [0] * len(new_nodes)
    for aid, arc in enumerate(pos_arcs):
        lo = root_to_new[find(arc.lo)]
        hi = root_to_new[find(arc.hi)]
        if new_nodes[lo].height > new_nodes[hi].height:
            lo, hi = hi, lo
        up_deg[lo] += 1
        dn_deg[hi] += 1
        new_arcs.append(
            ReebArc(aid, lo, hi, arc.points_h.copy(), arc.points_m.copy(), arc.touches_boundary)
        )

    for nd in new_nodes:
        u, d = up_deg[nd.node_id], dn_deg[nd.node_id]
        if d == 0 and u > 0:
            nd.kind = "min"
        elif u == 0 and d > 0:
            nd.kind = "max"
        elif u == 1 and d == 1:
            nd.kind = "regular"
        else:
            nd.kind = "saddle"

    return _merge_regular_nodes(
        MeasuredReebGraph(
            nodes=new_nodes,
            arcs=new_arcs,
            total_area=rg.total_area,
            orientation=rg.orientation,
            adjacency_kind=rg.adjacency_kind,
            weight_mode=rg.weight_mode,
            coarsening_error_bound=rg.coarsening_error_bound,
        )
    )


def _merge_regular_nodes(rg: MeasuredReebGraph) -> MeasuredReebGraph:
    up_arcs: dict[int, list[int]] = {nd.node_id: [] for nd in rg.nodes}
    dn_arcs: dict[int, list[int]] = {nd.node_id: [] for nd in rg.nodes}
    for arc in rg.arcs:
        up_arcs[arc.lo].append(arc.arc_id)
        dn_arcs[arc.hi].append(arc.arc_id)

    regular = {
        nd.node_id
        for nd in rg.nodes
        if len(up_arcs[nd.node_id]) == 1 and len(dn_arcs[nd.node_id]) == 1
    }
    if not regular:
        return rg

    kept_old = [nd.node_id for nd in rg.nodes if nd.node_id not in regular]
    old_to_new = {oid: i for i, oid in enumerate(kept_old)}
    new_nodes = [
        ReebNode(
            i,
            rg.nodes[oid].height,
            rg.nodes[oid].own_mass,
            rg.nodes[oid].touches_boundary,
            rg.nodes[oid].kind,
        )
        for i, oid in enumerate(kept_old)
    ]

    visited_arcs: set[int] = set()
    new_arcs: list[ReebArc] = []
    for oid in kept_old:
        for aid in up_arcs[oid]:
            if aid in visited_arcs:
                continue
            cur_aid = aid
            pts_h: list[np.ndarray] = []
            pts_m: list[np.ndarray] = []
            bnd = False
            while True:
                visited_arcs.add(cur_aid)
                arc = rg.arcs[cur_aid]
                if arc.points_h.size:
                    pts_h.append(arc.points_h)
                    pts_m.append(arc.points_m)
                bnd = bnd or arc.touches_boundary
                nxt = arc.hi
                if nxt in regular:
                    nd = rg.nodes[nxt]
                    pts_h.append(np.array([nd.height], dtype=float))
                    pts_m.append(np.array([nd.own_mass], dtype=float))
                    bnd = bnd or nd.touches_boundary
                    cur_aid = up_arcs[nxt][0]
                else:
                    hi_new = old_to_new[nxt]
                    break
            all_h = np.concatenate(pts_h) if pts_h else np.empty(0, dtype=float)
            all_m = np.concatenate(pts_m) if pts_m else np.empty(0, dtype=float)
            new_arcs.append(
                ReebArc(len(new_arcs), old_to_new[oid], hi_new, all_h, all_m, bnd)
            )

    return MeasuredReebGraph(
        nodes=new_nodes,
        arcs=new_arcs,
        total_area=rg.total_area,
        orientation=rg.orientation,
        adjacency_kind=rg.adjacency_kind,
        weight_mode=rg.weight_mode,
        coarsening_error_bound=rg.coarsening_error_bound,
    )


# ---------------------------------------------------------------------------
# 3. Excess-Volume Coarsening & Continuous Effective Core Area Features
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VortexFeature:
    """Extremum-to-saddle vortex feature extracted by excess-volume peeling.

    Attributes:
      sign: -1 for local minimum (CCW if orientation=+1), +1 for local maximum (CW).
      birth: Height at the local extremum.
      death: Height at the merging/splitting saddle.
      dh: Height persistence |death - birth| (flux).
      raw_area: Normalized area of the peeled leaf arc.
      excess_volume: V = int |death - h| d mu (exact d_{GW,1} pruning cost).
      effective_area: A_eff = V / dh (continuous core area, invariant to flat backgrounds).
      touches_boundary: Whether the branch touches the domain boundary.
      pruned: Whether this branch was contracted under the requested coarsening budget.
    """

    sign: int
    birth: float
    death: float
    dh: float
    raw_area: float
    excess_volume: float
    effective_area: float
    touches_boundary: bool
    pruned: bool


def coarsen_measured_reeb(
    rg: MeasuredReebGraph,
    *,
    min_excess_volume: float = 0.0,
    max_total_error: float | None = None,
    max_arcs: int | None = None,
    protect_boundary: bool = False,
    cap_scale: float | None = None,
) -> tuple[MeasuredReebGraph, list[VortexFeature]]:
    """Iteratively contract leaf arcs with smallest excess volume V = int |h(s)-h| d mu
    (or bounded excess volume V_tau = int tau * tanh(|h(s)-h|/tau) d mu when cap_scale is set).

    Preserves total mass exactly and tracks a certified cumulative d_{GW,1} error bound.
    """
    nodes = {
        nd.node_id: ReebNode(nd.node_id, nd.height, nd.own_mass, nd.touches_boundary, nd.kind)
        for nd in rg.nodes
    }
    arcs = {
        a.arc_id: ReebArc(
            a.arc_id, a.lo, a.hi, a.points_h.copy(), a.points_m.copy(), a.touches_boundary
        )
        for a in rg.arcs
    }
    inc: dict[int, set[int]] = {nid: set() for nid in nodes}
    for aid, a in arcs.items():
        inc[a.lo].add(aid)
        inc[a.hi].add(aid)

    records: list[VortexFeature] = []
    err_bound = rg.coarsening_error_bound

    def _h_diff(d: np.ndarray | float) -> np.ndarray | float:
        if cap_scale is None:
            return d
        return cap_scale * np.tanh(np.asarray(d, dtype=float) / cap_scale)

    def leaf_stats(leaf_nid: int, aid: int) -> tuple[float, float, float, float, int]:
        a = arcs[aid]
        saddle_nid = a.hi if a.lo == leaf_nid else a.lo
        hs = nodes[saddle_nid].height
        hl = nodes[leaf_nid].height
        leaf_m = nodes[leaf_nid].own_mass
        dh_leaf = abs(hs - hl)
        raw_vol = leaf_m * dh_leaf
        score_vol = leaf_m * float(_h_diff(dh_leaf))
        if a.points_h.size:
            diffs = np.abs(hs - a.points_h)
            raw_vol += float(np.sum(a.points_m * diffs))
            score_vol += float(np.sum(a.points_m * _h_diff(diffs)))
        area = leaf_m + a.total_mass
        sign = -1 if hl < hs else 1
        return score_vol, raw_vol, area, dh_leaf, sign

    while len(arcs) > 1:
        best = None
        for nid, aids in inc.items():
            if len(aids) != 1:
                continue
            if protect_boundary and nodes[nid].touches_boundary:
                continue
            aid = next(iter(aids))
            a = arcs[aid]
            saddle = a.hi if a.lo == nid else a.lo
            if len(inc[saddle]) <= 1:
                continue
            score_vol, raw_vol, area, dh, sign = leaf_stats(nid, aid)
            cand = (score_vol, dh, area, raw_vol, nid, aid, saddle, sign)
            if best is None or cand < best:
                best = cand

        if best is None:
            break
        score_vol, dh, area, raw_vol, leaf_nid, aid, saddle_nid, sign = best
        need_prune = (score_vol <= min_excess_volume) or (max_arcs is not None and len(arcs) > max_arcs)
        if not need_prune:
            break
        if max_total_error is not None and (err_bound + score_vol) > max_total_error + 1e-15:
            break

        leaf_nd = nodes.pop(leaf_nid)
        arc_obj = arcs.pop(aid)
        inc.pop(leaf_nid)
        inc[saddle_nid].remove(aid)

        sad_nd = nodes[saddle_nid]
        sad_nd.own_mass += leaf_nd.own_mass + arc_obj.total_mass
        sad_nd.touches_boundary = (
            sad_nd.touches_boundary or leaf_nd.touches_boundary or arc_obj.touches_boundary
        )
        err_bound += score_vol

        eff_a = (raw_vol / dh) if dh > 1e-12 else area
        records.append(
            VortexFeature(
                sign=sign,
                birth=leaf_nd.height,
                death=sad_nd.height,
                dh=dh,
                raw_area=area,
                excess_volume=raw_vol,
                effective_area=eff_a,
                touches_boundary=leaf_nd.touches_boundary or arc_obj.touches_boundary,
                pruned=True,
            )
        )

        if len(inc[saddle_nid]) == 2:
            a1_id, a2_id = list(inc[saddle_nid])
            a1, a2 = arcs[a1_id], arcs[a2_id]
            if (a1.hi == saddle_nid and a2.lo == saddle_nid) or (
                a2.hi == saddle_nid and a1.lo == saddle_nid
            ):
                lower_a, upper_a = (a1, a2) if a1.hi == saddle_nid else (a2, a1)
                low_id, up_id = (a1_id, a2_id) if a1.hi == saddle_nid else (a2_id, a1_id)
                merged_h = np.concatenate(
                    [lower_a.points_h, np.array([sad_nd.height]), upper_a.points_h]
                )
                merged_m = np.concatenate(
                    [lower_a.points_m, np.array([sad_nd.own_mass]), upper_a.points_m]
                )
                merged_bnd = (
                    lower_a.touches_boundary or sad_nd.touches_boundary or upper_a.touches_boundary
                )
                lo_end, hi_end = lower_a.lo, upper_a.hi
                arcs.pop(low_id)
                arcs.pop(up_id)
                inc[lo_end].remove(low_id)
                inc[hi_end].remove(up_id)
                nodes.pop(saddle_nid)
                inc.pop(saddle_nid)

                arcs[low_id] = ReebArc(low_id, lo_end, hi_end, merged_h, merged_m, merged_bnd)
                inc[lo_end].add(low_id)
                inc[hi_end].add(low_id)

    for nid, aids in inc.items():
        if len(aids) == 1:
            aid = next(iter(aids))
            _, raw_vol, area, dh, sign = leaf_stats(nid, aid)
            a = arcs[aid]
            sad = a.hi if a.lo == nid else a.lo
            eff_a = (raw_vol / dh) if dh > 1e-12 else area
            records.append(
                VortexFeature(
                    sign=sign,
                    birth=nodes[nid].height,
                    death=nodes[sad].height,
                    dh=dh,
                    raw_area=area,
                    excess_volume=raw_vol,
                    effective_area=eff_a,
                    touches_boundary=nodes[nid].touches_boundary or a.touches_boundary,
                    pruned=False,
                )
            )

    sorted_nids = sorted(nodes.keys())
    nmap = {old: i for i, old in enumerate(sorted_nids)}
    new_nodes: list[ReebNode] = []
    up_d = [0] * len(sorted_nids)
    dn_d = [0] * len(sorted_nids)
    new_arcs: list[ReebArc] = []
    for aid, a in enumerate(arcs.values()):
        lo, hi = nmap[a.lo], nmap[a.hi]
        up_d[lo] += 1
        dn_d[hi] += 1
        new_arcs.append(ReebArc(aid, lo, hi, a.points_h, a.points_m, a.touches_boundary))
    for i, old in enumerate(sorted_nids):
        nd = nodes[old]
        u, d = up_d[i], dn_d[i]
        kind = "min" if (d == 0 and u > 0) else "max" if (u == 0 and d > 0) else "saddle"
        new_nodes.append(ReebNode(i, nd.height, nd.own_mass, nd.touches_boundary, kind))

    return (
        MeasuredReebGraph(
            nodes=new_nodes,
            arcs=new_arcs,
            total_area=rg.total_area,
            orientation=rg.orientation,
            adjacency_kind=rg.adjacency_kind,
            weight_mode=rg.weight_mode,
            coarsening_error_bound=err_bound,
        ),
        records,
    )


def extract_reeb_vortex_features(rg: MeasuredReebGraph) -> list[VortexFeature]:
    """Peel all leaf branches in excess-volume order to obtain every local extremum's
    (dh, raw_area, excess_volume, effective_area = V / dh)."""
    _, recs = coarsen_measured_reeb(rg, min_excess_volume=math.inf, max_arcs=1)
    return recs


# ---------------------------------------------------------------------------
# 4. Canonical Measure-Network & Distances (Co-Orbit W1 <= TLB <= FGW)
# ---------------------------------------------------------------------------


@dataclass
class MeasureNetwork:
    """Finite attributed metric measure space induced by a MeasuredReebGraph or raw graph.

    `arc_index[k]` records which Reeb arc (or -1 for critical/raw nodes) node `k`
    originated from, enabling arc-level transport aggregation in time-series tracking.
    """

    heights: np.ndarray
    masses: np.ndarray
    W: np.ndarray
    B_minus: np.ndarray
    B_plus: np.ndarray
    h_centered: np.ndarray
    boundary_dist: np.ndarray
    has_boundary: bool
    arc_index: np.ndarray | None = None
    node_kind: tuple[str, ...] = ()


def compute_exact_band_span_matrix(
    heights: np.ndarray,
    edges: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact all-pairs (W, B_minus, B_plus) on any finite connected graph.

    Exact on both trees (contour trees) and cyclic graphs (torus Reeb graphs).
    """
    k = len(heights)
    adj: list[list[int]] = [[] for _ in range(k)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    W = np.full((k, k), np.inf, dtype=float)
    B_minus = np.full((k, k), np.inf, dtype=float)
    B_plus = np.full((k, k), -np.inf, dtype=float)

    for s in range(k):
        dist = np.full(k, np.inf, dtype=float)
        dist[s] = heights[s]
        pq: list[tuple[float, int]] = [(float(heights[s]), s)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v in adj[u]:
                nd = d if d >= heights[v] else float(heights[v])
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        B_minus[s] = dist

    for s in range(k):
        dist = np.full(k, np.inf, dtype=float)
        dist[s] = -heights[s]
        pq = [(float(-heights[s]), s)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v in adj[u]:
                nd = d if d >= -heights[v] else float(-heights[v])
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        B_plus[s] = -dist

    if len(edges) == k - 1:
        W = B_minus - B_plus
    else:
        for m in np.unique(heights):
            allowed = heights >= m - 1e-15
            for s in range(k):
                if not allowed[s]:
                    continue
                dist = np.full(k, np.inf, dtype=float)
                dist[s] = heights[s]
                pq = [(float(heights[s]), s)]
                while pq:
                    d, u = heapq.heappop(pq)
                    if d > dist[u]:
                        continue
                    for v in adj[u]:
                        if not allowed[v]:
                            continue
                        nd = d if d >= heights[v] else float(heights[v])
                        if nd < dist[v]:
                            dist[v] = nd
                            heapq.heappush(pq, (nd, v))
                W[s] = np.minimum(W[s], dist - m)

    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    B_minus = 0.5 * (B_minus + B_minus.T)
    B_plus = 0.5 * (B_plus + B_plus.T)
    return W, B_minus, B_plus


def reeb_to_measure_network(
    rg: MeasuredReebGraph,
    *,
    arc_bins: int = 4,
) -> MeasureNetwork:
    """Convert a MeasuredReebGraph to a finite MeasureNetwork using continuous,
    sign-symmetric linear hat-weight projection along each monotone arc."""
    n_crit = len(rg.nodes)
    deg = [0] * n_crit
    leaf_arc_map: dict[int, int] = {}
    for a in rg.arcs:
        deg[a.lo] += 1
        deg[a.hi] += 1
    for a in rg.arcs:
        if deg[a.lo] == 1:
            leaf_arc_map[a.lo] = a.arc_id
        if deg[a.hi] == 1:
            leaf_arc_map[a.hi] = a.arc_id

    node_h: list[float] = [nd.height for nd in rg.nodes]
    node_m: list[float] = [nd.own_mass for nd in rg.nodes]
    node_b: list[bool] = [nd.touches_boundary for nd in rg.nodes]
    node_arc: list[int] = [leaf_arc_map.get(nd.node_id, -1) for nd in rg.nodes]
    node_kind: list[str] = [nd.kind for nd in rg.nodes]
    edges: list[tuple[int, int]] = []

    for arc in rg.arcs:
        lo, hi = arc.lo, arc.hi
        h_lo, h_hi = rg.nodes[lo].height, rg.nodes[hi].height
        if arc.points_h.size == 0 or arc_bins <= 0 or h_hi <= h_lo:
            if arc.points_h.size > 0:
                m_sum = float(arc.points_m.sum())
                h_mean = float(np.sum(arc.points_h * arc.points_m) / m_sum)
                mid = len(node_h)
                node_h.append(h_mean)
                node_m.append(m_sum)
                node_b.append(arc.touches_boundary)
                node_arc.append(arc.arc_id)
                node_kind.append("arc")
                edges.append((lo, mid))
                edges.append((mid, hi))
            else:
                edges.append((lo, hi))
            continue

        m_knots = arc_bins
        knots = np.linspace(h_lo, h_hi, m_knots + 2)
        knot_mass = np.zeros(m_knots + 2, dtype=float)
        pos_scaled = np.clip(
            (arc.points_h - h_lo) / (h_hi - h_lo) * (m_knots + 1), 0.0, m_knots + 1
        )
        idx_lo = np.minimum(np.floor(pos_scaled).astype(int), m_knots)
        frac = pos_scaled - idx_lo
        np.add.at(knot_mass, idx_lo, (1.0 - frac) * arc.points_m)
        np.add.at(knot_mass, idx_lo + 1, frac * arc.points_m)

        node_m[lo] += float(knot_mass[0])
        node_m[hi] += float(knot_mass[-1])
        if arc.touches_boundary and knot_mass[0] > 0:
            node_b[lo] = True
        if arc.touches_boundary and knot_mass[-1] > 0:
            node_b[hi] = True

        prev = lo
        for k_idx in range(1, m_knots + 1):
            km = float(knot_mass[k_idx])
            if km <= 0.0:
                continue
            nid = len(node_h)
            node_h.append(float(knots[k_idx]))
            node_m.append(km)
            node_b.append(arc.touches_boundary)
            node_arc.append(arc.arc_id)
            node_kind.append("arc")
            edges.append((prev, nid))
            prev = nid
        edges.append((prev, hi))

    heights = np.asarray(node_h, dtype=float)
    masses = np.asarray(node_m, dtype=float)
    arc_arr = np.asarray(node_arc, dtype=int)
    W_full, Bm_full, Bp_full = compute_exact_band_span_matrix(heights, edges)

    bnd_idx = [i for i, flag in enumerate(node_b) if flag]
    has_bnd = len(bnd_idx) > 0
    bnd_dist_full = W_full[:, bnd_idx].min(axis=1) if has_bnd else np.zeros(len(heights))

    pos = masses > 0
    heights = heights[pos]
    masses = masses[pos]
    masses = masses / masses.sum()
    W = W_full[np.ix_(pos, pos)]
    Bm = Bm_full[np.ix_(pos, pos)]
    Bp = Bp_full[np.ix_(pos, pos)]
    bnd_dist = bnd_dist_full[pos]
    h_centered = heights - float(np.sum(masses * heights))
    arc_kept = arc_arr[pos]
    kinds_kept = tuple(k for k, keep in zip(node_kind, pos) if keep)

    return MeasureNetwork(
        heights=heights,
        masses=masses,
        W=W,
        B_minus=Bm,
        B_plus=Bp,
        h_centered=h_centered,
        boundary_dist=bnd_dist,
        has_boundary=has_bnd,
        arc_index=arc_kept,
        node_kind=kinds_kept,
    )


def raw_graph_to_measure_network(
    domain: WeightedDomain,
    values: np.ndarray,
) -> MeasureNetwork:
    """Exact MeasureNetwork directly on a raw (non-interpolated) weighted graph."""
    vals = np.asarray(values, dtype=float).ravel()
    if vals.shape[0] != domain.n_vertices:
        raise ValueError("values length mismatch")
    W, Bm, Bp = compute_exact_band_span_matrix(vals, list(domain.edges))
    masses = domain.masses / domain.masses.sum()
    bnd_idx = sorted(domain.boundary)
    has_bnd = len(bnd_idx) > 0
    bnd_dist = W[:, bnd_idx].min(axis=1) if has_bnd else np.zeros(len(vals), dtype=float)
    h_centered = vals - float(np.sum(masses * vals))
    return MeasureNetwork(
        heights=vals.copy(),
        masses=masses,
        W=W,
        B_minus=Bm,
        B_plus=Bp,
        h_centered=h_centered,
        boundary_dist=bnd_dist,
        has_boundary=has_bnd,
        arc_index=np.full(len(vals), -1, dtype=int),
        node_kind=("raw",) * len(vals),
    )


def _prepare_fgw_inputs(
    m1: MeasureNetwork,
    m2: MeasureNetwork,
    *,
    alpha: float,
    use_boundary: bool,
    cap_scale: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if cap_scale is not None and (not math.isfinite(cap_scale) or cap_scale <= 0.0):
        raise ValueError("cap_scale must be positive and finite")

    def _transform(x: np.ndarray) -> np.ndarray:
        return x if cap_scale is None else cap_scale * np.tanh(x / cap_scale)

    C1 = _transform(m1.W)
    C2 = _transform(m2.W)

    if alpha > 0.0:
        f1_cols = [_transform(m1.h_centered)]
        f2_cols = [_transform(m2.h_centered)]
        if use_boundary and (m1.has_boundary or m2.has_boundary):
            f1_cols.append(_transform(m1.boundary_dist))
            f2_cols.append(_transform(m2.boundary_dist))
        F1 = np.column_stack(f1_cols)
        F2 = np.column_stack(f2_cols)
        diff = F1[:, None, :] - F2[None, :, :]
        M_sq = np.mean(diff**2, axis=-1)
        M_l1 = np.sqrt(np.maximum(0.0, M_sq))
    else:
        M_sq = np.zeros((len(m1.masses), len(m2.masses)), dtype=float)
        M_l1 = np.zeros((len(m1.masses), len(m2.masses)), dtype=float)
    return C1, C2, M_l1, M_sq


def _row_distributions(C: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(C, axis=1, kind="stable")
    cdf = np.cumsum(masses[order], axis=1)
    cdf /= cdf[:, -1:]
    return np.take_along_axis(C, order, axis=1), cdf


def _row_transport_costs(
    C1: np.ndarray, C2: np.ndarray, masses1: np.ndarray, masses2: np.ndarray,
    p: int, n_quantiles: int | None,
) -> np.ndarray:
    """Integrate distances between each pair of weighted row quantile functions."""
    values1, cdfs1 = _row_distributions(C1, masses1)
    values2, cdfs2 = _row_distributions(C2, masses2)
    if n_quantiles is not None:
        grid = (np.arange(n_quantiles) + 0.5) / n_quantiles
        q1 = [v[np.searchsorted(c, grid)] for v, c in zip(values1, cdfs1)]
        q2 = np.stack([v[np.searchsorted(c, grid)] for v, c in zip(values2, cdfs2)])
        return np.array([np.mean(np.abs(row - q2) ** p, axis=1) for row in q1])

    n1, n2 = len(masses1), len(masses2)
    costs = np.empty((n1, n2))
    # Merge the CDF jumps for one source row and all target rows at a time.
    # Each quantile stays constant between two consecutive jumps.
    positions = np.arange(n1 + n2)
    for i, (values, cdf) in enumerate(zip(values1, cdfs1)):
        jumps = np.concatenate((np.broadcast_to(cdf, (n2, n1)), cdfs2), axis=1)
        order = np.argsort(jumps, axis=1, kind="stable")
        widths = np.diff(np.take_along_axis(jumps, order, axis=1), prepend=0.0, axis=1)
        source_jump = order < n1
        source_idx = np.cumsum(source_jump, axis=1) - source_jump
        target_idx = positions - source_idx
        # Repeated terminal jumps at 1 have zero width.
        left = values[np.minimum(source_idx, n1 - 1)]
        right = np.take_along_axis(values2, np.minimum(target_idx, n2 - 1), axis=1)
        costs[i] = np.sum(widths * np.abs(left - right) ** p, axis=1)
    return costs


def mpcot_tlb_distance(
    m1: MeasureNetwork,
    m2: MeasureNetwork,
    *,
    alpha: float = 0.25,
    use_boundary: bool = True,
    cap_scale: float | None = None,
    p: int = 2,
    n_quantiles: int | None = None,
    return_coupling: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Fused third lower bound on finite measure networks, for p=1 or p=2.

    By default, weighted row quantile distances are integrated exactly and the
    outer transport LP is solved to numerical tolerance. An integer
    `n_quantiles` selects midpoint quadrature, whose error can have either sign.
    """
    if p not in (1, 2):
        raise ValueError(f"Unsupported p={p}")
    if n_quantiles is not None and (
        not isinstance(n_quantiles, (int, np.integer)) or n_quantiles <= 0
    ):
        raise ValueError("n_quantiles must be a positive integer or None")
    C1, C2, M_l1, M_sq = _prepare_fgw_inputs(
        m1, m2, alpha=alpha, use_boundary=use_boundary, cap_scale=cap_scale
    )
    cost_struct = _row_transport_costs(C1, C2, m1.masses, m2.masses, p, n_quantiles)
    total_cost = (1.0 - alpha) * cost_struct + alpha * (M_sq if p == 2 else M_l1)
    G, obj = solve_emd(m1.masses, m2.masses, total_cost)
    val = 0.5 * max(0.0, obj) ** (1.0 / p)
    return (val, G) if return_coupling else val


def mpcot_fgw_coupling(
    m1: MeasureNetwork,
    m2: MeasureNetwork,
    *,
    alpha: float = 0.25,
    use_boundary: bool = True,
    cap_scale: float | None = None,
    p: int = 2,
    n_restarts: int = 3,
) -> tuple[float, float, np.ndarray]:
    """Return the exact-integral TLB, a feasible FGW upper bound, and its coupling.

    Bounds are subject to floating-point and LP tolerances. Multistart
    conditional gradient searches for a low-cost coupling of the two networks.
    """
    C1, C2, M_l1, M_sq = _prepare_fgw_inputs(
        m1, m2, alpha=alpha, use_boundary=use_boundary, cap_scale=cap_scale
    )
    tlb_val, G_tlb = mpcot_tlb_distance(
        m1,
        m2,
        alpha=alpha,
        use_boundary=use_boundary,
        cap_scale=cap_scale,
        p=p,
        n_quantiles=None,
        return_coupling=True,
    )

    inits: list[np.ndarray] = [
        G_tlb,
        np.outer(m1.masses, m2.masses),
    ]
    if n_restarts >= 3:
        # Symmetry-breaking height+boundary+eccentricity alignment breaks GW saddle points
        # on symmetric multi-vortex flows (e.g. quadrupoles with identical twin eddies).
        rng = np.random.default_rng(0)
        e1 = C1 @ m1.masses
        e2 = C2 @ m2.masses
        M_align = (e1[:, None] - e2[None, :]) ** 2 + M_sq
        scale = max(float(M_align.max()), 1.0)
        M_jitter = M_align + (1e-5 * scale) * rng.uniform(0.0, 1.0, size=M_align.shape)
        G_j, _ = solve_emd(m1.masses, m2.masses, M_jitter)
        inits.append(G_j)
    if n_restarts >= 4:
        rng2 = np.random.default_rng(1)
        for _ in range(n_restarts - 3):
            G_r, _ = solve_emd(
                m1.masses, m2.masses, rng2.uniform(0.0, 1.0, size=(len(m1.masses), len(m2.masses)))
            )
            inits.append(G_r)

    best_T = G_tlb
    best_sq = math.inf
    for G0 in inits:
        T, obj_sq = solve_fgw_cg(
            C1, C2, M_sq, m1.masses, m2.masses, feat_weight=alpha, G0=G0
        )
        if obj_sq < best_sq:
            best_sq = obj_sq
            best_T = T

    if p == 2:
        upper_sq = fgw_objective_sq(C1, C2, M_sq, m1.masses, m2.masses, best_T, alpha)
        return tlb_val, 0.5 * math.sqrt(upper_sq), best_T

    if p == 1:
        def _eval_l1(T: np.ndarray) -> float:
            nz = np.argwhere(T > 0.0)
            weights = T[nz[:, 0], nz[:, 1]]
            c1_sub = C1[np.ix_(nz[:, 0], nz[:, 0])]
            c2_sub = C2[np.ix_(nz[:, 1], nz[:, 1])]
            struct_l1 = float(np.sum(np.abs(c1_sub - c2_sub) * np.outer(weights, weights)))
            if alpha > 0.0:
                feat_l1 = float(np.sum(M_l1 * T))
                return 0.5 * ((1.0 - alpha) * struct_l1 + alpha * feat_l1)
            return 0.5 * struct_l1

        v_best = _eval_l1(best_T)
        v_tlb = _eval_l1(G_tlb)
        if v_tlb < v_best:
            return tlb_val, v_tlb, G_tlb
        return tlb_val, v_best, best_T

    raise ValueError(f"Unsupported p={p}")


def mpcot_fgw_distance(
    m1: MeasureNetwork,
    m2: MeasureNetwork,
    *,
    alpha: float = 0.25,
    use_boundary: bool = True,
    cap_scale: float | None = None,
    p: int = 2,
    n_restarts: int = 3,
    return_bounds: bool = False,
) -> float | tuple[float, float]:
    """Return a numerical upper bound on FGW, or (TLB, upper) with return_bounds=True."""
    lo, hi, _ = mpcot_fgw_coupling(
        m1,
        m2,
        alpha=alpha,
        use_boundary=use_boundary,
        cap_scale=cap_scale,
        p=p,
        n_restarts=n_restarts,
    )
    return (lo, hi) if return_bounds else hi


# ---------------------------------------------------------------------------
# 5. Measure-Network Vectorizations
# ---------------------------------------------------------------------------


def coorbit_cdf(mn: MeasureNetwork, tau_grid: np.ndarray) -> np.ndarray:
    """Exact Co-Orbit Area CDF C_f(tau) = (nu x nu)({w_f(u,v) <= tau})."""
    tau = np.asarray(tau_grid, dtype=float)
    P = np.outer(mn.masses, mn.masses).ravel()
    w_flat = mn.W.ravel()
    order = np.argsort(w_flat, kind="mergesort")
    w_sorted = w_flat[order]
    cdf_vals = np.cumsum(P[order])
    idx = np.searchsorted(w_sorted, tau, side="right") - 1
    return np.where(idx >= 0, cdf_vals[np.maximum(idx, 0)], 0.0)


def coorbit_w1_distance(m1: MeasureNetwork, m2: MeasureNetwork) -> float:
    """Exact 1D Wasserstein-1 distance between Law(w_f(X,Y)) and Law(w_g(X,Y))."""
    p1 = np.outer(m1.masses, m1.masses).ravel()
    p2 = np.outer(m2.masses, m2.masses).ravel()
    return wasserstein_1d(m1.W.ravel(), m2.W.ravel(), p1, p2, p=1)


def barrier_image(
    mn: MeasureNetwork,
    *,
    res: int = 24,
    max_dh: float | None = None,
    max_eb: float | None = None,
    sigma: float | None = None,
) -> np.ndarray:
    """2D PCOT Barrier Image: Gaussian-smoothed distribution of (|h(u)-h(v)|, E_f(u,v))
    under nu x nu, where E_f(u,v) = w_f(u,v) - |h(u)-h(v)| >= 0 is the excess barrier."""
    dh = np.abs(mn.heights[:, None] - mn.heights[None, :]).ravel()
    eb = np.maximum(0.0, mn.W - np.abs(mn.heights[:, None] - mn.heights[None, :])).ravel()
    P = np.outer(mn.masses, mn.masses).ravel()

    mdh = max(float(dh.max()) if max_dh is None else float(max_dh), 1e-6)
    meb = max(float(eb.max()) if max_eb is None else float(max_eb), 1e-6)

    gx = np.linspace(0.0, mdh, res)
    gy = np.linspace(0.0, meb, res)
    sx = (mdh / (res * 0.6)) if sigma is None else float(sigma)
    sy = (meb / (res * 0.6)) if sigma is None else float(sigma)

    kx = np.exp(-0.5 * ((dh[:, None] - gx[None, :]) / sx) ** 2)
    ky = np.exp(-0.5 * ((eb[:, None] - gy[None, :]) / sy) ** 2)
    return (kx * P[:, None]).T @ ky


def signed_height_barrier_descriptor(
    mn: MeasureNetwork,
    *,
    n_bins: int = 24,
    h_range: tuple[float, float] = (-2.0, 2.0),
    w_max: float = 3.0,
) -> np.ndarray:
    """Compact shift-invariant ML feature vector combining sampled Co-orbit CDF,
    centered height CDF, boundary-distance CDF, and 12x12 Barrier Image."""
    tau_grid = np.linspace(0.0, w_max, n_bins)
    c_cdf = coorbit_cdf(mn, tau_grid)

    h_grid = np.linspace(h_range[0], h_range[1], n_bins)
    h_order = np.argsort(mn.h_centered, kind="mergesort")
    h_cum = np.cumsum(mn.masses[h_order])
    h_idx = np.searchsorted(mn.h_centered[h_order], h_grid, side="right") - 1
    h_cdf = np.where(h_idx >= 0, h_cum[np.maximum(h_idx, 0)], 0.0)

    b_grid = np.linspace(0.0, w_max, n_bins)
    b_order = np.argsort(mn.boundary_dist, kind="mergesort")
    b_cum = np.cumsum(mn.masses[b_order])
    b_idx = np.searchsorted(mn.boundary_dist[b_order], b_grid, side="right") - 1
    b_cdf = np.where(b_idx >= 0, b_cum[np.maximum(b_idx, 0)], 0.0)

    b_img = barrier_image(mn, res=12, max_dh=w_max, max_eb=w_max).ravel()
    return np.concatenate([c_cdf, h_cdf, b_cdf, b_img])


# ---------------------------------------------------------------------------
# 6. Bridges to DiskPCOT and Velocity Fields
# ---------------------------------------------------------------------------


def disk_pcot_to_measured_reeb(
    disk: DiskPCOT,
    *,
    band_masses: Iterable[float] | None = None,
) -> MeasuredReebGraph:
    """Lift a known DiskPCOT tree to a MeasuredReebGraph.

    If `band_masses` is omitted, each band receives mass proportional to its height
    span (matching a uniform-period action distribution).
    """
    heights = [float(h) for h in disk.heights]
    n = len(heights)
    m_bands = len(disk.edges)
    if band_masses is None:
        raw_m = np.array([max(1e-12, heights[hi] - heights[lo]) for lo, hi in disk.edges])
    else:
        raw_m = np.asarray(list(band_masses), dtype=float)
        if raw_m.shape != (m_bands,) or np.any(raw_m <= 0):
            raise ValueError("band_masses must be strictly positive with one weight per band")
    total_area = float(raw_m.sum())
    norm_m = raw_m / total_area

    up_d = [0] * n
    dn_d = [0] * n
    for lo, hi in disk.edges:
        up_d[lo] += 1
        dn_d[hi] += 1

    nodes: list[ReebNode] = []
    for i in range(n):
        u, d = up_d[i], dn_d[i]
        kind = "min" if (d == 0 and u > 0) else "max" if (u == 0 and d > 0) else "saddle"
        nodes.append(ReebNode(i, heights[i], 0.0, i == disk.boundary, kind))

    arcs: list[ReebArc] = []
    for aid, (lo, hi) in enumerate(disk.edges):
        mid_h = 0.5 * (heights[lo] + heights[hi])
        arcs.append(
            ReebArc(
                arc_id=aid,
                lo=lo,
                hi=hi,
                points_h=np.array([mid_h], dtype=float),
                points_m=np.array([norm_m[aid]], dtype=float),
                touches_boundary=(lo == disk.boundary or hi == disk.boundary),
            )
        )

    return MeasuredReebGraph(
        nodes=nodes,
        arcs=arcs,
        total_area=total_area,
        orientation=disk.orientation,
        adjacency_kind="disk-pcot",
        weight_mode="custom" if band_masses is not None else "span-uniform",
    )


def measured_reeb_to_disk_pcot(
    rg: MeasuredReebGraph,
    *,
    boundary_node: int | None = None,
) -> DiskPCOT:
    """Convert a tree-shaped, single-saddle MeasuredReebGraph to a DiskPCOT so all cut
    COT words can be decoded directly via `decode_cut_word` / `decode_boundary_cut_word`."""
    if rg.betti_1() != 0 or rg.n_components() != 1:
        raise ValueError(
            f"DiskPCOT requires a connected tree (got betti_1={rg.betti_1()}, "
            f"components={rg.n_components()})"
        )
    deg = [0] * len(rg.nodes)
    for a in rg.arcs:
        deg[a.lo] += 1
        deg[a.hi] += 1

    if boundary_node is None:
        bnd_leaves = [nd.node_id for nd in rg.nodes if deg[nd.node_id] == 1 and nd.touches_boundary]
        if len(bnd_leaves) != 1:
            raise ValueError(
                f"Expected a unique boundary leaf to construct DiskPCOT; found {len(bnd_leaves)} "
                "(pass boundary_node explicitly if needed)"
            )
        boundary_node = bnd_leaves[0]

    heights = tuple(Fraction(nd.height).limit_denominator(10**9) for nd in rg.nodes)
    edges = tuple((a.lo, a.hi) for a in rg.arcs)
    return DiskPCOT(heights=heights, edges=edges, boundary=boundary_node, orientation=rg.orientation)


@dataclass(frozen=True)
class VelocityMeasuredPCOT:
    """Measured PCOT extracted from a 2D velocity field together with stream-function provenance."""

    reeb: MeasuredReebGraph
    psi: np.ndarray
    method: str
    hamiltonian_energy_ratio: float
    residual_energy_ratio: float
    gradient_energy_ratio: float | None = None
    harmonic_energy_ratio: float | None = None


def _least_squares_stream_function(field: VectorField2D) -> tuple[np.ndarray, float, float]:
    """Discrete L2-optimal stream function psi minimizing ||(psi_y, -psi_x) - (u, v)||^2
    on an arbitrary (possibly non-uniform or periodic) rectilinear Grid2D.

    Exact (zero residual) whenever field = (psi_y, -psi_x) is Hamiltonian.
    """
    grid = field.grid
    ny, nx = grid.shape
    n = ny * nx
    px, py = grid.periods
    x, y = grid.x, grid.y
    u, v = field.u, field.v

    # Assemble edge equations (b - a = rhs) weighted by 1/len so normal equations match L2 velocity norm:
    #   horizontal edge (j, i) -> (j, i+1): (psi[b] - psi[a]) / dx = -v_mid
    #   vertical edge   (j, i) -> (j+1, i): (psi[b] - psi[a]) / dy = +u_mid
    rows_l: list[int] = []
    cols_l: list[int] = []
    vals_l: list[float] = []
    rhs = np.zeros(n, dtype=float)

    edge_records: list[tuple[int, int, float, float, float]] = []

    def add_edge(a: int, b: int, inv_h: float, target_grad: float, cell_w: float) -> None:
        # Minimizes cell_w * ((psi[b] - psi[a]) * inv_h - target_grad)^2
        w = cell_w * (inv_h**2)
        rows_l.extend((a, b, a, b))
        cols_l.extend((a, b, b, a))
        vals_l.extend((w, w, -w, -w))
        g = cell_w * inv_h * target_grad
        rhs[a] -= g
        rhs[b] += g
        edge_records.append((a, b, inv_h, target_grad, cell_w))

    wx = _axis_cell_widths(x, px)
    wy = _axis_cell_widths(y, py)

    # Horizontal edges
    nx_edges = nx if px is not None else nx - 1
    for j in range(ny):
        for i in range(nx_edges):
            i2 = (i + 1) % nx
            dx = (x[0] + px - x[-1]) if (i == nx - 1 and px is not None) else (x[i + 1] - x[i])
            a = j * nx + i
            b = j * nx + i2
            v_mid = 0.5 * (v[j, i] + v[j, i2])
            add_edge(a, b, 1.0 / dx, -v_mid, dx * wy[j])

    # Vertical edges
    ny_edges = ny if py is not None else ny - 1
    for j in range(ny_edges):
        j2 = (j + 1) % ny
        dy = (y[0] + py - y[-1]) if (j == ny - 1 and py is not None) else (y[j + 1] - y[j])
        for i in range(nx):
            a = j * nx + i
            b = j2 * nx + i
            u_mid = 0.5 * (u[j, i] + u[j2, i])
            add_edge(a, b, 1.0 / dy, u_mid, wx[i] * dy)

    L = coo_matrix((vals_l, (rows_l, cols_l)), shape=(n, n)).tocsr()
    # Pin gauge psi[0] = 0 via elimination of row/col 0
    L_lil = L.tolil()
    L_lil[0, :] = 0.0
    L_lil[:, 0] = 0.0
    L_lil[0, 0] = 1.0
    rhs[0] = 0.0
    psi_flat = spsolve(L_lil.tocsr(), rhs)
    psi_flat = psi_flat - float(psi_flat.mean())
    psi = psi_flat.reshape(ny, nx)

    # Evaluate exact discrete orthogonal-projection energy ratios in the same edge inner product:
    # e_ham + e_res == e_tot to machine precision (Pythagorean theorem for L2 projection!).
    e_tot = 0.0
    e_ham = 0.0
    e_res = 0.0
    for a, b, inv_h, target_grad, cell_w in edge_records:
        rec_grad = (psi_flat[b] - psi_flat[a]) * inv_h
        e_tot += cell_w * (target_grad**2)
        e_ham += cell_w * (rec_grad**2)
        e_res += cell_w * ((target_grad - rec_grad) ** 2)

    if e_tot <= 1e-30:
        return psi, 1.0, 0.0
    return psi, e_ham / e_tot, e_res / e_tot


def measured_pcot_from_velocity(
    field: VectorField2D,
    *,
    method: Literal["auto", "fft_hhd", "natural_hhd", "least_squares"] = "auto",
    adjacency: Literal["pl-main", "pl-anti"] = "pl-main",
    weights: Literal["area", "uniform"] = "area",
    orientation: int = 1,
) -> VelocityMeasuredPCOT:
    """Extract a MeasuredReebGraph from a 2D velocity field with explicit HHD/projection provenance.

    Methods:
      - 'fft_hhd': exact spectral Helmholtz-Hodge stream function on doubly periodic uniform grids.
      - 'natural_hhd': free-space Green-function HHD on cropped uniform rectangles
        (removes harmonic background wind to isolate wake/interior eddies).
      - 'least_squares': discrete L2-optimal total stream function on arbitrary
        (possibly non-uniform, no_flux, or periodic) rectilinear grids (keeps total streamlines).
      - 'auto': chooses 'fft_hhd' on doubly periodic uniform grids, 'natural_hhd' on
        cropped uniform grids, and 'least_squares' otherwise.
    """
    from ..decomposition import (
        fft_helmholtz_hodge_decomposition,
        natural_helmholtz_hodge_decomposition,
    )

    grid = field.grid
    is_uniform = True
    try:
        _ = grid.spacing
    except ValueError:
        is_uniform = False

    chosen = method
    if chosen == "auto":
        if None not in grid.periods and is_uniform:
            chosen = "fft_hhd"
        elif grid.boundary == "cropped" and grid.periods == (None, None) and is_uniform:
            chosen = "natural_hhd"
        else:
            chosen = "least_squares"

    e_tot = float(np.sum(field.values**2))
    grad_ratio: float | None = None
    harm_ratio: float | None = None

    if chosen == "fft_hhd":
        hhd = fft_helmholtz_hodge_decomposition(field)
        psi = hhd.hamiltonian_potential
        e_ham = float(np.sum(hhd.hamiltonian.values**2))
        e_grad = float(np.sum(hhd.gradient.values**2))
        e_harm = float(np.sum(hhd.harmonic.values**2))
        ham_ratio = (e_ham / e_tot) if e_tot > 0 else 1.0
        grad_ratio = (e_grad / e_tot) if e_tot > 0 else 0.0
        harm_ratio = (e_harm / e_tot) if e_tot > 0 else 0.0
        res_ratio = float(np.sum((field.values - hhd.hamiltonian.values) ** 2)) / e_tot if e_tot > 0 else 0.0
    elif chosen == "natural_hhd":
        hhd = natural_helmholtz_hodge_decomposition(field)
        psi = hhd.hamiltonian_potential
        e_ham = float(np.sum(hhd.hamiltonian.values**2))
        e_grad = float(np.sum(hhd.gradient.values**2))
        e_harm = float(np.sum(hhd.harmonic.values**2))
        ham_ratio = (e_ham / e_tot) if e_tot > 0 else 1.0
        grad_ratio = (e_grad / e_tot) if e_tot > 0 else 0.0
        harm_ratio = (e_harm / e_tot) if e_tot > 0 else 0.0
        res_ratio = float(np.sum((field.values - hhd.hamiltonian.values) ** 2)) / e_tot if e_tot > 0 else 0.0
    elif chosen == "least_squares":
        psi, ham_ratio, res_ratio = _least_squares_stream_function(field)
    else:
        raise ValueError(f"Unknown method: {method!r}")

    dom = domain_from_grid(grid, adjacency=adjacency, weights=weights, orientation=orientation)
    rg = build_measured_reeb_graph(dom, psi)
    return VelocityMeasuredPCOT(
        reeb=rg,
        psi=psi,
        method=chosen,
        hamiltonian_energy_ratio=ham_ratio,
        residual_energy_ratio=res_ratio,
        gradient_energy_ratio=grad_ratio,
        harmonic_energy_ratio=harm_ratio,
    )
