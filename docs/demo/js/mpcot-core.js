/**
 * JavaScript implementation of Measured Persistent COT (MPCOT).
 *
 * Mirrors `src/vectorfield/topology/measured_pcot.py`:
 *  - Grid2D PL-main / PL-anti triangulation (bounded rectangles & periodic tori T^2)
 *  - Exact active-contour PL Measured Reeb Graph with full vertex-to-arc preimage tracking
 *  - Zero-height plateau contraction & regular-node merging
 *  - Certified excess-volume coarsening (raw V and bounded V_tau = tau * tanh(|dh|/tau))
 *  - Continuous linear hat projection -> MeasureNetwork & exact Bauer-Ge-Wang band-span metric
 *  - Exact Co-Orbit CDF / W1, Exact Transportation Simplex EMD -> Fused TLB_p, 2D Barrier Image
 *  - Exact H0 Persistence (Union-Find) & Bottleneck Distance (Hopcroft-Karp) for live PH comparison
 *  - Exact Marching Squares level-set contour extraction tagged by Reeb arc
 */

// ---------------------------------------------------------------------------
// 1. Weighted Domains (2D Grid PL & Raw Graphs)
// ---------------------------------------------------------------------------

function axisCellWidths(coords, period = null) {
  const n = coords.length;
  const w = new Float64Array(n);
  if (n === 1) {
    w[0] = 1.0;
    return w;
  }
  if (period !== null) {
    const diffs = new Float64Array(n);
    for (let i = 0; i < n - 1; i++) diffs[i] = coords[i + 1] - coords[i];
    diffs[n - 1] = coords[0] + period - coords[n - 1];
    for (let i = 0; i < n; i++) {
      w[i] = 0.5 * (diffs[i] + diffs[(i - 1 + n) % n]);
    }
    return w;
  }
  w[0] = 0.5 * (coords[1] - coords[0]);
  w[n - 1] = 0.5 * (coords[n - 1] - coords[n - 2]);
  for (let i = 1; i < n - 1; i++) {
    w[i] = 0.5 * (coords[i + 1] - coords[i - 1]);
  }
  return w;
}

export function linspace(start, stop, n, endpoint = true) {
  const arr = new Float64Array(n);
  if (n === 1) {
    arr[0] = start;
    return arr;
  }
  const denom = endpoint ? n - 1 : n;
  const step = (stop - start) / denom;
  for (let i = 0; i < n; i++) arr[i] = start + i * step;
  return arr;
}

export function createGridDomain({
  ny,
  nx,
  x = null,
  y = null,
  periodicX = false,
  periodicY = false,
  periodX = null,
  periodY = null,
  adjacency = "pl-main",
  weights = "area",
  orientation = 1,
}) {
  const xs = x ? Float64Array.from(x) : linspace(0, nx - 1, nx, !periodicX);
  const ys = y ? Float64Array.from(y) : linspace(0, ny - 1, ny, !periodicY);
  const px = periodicX ? (periodX ?? (xs[nx - 1] - xs[0]) + (xs[1] - xs[0])) : null;
  const py = periodicY ? (periodY ?? (ys[ny - 1] - ys[0]) + (ys[1] - ys[0])) : null;

  const n = ny * nx;
  const edges = [];
  const triangles = [];

  const vid = (j, i) => j * nx + i;

  // Horizontal edges
  const nxE = periodicX ? nx : nx - 1;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nxE; i++) {
      edges.push([vid(j, i), vid(j, (i + 1) % nx)]);
    }
  }
  // Vertical edges
  const nyE = periodicY ? ny : ny - 1;
  for (let j = 0; j < nyE; j++) {
    const j2 = (j + 1) % ny;
    for (let i = 0; i < nx; i++) {
      edges.push([vid(j, i), vid(j2, i)]);
    }
  }
  // Diagonal edges & PL triangles
  if (adjacency === "pl-main" || adjacency === "pl-anti" || adjacency === "eight") {
    for (let j = 0; j < nyE; j++) {
      const j2 = (j + 1) % ny;
      for (let i = 0; i < nxE; i++) {
        const i2 = (i + 1) % nx;
        const a = vid(j, i);
        const b = vid(j, i2);
        const c = vid(j2, i);
        const d = vid(j2, i2);
        if (adjacency === "pl-main") {
          edges.push([a, d]);
          triangles.push([a, b, d]);
          triangles.push([a, c, d]);
        } else if (adjacency === "pl-anti") {
          edges.push([b, c]);
          triangles.push([a, b, c]);
          triangles.push([b, c, d]);
        } else {
          edges.push([a, d]);
          edges.push([b, c]);
        }
      }
    }
  }

  const raw = new Float64Array(n);
  if (weights === "area") {
    const wx = axisCellWidths(xs, px);
    const wy = axisCellWidths(ys, py);
    for (let j = 0; j < ny; j++) {
      const wj = wy[j];
      const off = j * nx;
      for (let i = 0; i < nx; i++) raw[off + i] = wj * wx[i];
    }
  } else {
    raw.fill(1.0);
  }
  let totalArea = 0;
  for (let i = 0; i < n; i++) totalArea += raw[i];
  const masses = new Float64Array(n);
  for (let i = 0; i < n; i++) masses[i] = raw[i] / totalArea;

  const boundary = new Uint8Array(n);
  if (!periodicY) {
    for (let i = 0; i < nx; i++) {
      boundary[vid(0, i)] = 1;
      boundary[vid(ny - 1, i)] = 1;
    }
  }
  if (!periodicX) {
    for (let j = 0; j < ny; j++) {
      boundary[vid(j, 0)] = 1;
      boundary[vid(j, nx - 1)] = 1;
    }
  }

  return {
    nVertices: n,
    ny,
    nx,
    x: xs,
    y: ys,
    periodicX,
    periodicY,
    periodX: px,
    periodY: py,
    edges,
    triangles,
    masses,
    totalArea,
    boundary,
    adjacencyKind: adjacency,
    weightMode: weights,
    orientation,
  };
}

export function createRawDomain(nVertices, edges, masses = null, boundaryIndices = []) {
  const raw = masses ? Float64Array.from(masses) : new Float64Array(nVertices).fill(1.0);
  let total = 0;
  for (let i = 0; i < nVertices; i++) total += raw[i];
  const norm = new Float64Array(nVertices);
  for (let i = 0; i < nVertices; i++) norm[i] = raw[i] / total;
  const boundary = new Uint8Array(nVertices);
  for (const b of boundaryIndices) boundary[b] = 1;
  return {
    nVertices,
    edges,
    triangles: [],
    masses: norm,
    totalArea: total,
    boundary,
    adjacencyKind: "raw",
    weightMode: masses ? "custom" : "uniform",
    orientation: 1,
  };
}

// ---------------------------------------------------------------------------
// 2. Exact Active-Contour Measured PL Reeb Graph (with Preimage Tracking!)
// ---------------------------------------------------------------------------

function makeReebHelpers(rg) {
  rg.totalMass = () => {
    let s = 0;
    for (const nd of rg.nodes) s += nd.ownMass;
    for (const a of rg.arcs) s += a.totalMass;
    return s;
  };
  rg.nComponents = () => {
    const n = rg.nodes.length;
    if (n === 0) return 0;
    const adj = Array.from({ length: n }, () => []);
    for (const a of rg.arcs) {
      adj[a.lo].push(a.hi);
      adj[a.hi].push(a.lo);
    }
    const seen = new Uint8Array(n);
    let comps = 0;
    const q = [];
    for (let i = 0; i < n; i++) {
      if (seen[i]) continue;
      comps++;
      seen[i] = 1;
      q.length = 0;
      q.push(i);
      for (let h = 0; h < q.length; h++) {
        const u = q[h];
        for (const w of adj[u]) {
          if (!seen[w]) {
            seen[w] = 1;
            q.push(w);
          }
        }
      }
    }
    return comps;
  };
  rg.betti1 = () => rg.arcs.length - rg.nodes.length + rg.nComponents();
  rg.computeDegrees = () => {
    const deg = new Int32Array(rg.nodes.length);
    for (const a of rg.arcs) {
      deg[a.lo]++;
      deg[a.hi]++;
    }
    return deg;
  };
  rg.arcMass = (arcId) => {
    const deg = rg.computeDegrees();
    const a = rg.arcs[arcId];
    let m = a.totalMass;
    if (deg[a.lo] === 1) m += rg.nodes[a.lo].ownMass;
    if (deg[a.hi] === 1) m += rg.nodes[a.hi].ownMass;
    return m;
  };
  return rg;
}

function buildVertexPreimageIndex(rg, nVertices) {
  const vertexToArc = new Int32Array(nVertices).fill(-1);
  const deg = rg.computeDegrees();
  for (const a of rg.arcs) {
    const owned = [];
    for (let i = 0; i < a.pointsV.length; i++) {
      const v = a.pointsV[i];
      vertexToArc[v] = a.arcId;
      owned.push(v);
    }
    if (deg[a.lo] === 1) {
      for (const v of rg.nodes[a.lo].verts) {
        vertexToArc[v] = a.arcId;
        owned.push(v);
      }
    }
    if (deg[a.hi] === 1) {
      for (const v of rg.nodes[a.hi].verts) {
        vertexToArc[v] = a.arcId;
        owned.push(v);
      }
    }
    a.ownedVerts = owned;
  }
  // Assign saddle vertices to their first incident arc as visual fallback, while keeping saddle list
  for (const nd of rg.nodes) {
    if (deg[nd.nodeId] !== 1) {
      let fallback = -1;
      for (const a of rg.arcs) {
        if (a.lo === nd.nodeId || a.hi === nd.nodeId) {
          fallback = a.arcId;
          break;
        }
      }
      for (const v of nd.verts) {
        if (vertexToArc[v] === -1) vertexToArc[v] = fallback;
      }
    }
  }
  rg.vertexToArc = vertexToArc;
  return rg;
}

export function buildMeasuredReebGraph(domain, values) {
  const n = domain.nVertices;
  const vals = values instanceof Float64Array ? values : Float64Array.from(values);

  // Stable sort by height (tie-break by vertex index: Simulation of Simplicity)
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => {
    const d = vals[a] - vals[b];
    return d !== 0 ? d : a - b;
  });
  const rank = new Int32Array(n);
  for (let i = 0; i < n; i++) rank[order[i]] = i;

  const incTris = Array.from({ length: n }, () => []);
  const lowerNbrs = Array.from({ length: n }, () => []);
  const upperNbrs = Array.from({ length: n }, () => []);

  for (let ei = 0; ei < domain.edges.length; ei++) {
    const [u, v] = domain.edges[ei];
    if (rank[u] < rank[v]) {
      upperNbrs[u].push(v);
      lowerNbrs[v].push(u);
    } else {
      upperNbrs[v].push(u);
      lowerNbrs[u].push(v);
    }
  }

  for (let ti = 0; ti < domain.triangles.length; ti++) {
    const t = domain.triangles[ti];
    let a = t[0], b = t[1], c = t[2];
    if (rank[a] > rank[b]) { const tmp = a; a = b; b = tmp; }
    if (rank[b] > rank[c]) { const tmp = b; b = c; c = tmp; }
    if (rank[a] > rank[b]) { const tmp = a; a = b; b = tmp; }
    const tri = [a, b, c];
    incTris[a].push(tri);
    incTris[b].push(tri);
    incTris[c].push(tri);
  }

  // Edge key encoding: u * n + v (safe for n <= 9e7)
  const ekey = (u, v) => u * n + v;
  const activeAdj = new Map(); // key -> Map(nbrKey -> count)
  const edgeArc = new Map();   // key -> arcId

  function addActiveEdge(k, arcId = -1) {
    if (!activeAdj.has(k)) activeAdj.set(k, new Map());
    edgeArc.set(k, arcId);
  }
  function linkEdges(k1, k2) {
    const m1 = activeAdj.get(k1);
    const m2 = activeAdj.get(k2);
    m1.set(k2, (m1.get(k2) || 0) + 1);
    m2.set(k1, (m2.get(k1) || 0) + 1);
  }
  function unlinkEdges(k1, k2) {
    const m1 = activeAdj.get(k1);
    if (m1 !== undefined) {
      const c1 = m1.get(k2);
      if (c1 !== undefined) {
        if (c1 <= 1) m1.delete(k2);
        else m1.set(k2, c1 - 1);
      }
    }
    const m2 = activeAdj.get(k2);
    if (m2 !== undefined) {
      const c2 = m2.get(k1);
      if (c2 !== undefined) {
        if (c2 <= 1) m2.delete(k1);
        else m2.set(k1, c2 - 1);
      }
    }
  }
  function removeActiveEdge(k) {
    const m = activeAdj.get(k);
    if (m !== undefined) {
      for (const nb of m.keys()) {
        const mn = activeAdj.get(nb);
        if (mn !== undefined) mn.delete(k);
      }
      activeAdj.delete(k);
    }
    edgeArc.delete(k);
  }

  function isLinkConnected(verts, trisV) {
    const len = verts.length;
    if (len <= 1) return len === 1;
    const vset = new Set(verts);
    const ladj = new Map();
    for (let i = 0; i < len; i++) ladj.set(verts[i], []);
    for (let i = 0; i < trisV.length; i++) {
      const [a, b, c] = trisV[i];
      let first = -1, second = -1, cnt = 0;
      if (vset.has(a)) { first = a; cnt++; }
      if (vset.has(b)) { if (cnt === 0) first = b; else second = b; cnt++; }
      if (vset.has(c)) { if (cnt === 0) first = c; else second = c; cnt++; }
      if (cnt === 2) {
        ladj.get(first).push(second);
        ladj.get(second).push(first);
      }
    }
    const seen = new Set([verts[0]]);
    const q = [verts[0]];
    for (let qi = 0; qi < q.length; qi++) {
      const cur = q[qi];
      const nbs = ladj.get(cur);
      for (let j = 0; j < nbs.length; j++) {
        const nxt = nbs[j];
        if (!seen.has(nxt)) {
          seen.add(nxt);
          q.push(nxt);
        }
      }
    }
    return seen.size === len;
  }

  const nodes = [];
  const arcLo = [];
  const arcHi = [];
  const arcPtsH = [];
  const arcPtsM = [];
  const arcPtsV = [];
  const arcBnd = [];

  function newNode(h, m, bnd, kind, v) {
    const nid = nodes.length;
    nodes.push({ nodeId: nid, height: h, ownMass: m, touchesBoundary: bnd, kind, verts: [v] });
    return nid;
  }
  function newArc(loNid) {
    const aid = arcLo.length;
    arcLo.push(loNid);
    arcHi.push(-1);
    arcPtsH.push([]);
    arcPtsM.push([]);
    arcPtsV.push([]);
    arcBnd.push(false);
    return aid;
  }

  for (let step = 0; step < n; step++) {
    const v = order[step];
    const hv = vals[v];
    const mv = domain.masses[v];
    const bv = domain.boundary[v] === 1;
    const loNs = lowerNbrs[v];
    const hiNs = upperNbrs[v];
    const trisV = incTris[v];

    const inKeys = [];
    for (let i = 0; i < loNs.length; i++) inKeys.push(ekey(loNs[i], v));
    const outKeys = [];
    for (let i = 0; i < hiNs.length; i++) outKeys.push(ekey(v, hiNs[i]));

    let isRegular = false;
    let regArc = -1;
    if (inKeys.length > 0 && outKeys.length > 0) {
      let firstArc = edgeArc.get(inKeys[0]);
      let singleArc = true;
      for (let i = 1; i < inKeys.length; i++) {
        if (edgeArc.get(inKeys[i]) !== firstArc) {
          singleArc = false;
          break;
        }
      }
      if (singleArc && isLinkConnected(loNs, trisV) && isLinkConnected(hiNs, trisV)) {
        isRegular = true;
        regArc = firstArc;
      }
    }

    if (isRegular) {
      for (let i = 0; i < outKeys.length; i++) addActiveEdge(outKeys[i], regArc);
      for (let i = 0; i < trisV.length; i++) {
        const [a, b, c] = trisV[i];
        if (a === v) {
          linkEdges(ekey(v, b), ekey(v, c));
        } else if (b === v) {
          unlinkEdges(ekey(a, v), ekey(a, c));
          linkEdges(ekey(a, c), ekey(v, c));
        } else {
          unlinkEdges(ekey(a, v), ekey(b, v));
        }
      }
      for (let i = 0; i < inKeys.length; i++) removeActiveEdge(inKeys[i]);

      arcPtsH[regArc].push(hv);
      arcPtsM[regArc].push(mv);
      arcPtsV[regArc].push(v);
      if (bv) arcBnd[regArc] = true;
      continue;
    }

    const oldArcs = new Set();
    for (let i = 0; i < inKeys.length; i++) oldArcs.add(edgeArc.get(inKeys[i]));
    const kind = inKeys.length === 0 ? "min" : outKeys.length === 0 ? "max" : "saddle";
    const nid = newNode(hv, mv, bv, kind, v);

    for (let i = 0; i < outKeys.length; i++) addActiveEdge(outKeys[i], -1);
    const seedEdges = outKeys.slice();
    for (let i = 0; i < trisV.length; i++) {
      const [a, b, c] = trisV[i];
      if (a === v) {
        linkEdges(ekey(v, b), ekey(v, c));
      } else if (b === v) {
        const kac = ekey(a, c);
        unlinkEdges(ekey(a, v), kac);
        linkEdges(kac, ekey(v, c));
        seedEdges.push(kac);
      } else {
        unlinkEdges(ekey(a, v), ekey(b, v));
      }
    }
    for (let i = 0; i < inKeys.length; i++) removeActiveEdge(inKeys[i]);
    for (const aid of oldArcs) arcHi[aid] = nid;

    const seenE = new Set();
    for (let i = 0; i < seedEdges.length; i++) {
      const se = seedEdges[i];
      if (!activeAdj.has(se) || seenE.has(se)) continue;
      const comp = [se];
      seenE.add(se);
      for (let qi = 0; qi < comp.length; qi++) {
        const ce = comp[qi];
        const nbs = activeAdj.get(ce);
        if (!nbs) continue;
        for (const ne of nbs.keys()) {
          if (!seenE.has(ne)) {
            seenE.add(ne);
            comp.push(ne);
          }
        }
      }
      const newAid = newArc(nid);
      for (let j = 0; j < comp.length; j++) edgeArc.set(comp[j], newAid);
    }
  }

  const rawArcs = [];
  for (let aid = 0; aid < arcLo.length; aid++) {
    const ptsH = Float64Array.from(arcPtsH[aid]);
    const ptsM = Float64Array.from(arcPtsM[aid]);
    const ptsV = Int32Array.from(arcPtsV[aid]);
    let mSum = 0;
    for (let i = 0; i < ptsM.length; i++) mSum += ptsM[i];
    rawArcs.push({
      arcId: aid,
      lo: arcLo[aid],
      hi: arcHi[aid],
      pointsH: ptsH,
      pointsM: ptsM,
      pointsV: ptsV,
      totalMass: mSum,
      touchesBoundary: arcBnd[aid],
      ownedVerts: [],
    });
  }

  const rawRg = makeReebHelpers({
    nodes,
    arcs: rawArcs,
    totalArea: domain.totalArea,
    orientation: domain.orientation,
    adjacencyKind: domain.adjacencyKind,
    weightMode: domain.weightMode,
    coarseningErrorBound: 0.0,
    nVertices: n,
  });

  const contracted = contractZeroHeightArcs(rawRg);
  return buildVertexPreimageIndex(contracted, n);
}

function contractZeroHeightArcs(rg) {
  const n = rg.nodes.length;
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };

  const zeroArcs = [];
  const posArcs = [];
  for (const arc of rg.arcs) {
    if (rg.nodes[arc.lo].height === rg.nodes[arc.hi].height) {
      zeroArcs.push(arc);
      const ra = find(arc.lo);
      const rb = find(arc.hi);
      if (ra !== rb) parent[rb] = ra;
    } else {
      posArcs.push(arc);
    }
  }
  if (zeroArcs.length === 0) return rg;

  const groups = new Map();
  for (const nd of rg.nodes) {
    const r = find(nd.nodeId);
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r).push(nd.nodeId);
  }

  const sortedRoots = Array.from(groups.keys()).sort((a, b) => a - b);
  const rootToNew = new Map();
  const newNodes = [];
  for (let newId = 0; newId < sortedRoots.length; newId++) {
    const r = sortedRoots[newId];
    rootToNew.set(r, newId);
    const members = groups.get(r);
    const h = rg.nodes[members[0]].height;
    let m = 0;
    let bnd = false;
    const verts = [];
    for (const id of members) {
      m += rg.nodes[id].ownMass;
      if (rg.nodes[id].touchesBoundary) bnd = true;
      for (const v of rg.nodes[id].verts) verts.push(v);
    }
    newNodes.push({ nodeId: newId, height: h, ownMass: m, touchesBoundary: bnd, kind: "regular", verts });
  }

  for (const arc of zeroArcs) {
    const nid = rootToNew.get(find(arc.lo));
    const nd = newNodes[nid];
    nd.ownMass += arc.totalMass;
    nd.touchesBoundary = nd.touchesBoundary || arc.touchesBoundary;
    for (let i = 0; i < arc.pointsV.length; i++) nd.verts.push(arc.pointsV[i]);
  }

  const newArcs = [];
  const upDeg = new Int32Array(newNodes.length);
  const dnDeg = new Int32Array(newNodes.length);
  for (let aid = 0; aid < posArcs.length; aid++) {
    const arc = posArcs[aid];
    let lo = rootToNew.get(find(arc.lo));
    let hi = rootToNew.get(find(arc.hi));
    if (newNodes[lo].height > newNodes[hi].height) {
      const tmp = lo; lo = hi; hi = tmp;
    }
    upDeg[lo]++;
    dnDeg[hi]++;
    newArcs.push({
      arcId: aid,
      lo,
      hi,
      pointsH: Float64Array.from(arc.pointsH),
      pointsM: Float64Array.from(arc.pointsM),
      pointsV: Int32Array.from(arc.pointsV),
      totalMass: arc.totalMass,
      touchesBoundary: arc.touchesBoundary,
      ownedVerts: [],
    });
  }

  for (const nd of newNodes) {
    const u = upDeg[nd.nodeId];
    const d = dnDeg[nd.nodeId];
    if (d === 0 && u > 0) nd.kind = "min";
    else if (u === 0 && d > 0) nd.kind = "max";
    else if (u === 1 && d === 1) nd.kind = "regular";
    else nd.kind = "saddle";
  }

  return mergeRegularNodes(
    makeReebHelpers({
      nodes: newNodes,
      arcs: newArcs,
      totalArea: rg.totalArea,
      orientation: rg.orientation,
      adjacencyKind: rg.adjacencyKind,
      weightMode: rg.weightMode,
      coarseningErrorBound: rg.coarseningErrorBound,
      nVertices: rg.nVertices,
    })
  );
}

function mergeRegularNodes(rg) {
  const n = rg.nodes.length;
  const upArcs = Array.from({ length: n }, () => []);
  const dnArcs = Array.from({ length: n }, () => []);
  for (const arc of rg.arcs) {
    upArcs[arc.lo].push(arc.arcId);
    dnArcs[arc.hi].push(arc.arcId);
  }

  const regular = new Set();
  for (const nd of rg.nodes) {
    if (upArcs[nd.nodeId].length === 1 && dnArcs[nd.nodeId].length === 1) {
      regular.add(nd.nodeId);
    }
  }
  if (regular.size === 0) return rg;

  const keptOld = [];
  for (const nd of rg.nodes) {
    if (!regular.has(nd.nodeId)) keptOld.push(nd.nodeId);
  }
  const oldToNew = new Map();
  const newNodes = keptOld.map((oid, i) => {
    oldToNew.set(oid, i);
    const nd = rg.nodes[oid];
    return {
      nodeId: i,
      height: nd.height,
      ownMass: nd.ownMass,
      touchesBoundary: nd.touchesBoundary,
      kind: nd.kind,
      verts: nd.verts.slice(),
    };
  });

  const visitedArcs = new Set();
  const newArcs = [];
  for (const oid of keptOld) {
    for (const aid of upArcs[oid]) {
      if (visitedArcs.has(aid)) continue;
      let curAid = aid;
      const ptsH = [];
      const ptsM = [];
      const ptsV = [];
      let bnd = false;
      let hiNew = -1;
      while (true) {
        visitedArcs.add(curAid);
        const arc = rg.arcs[curAid];
        for (let i = 0; i < arc.pointsH.length; i++) {
          ptsH.push(arc.pointsH[i]);
          ptsM.push(arc.pointsM[i]);
          ptsV.push(arc.pointsV[i]);
        }
        bnd = bnd || arc.touchesBoundary;
        const nxt = arc.hi;
        if (regular.has(nxt)) {
          const nd = rg.nodes[nxt];
          ptsH.push(nd.height);
          ptsM.push(nd.ownMass);
          for (const v of nd.verts) ptsV.push(v);
          bnd = bnd || nd.touchesBoundary;
          curAid = upArcs[nxt][0];
        } else {
          hiNew = oldToNew.get(nxt);
          break;
        }
      }
      let mSum = 0;
      for (let i = 0; i < ptsM.length; i++) mSum += ptsM[i];
      newArcs.push({
        arcId: newArcs.length,
        lo: oldToNew.get(oid),
        hi: hiNew,
        pointsH: Float64Array.from(ptsH),
        pointsM: Float64Array.from(ptsM),
        pointsV: Int32Array.from(ptsV),
        totalMass: mSum,
        touchesBoundary: bnd,
        ownedVerts: [],
      });
    }
  }

  return makeReebHelpers({
    nodes: newNodes,
    arcs: newArcs,
    totalArea: rg.totalArea,
    orientation: rg.orientation,
    adjacencyKind: rg.adjacencyKind,
    weightMode: rg.weightMode,
    coarseningErrorBound: rg.coarseningErrorBound,
    nVertices: rg.nVertices,
  });
}

// ---------------------------------------------------------------------------
// 3. Certified Excess-Volume Coarsening & Vortex Feature Extraction
// ---------------------------------------------------------------------------

export function coarsenMeasuredReeb(
  rg,
  {
    minExcessVolume = 0.0,
    maxTotalError = null,
    maxArcs = null,
    protectBoundary = false,
    capScale = null,
  } = {}
) {
  const nodes = new Map();
  for (const nd of rg.nodes) {
    nodes.set(nd.nodeId, {
      nodeId: nd.nodeId,
      height: nd.height,
      ownMass: nd.ownMass,
      touchesBoundary: nd.touchesBoundary,
      kind: nd.kind,
      verts: nd.verts.slice(),
    });
  }
  const arcs = new Map();
  for (const a of rg.arcs) {
    arcs.set(a.arcId, {
      arcId: a.arcId,
      lo: a.lo,
      hi: a.hi,
      pointsH: Array.from(a.pointsH),
      pointsM: Array.from(a.pointsM),
      pointsV: Array.from(a.pointsV),
      totalMass: a.totalMass,
      touchesBoundary: a.touchesBoundary,
    });
  }
  const inc = new Map();
  for (const nid of nodes.keys()) inc.set(nid, new Set());
  for (const [aid, a] of arcs.entries()) {
    inc.get(a.lo).add(aid);
    inc.get(a.hi).add(aid);
  }

  const hDiff = (d) => (capScale === null ? d : capScale * Math.tanh(d / capScale));

  function leafStats(leafNid, aid) {
    const a = arcs.get(aid);
    const sadNid = a.lo === leafNid ? a.hi : a.lo;
    const hs = nodes.get(sadNid).height;
    const hl = nodes.get(leafNid).height;
    const leafM = nodes.get(leafNid).ownMass;
    const dh = Math.abs(hs - hl);
    let rawVol = leafM * dh;
    let scoreVol = leafM * hDiff(dh);
    for (let i = 0; i < a.pointsH.length; i++) {
      const diff = Math.abs(hs - a.pointsH[i]);
      const pm = a.pointsM[i];
      rawVol += pm * diff;
      scoreVol += pm * hDiff(diff);
    }
    const area = leafM + a.totalMass;
    const sign = hl < hs ? -1 : 1;
    return { scoreVol, rawVol, area, dh, sign, sadNid };
  }

  const records = [];
  let errBound = rg.coarseningErrorBound || 0.0;

  while (arcs.size > 1) {
    let best = null;
    for (const [nid, aids] of inc.entries()) {
      if (aids.size !== 1) continue;
      if (protectBoundary && nodes.get(nid).touchesBoundary) continue;
      const aid = aids.values().next().value;
      const a = arcs.get(aid);
      const sad = a.lo === nid ? a.hi : a.lo;
      if (inc.get(sad).size <= 1) continue;
      const st = leafStats(nid, aid);
      if (
        best === null ||
        st.scoreVol < best.scoreVol ||
        (st.scoreVol === best.scoreVol && st.dh < best.dh) ||
        (st.scoreVol === best.scoreVol && st.dh === best.dh && nid < best.leafNid)
      ) {
        best = { ...st, leafNid: nid, aid };
      }
    }

    if (best === null) break;
    const needPrune =
      best.scoreVol <= minExcessVolume || (maxArcs !== null && arcs.size > maxArcs);
    if (!needPrune) break;
    if (maxTotalError !== null && errBound + best.scoreVol > maxTotalError + 1e-15) break;

    const leafNd = nodes.get(best.leafNid);
    const arcObj = arcs.get(best.aid);
    nodes.delete(best.leafNid);
    arcs.delete(best.aid);
    inc.delete(best.leafNid);
    inc.get(best.sadNid).delete(best.aid);

    const sadNd = nodes.get(best.sadNid);
    sadNd.ownMass += leafNd.ownMass + arcObj.totalMass;
    sadNd.touchesBoundary =
      sadNd.touchesBoundary || leafNd.touchesBoundary || arcObj.touchesBoundary;
    for (const v of leafNd.verts) sadNd.verts.push(v);
    for (const v of arcObj.pointsV) sadNd.verts.push(v);
    errBound += best.scoreVol;

    const effA = best.dh > 1e-12 ? best.rawVol / best.dh : best.area;
    records.push({
      sign: best.sign,
      birth: leafNd.height,
      death: sadNd.height,
      dh: best.dh,
      rawArea: best.area,
      excessVolume: best.rawVol,
      boundedVolume: best.scoreVol,
      effectiveArea: effA,
      touchesBoundary: leafNd.touchesBoundary || arcObj.touchesBoundary,
      pruned: true,
      extremumVertex: leafNd.verts.length ? leafNd.verts[0] : -1,
      origArcId: best.aid,
    });

    // Merge regular saddle if degree became 2 with 1 lower + 1 upper arc
    if (inc.get(best.sadNid).size === 2) {
      const [a1Id, a2Id] = Array.from(inc.get(best.sadNid));
      const a1 = arcs.get(a1Id);
      const a2 = arcs.get(a2Id);
      if ((a1.hi === best.sadNid && a2.lo === best.sadNid) || (a2.hi === best.sadNid && a1.lo === best.sadNid)) {
        const lowerA = a1.hi === best.sadNid ? a1 : a2;
        const upperA = a1.hi === best.sadNid ? a2 : a1;
        const lowId = a1.hi === best.sadNid ? a1Id : a2Id;
        const upId = a1.hi === best.sadNid ? a2Id : a1Id;

        const mergedH = lowerA.pointsH.concat([sadNd.height], upperA.pointsH);
        const mergedM = lowerA.pointsM.concat([sadNd.ownMass], upperA.pointsM);
        const mergedV = lowerA.pointsV.concat(sadNd.verts, upperA.pointsV);
        const mergedBnd = lowerA.touchesBoundary || sadNd.touchesBoundary || upperA.touchesBoundary;
        const loEnd = lowerA.lo;
        const hiEnd = upperA.hi;

        arcs.delete(lowId);
        arcs.delete(upId);
        inc.get(loEnd).delete(lowId);
        inc.get(hiEnd).delete(upId);
        nodes.delete(best.sadNid);
        inc.delete(best.sadNid);

        arcs.set(lowId, {
          arcId: lowId,
          lo: loEnd,
          hi: hiEnd,
          pointsH: mergedH,
          pointsM: mergedM,
          pointsV: mergedV,
          totalMass: lowerA.totalMass + sadNd.ownMass + upperA.totalMass,
          touchesBoundary: mergedBnd,
        });
        inc.get(loEnd).add(lowId);
        inc.get(hiEnd).add(lowId);
      }
    }
  }

  for (const [nid, aids] of inc.entries()) {
    if (aids.size === 1) {
      const aid = aids.values().next().value;
      const st = leafStats(nid, aid);
      const a = arcs.get(aid);
      const leafNd = nodes.get(nid);
      const sadNd = nodes.get(st.sadNid);
      const effA = st.dh > 1e-12 ? st.rawVol / st.dh : st.area;
      records.push({
        sign: st.sign,
        birth: leafNd.height,
        death: sadNd.height,
        dh: st.dh,
        rawArea: st.area,
        excessVolume: st.rawVol,
        boundedVolume: st.scoreVol,
        effectiveArea: effA,
        touchesBoundary: leafNd.touchesBoundary || a.touchesBoundary,
        pruned: false,
        extremumVertex: leafNd.verts.length ? leafNd.verts[0] : -1,
        origArcId: aid,
      });
    }
  }

  const sortedNids = Array.from(nodes.keys()).sort((a, b) => a - b);
  const nmap = new Map();
  sortedNids.forEach((old, i) => nmap.set(old, i));
  const upD = new Int32Array(sortedNids.length);
  const dnD = new Int32Array(sortedNids.length);
  const newArcs = [];
  let aidCounter = 0;
  for (const a of arcs.values()) {
    const lo = nmap.get(a.lo);
    const hi = nmap.get(a.hi);
    upD[lo]++;
    dnD[hi]++;
    newArcs.push({
      arcId: aidCounter++,
      lo,
      hi,
      pointsH: Float64Array.from(a.pointsH),
      pointsM: Float64Array.from(a.pointsM),
      pointsV: Int32Array.from(a.pointsV),
      totalMass: a.totalMass,
      touchesBoundary: a.touchesBoundary,
      ownedVerts: [],
    });
  }
  const newNodes = sortedNids.map((old, i) => {
    const nd = nodes.get(old);
    const u = upD[i];
    const d = dnD[i];
    const kind = d === 0 && u > 0 ? "min" : u === 0 && d > 0 ? "max" : "saddle";
    return {
      nodeId: i,
      height: nd.height,
      ownMass: nd.ownMass,
      touchesBoundary: nd.touchesBoundary,
      kind,
      verts: nd.verts.slice(),
    };
  });

  const outRg = makeReebHelpers({
    nodes: newNodes,
    arcs: newArcs,
    totalArea: rg.totalArea,
    orientation: rg.orientation,
    adjacencyKind: rg.adjacencyKind,
    weightMode: rg.weightMode,
    coarseningErrorBound: errBound,
    nVertices: rg.nVertices,
  });
  buildVertexPreimageIndex(outRg, rg.nVertices);
  return { reeb: outRg, features: records };
}

export function extractReebVortexFeatures(rg, { capScale = null } = {}) {
  const { features } = coarsenMeasuredReeb(rg, {
    minExcessVolume: Infinity,
    maxArcs: 1,
    capScale,
  });
  return features;
}

// ---------------------------------------------------------------------------
// 4. MeasureNetwork & Exact Bauer-Ge-Wang Band-Span Metric
// ---------------------------------------------------------------------------

class MinHeap {
  constructor() {
    this.k = [];
    this.v = [];
  }
  get size() {
    return this.k.length;
  }
  push(key, val) {
    let i = this.k.length;
    this.k.push(key);
    this.v.push(val);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.k[p] <= key) break;
      this.k[i] = this.k[p];
      this.v[i] = this.v[p];
      i = p;
    }
    this.k[i] = key;
    this.v[i] = val;
  }
  pop() {
    const topK = this.k[0];
    const topV = this.v[0];
    const lastK = this.k.pop();
    const lastV = this.v.pop();
    const n = this.k.length;
    if (n > 0) {
      let i = 0;
      while (true) {
        const l = (i << 1) + 1;
        const r = l + 1;
        let s = i;
        if (l < n && this.k[l] < lastK) s = l;
        if (r < n && this.k[r] < (s === i ? lastK : this.k[s])) s = r;
        if (s === i) break;
        this.k[i] = this.k[s];
        this.v[i] = this.v[s];
        i = s;
      }
      this.k[i] = lastK;
      this.v[i] = lastV;
    }
    return [topK, topV];
  }
}

export function computeExactBandSpanMatrix(heights, edges) {
  const k = heights.length;
  const adj = Array.from({ length: k }, () => []);
  for (let i = 0; i < edges.length; i++) {
    const [u, v] = edges[i];
    adj[u].push(v);
    adj[v].push(u);
  }

  const W = new Float64Array(k * k).fill(Infinity);
  const Bminus = new Float64Array(k * k).fill(Infinity);
  const Bplus = new Float64Array(k * k).fill(-Infinity);

  const dist = new Float64Array(k);
  const heap = new MinHeap();

  // Sublevel minimax B_minus
  for (let s = 0; s < k; s++) {
    dist.fill(Infinity);
    dist[s] = heights[s];
    heap.push(heights[s], s);
    while (heap.size > 0) {
      const [d, u] = heap.pop();
      if (d > dist[u]) continue;
      const nbs = adj[u];
      for (let i = 0; i < nbs.length; i++) {
        const v = nbs[i];
        const nd = d >= heights[v] ? d : heights[v];
        if (nd < dist[v]) {
          dist[v] = nd;
          heap.push(nd, v);
        }
      }
    }
    Bminus.set(dist, s * k);
  }

  // Superlevel maximin B_plus
  for (let s = 0; s < k; s++) {
    dist.fill(Infinity);
    dist[s] = -heights[s];
    heap.push(-heights[s], s);
    while (heap.size > 0) {
      const [d, u] = heap.pop();
      if (d > dist[u]) continue;
      const nbs = adj[u];
      for (let i = 0; i < nbs.length; i++) {
        const v = nbs[i];
        const hv = -heights[v];
        const nd = d >= hv ? d : hv;
        if (nd < dist[v]) {
          dist[v] = nd;
          heap.push(nd, v);
        }
      }
    }
    const off = s * k;
    for (let j = 0; j < k; j++) Bplus[off + j] = -dist[j];
  }

  if (edges.length === k - 1) {
    for (let i = 0; i < k * k; i++) W[i] = Bminus[i] - Bplus[i];
  } else {
    // Cyclic graph (e.g. torus Reeb graph): exact band-span over unique min-levels m
    const uniqH = Array.from(new Set(heights)).sort((a, b) => a - b);
    const allowed = new Uint8Array(k);
    for (const m of uniqH) {
      for (let i = 0; i < k; i++) allowed[i] = heights[i] >= m - 1e-15 ? 1 : 0;
      for (let s = 0; s < k; s++) {
        if (!allowed[s]) continue;
        dist.fill(Infinity);
        dist[s] = heights[s];
        heap.push(heights[s], s);
        while (heap.size > 0) {
          const [d, u] = heap.pop();
          if (d > dist[u]) continue;
          const nbs = adj[u];
          for (let i = 0; i < nbs.length; i++) {
            const v = nbs[i];
            if (!allowed[v]) continue;
            const nd = d >= heights[v] ? d : heights[v];
            if (nd < dist[v]) {
              dist[v] = nd;
              heap.push(nd, v);
            }
          }
        }
        const off = s * k;
        for (let j = 0; j < k; j++) {
          const span = dist[j] - m;
          if (span < W[off + j]) W[off + j] = span;
        }
      }
    }
  }

  for (let i = 0; i < k; i++) {
    W[i * k + i] = 0.0;
    for (let j = i + 1; j < k; j++) {
      const avgW = 0.5 * (W[i * k + j] + W[j * k + i]);
      W[i * k + j] = avgW;
      W[j * k + i] = avgW;
      const avgBm = 0.5 * (Bminus[i * k + j] + Bminus[j * k + i]);
      Bminus[i * k + j] = avgBm;
      Bminus[j * k + i] = avgBm;
      const avgBp = 0.5 * (Bplus[i * k + j] + Bplus[j * k + i]);
      Bplus[i * k + j] = avgBp;
      Bplus[j * k + i] = avgBp;
    }
  }
  return { W, Bminus, Bplus, k };
}

export function reebToMeasureNetwork(rg, { arcBins = 4 } = {}) {
  const nCrit = rg.nodes.length;
  const deg = rg.computeDegrees();
  const leafArcMap = new Map();
  for (const a of rg.arcs) {
    if (deg[a.lo] === 1) leafArcMap.set(a.lo, a.arcId);
    if (deg[a.hi] === 1) leafArcMap.set(a.hi, a.arcId);
  }

  const nodeH = rg.nodes.map((nd) => nd.height);
  const nodeM = rg.nodes.map((nd) => nd.ownMass);
  const nodeB = rg.nodes.map((nd) => nd.touchesBoundary);
  const nodeArc = rg.nodes.map((nd) => (leafArcMap.has(nd.nodeId) ? leafArcMap.get(nd.nodeId) : -1));
  const edges = [];

  for (const arc of rg.arcs) {
    const lo = arc.lo;
    const hi = arc.hi;
    const hLo = rg.nodes[lo].height;
    const hHi = rg.nodes[hi].height;
    if (arc.pointsH.length === 0 || arcBins <= 0 || hHi <= hLo) {
      if (arc.pointsH.length > 0) {
        let mSum = 0, hWeighted = 0;
        for (let i = 0; i < arc.pointsH.length; i++) {
          mSum += arc.pointsM[i];
          hWeighted += arc.pointsH[i] * arc.pointsM[i];
        }
        const mid = nodeH.length;
        nodeH.push(mSum > 0 ? hWeighted / mSum : 0.5 * (hLo + hHi));
        nodeM.push(mSum);
        nodeB.push(arc.touchesBoundary);
        nodeArc.push(arc.arcId);
        edges.push([lo, mid], [mid, hi]);
      } else {
        edges.push([lo, hi]);
      }
      continue;
    }

    const mKnots = arcBins;
    const knots = linspace(hLo, hHi, mKnots + 2, true);
    const knotMass = new Float64Array(mKnots + 2);
    const invSpan = (mKnots + 1) / (hHi - hLo);
    for (let i = 0; i < arc.pointsH.length; i++) {
      let pos = (arc.pointsH[i] - hLo) * invSpan;
      if (pos < 0) pos = 0;
      else if (pos > mKnots + 1) pos = mKnots + 1;
      const idxLo = Math.min(Math.floor(pos), mKnots);
      const frac = pos - idxLo;
      const pm = arc.pointsM[i];
      knotMass[idxLo] += (1.0 - frac) * pm;
      knotMass[idxLo + 1] += frac * pm;
    }

    nodeM[lo] += knotMass[0];
    nodeM[hi] += knotMass[mKnots + 1];
    if (arc.touchesBoundary && knotMass[0] > 0) nodeB[lo] = true;
    if (arc.touchesBoundary && knotMass[mKnots + 1] > 0) nodeB[hi] = true;

    let prev = lo;
    for (let kIdx = 1; kIdx <= mKnots; kIdx++) {
      const km = knotMass[kIdx];
      if (km <= 0) continue;
      const nid = nodeH.length;
      nodeH.push(knots[kIdx]);
      nodeM.push(km);
      nodeB.push(arc.touchesBoundary);
      nodeArc.push(arc.arcId);
      edges.push([prev, nid]);
      prev = nid;
    }
    edges.push([prev, hi]);
  }

  const hFull = Float64Array.from(nodeH);
  const { W: Wfull, k: kFull } = computeExactBandSpanMatrix(hFull, edges);

  const bndIdx = [];
  for (let i = 0; i < kFull; i++) if (nodeB[i]) bndIdx.push(i);
  const hasBoundary = bndIdx.length > 0;
  const bndDistFull = new Float64Array(kFull);
  if (hasBoundary) {
    for (let i = 0; i < kFull; i++) {
      let mn = Infinity;
      const off = i * kFull;
      for (let b = 0; b < bndIdx.length; b++) {
        const v = Wfull[off + bndIdx[b]];
        if (v < mn) mn = v;
      }
      bndDistFull[i] = mn;
    }
  }

  const kept = [];
  for (let i = 0; i < kFull; i++) if (nodeM[i] > 0) kept.push(i);
  const k = kept.length;
  const heights = new Float64Array(k);
  const masses = new Float64Array(k);
  const boundaryDist = new Float64Array(k);
  const arcIndex = new Int32Array(k);
  let mTot = 0;
  for (let i = 0; i < k; i++) {
    const oi = kept[i];
    heights[i] = hFull[oi];
    masses[i] = nodeM[oi];
    boundaryDist[i] = bndDistFull[oi];
    arcIndex[i] = nodeArc[oi];
    mTot += masses[i];
  }
  for (let i = 0; i < k; i++) masses[i] /= mTot;

  const W = new Float64Array(k * k);
  for (let i = 0; i < k; i++) {
    const oi = kept[i] * kFull;
    const dst = i * k;
    for (let j = 0; j < k; j++) W[dst + j] = Wfull[oi + kept[j]];
  }
  let meanH = 0;
  for (let i = 0; i < k; i++) meanH += masses[i] * heights[i];
  const hCentered = new Float64Array(k);
  for (let i = 0; i < k; i++) hCentered[i] = heights[i] - meanH;

  return { k, heights, masses, W, hCentered, boundaryDist, hasBoundary, arcIndex };
}

export function rawGraphToMeasureNetwork(domain, values) {
  const k = domain.nVertices;
  const heights = Float64Array.from(values);
  const { W } = computeExactBandSpanMatrix(heights, domain.edges);
  const masses = Float64Array.from(domain.masses);
  const bndIdx = [];
  for (let i = 0; i < k; i++) if (domain.boundary[i]) bndIdx.push(i);
  const hasBoundary = bndIdx.length > 0;
  const boundaryDist = new Float64Array(k);
  if (hasBoundary) {
    for (let i = 0; i < k; i++) {
      let mn = Infinity;
      const off = i * k;
      for (let b = 0; b < bndIdx.length; b++) {
        const v = W[off + bndIdx[b]];
        if (v < mn) mn = v;
      }
      boundaryDist[i] = mn;
    }
  }
  let meanH = 0;
  for (let i = 0; i < k; i++) meanH += masses[i] * heights[i];
  const hCentered = new Float64Array(k);
  for (let i = 0; i < k; i++) hCentered[i] = heights[i] - meanH;
  return { k, heights, masses, W, hCentered, boundaryDist, hasBoundary, arcIndex: new Int32Array(k).fill(-1) };
}

// ---------------------------------------------------------------------------
// 5. Optimal Transport Distances (Co-Orbit W1, Exact EMD, Convex Fused TLB)
// ---------------------------------------------------------------------------

function sortedSamples(values, weights) {
  const order = Int32Array.from(values, (_, i) => i);
  order.sort((a, b) => values[a] - values[b]);
  return {
    values: Float64Array.from(order, (i) => values[i]),
    weights: Float64Array.from(order, (i) => weights[i]),
  };
}

// Integrate the two empirical quantile functions over their shared intervals.
function transport1d(left, right, p) {
  let i = 0, j = 0;
  let remainingLeft = left.weights[0], remainingRight = right.weights[0];
  let cost = 0;
  while (i < left.values.length && j < right.values.length) {
    const mass = Math.min(remainingLeft, remainingRight);
    const diff = Math.abs(left.values[i] - right.values[j]);
    cost += mass * (p === 1 ? diff : diff * diff);
    remainingLeft -= mass;
    remainingRight -= mass;
    if (remainingLeft === 0) remainingLeft = left.weights[++i];
    if (remainingRight === 0) remainingRight = right.weights[++j];
  }
  return cost;
}

export function wasserstein1d(x, y, wx, wy, p = 1) {
  return transport1d(sortedSamples(x, wx), sortedSamples(y, wy), p);
}

export function coorbitCdf(mn, tauGrid) {
  const k = mn.k;
  const nn = k * k;
  const pairs = new Array(nn);
  let idx = 0;
  for (let i = 0; i < k; i++) {
    const mi = mn.masses[i];
    const off = i * k;
    for (let j = 0; j < k; j++) {
      pairs[idx++] = [mn.W[off + j], mi * mn.masses[j]];
    }
  }
  pairs.sort((a, b) => a[0] - b[0]);
  const wSorted = new Float64Array(nn);
  const cdfVals = new Float64Array(nn);
  let acc = 0;
  for (let i = 0; i < nn; i++) {
    wSorted[i] = pairs[i][0];
    acc += pairs[i][1];
    cdfVals[i] = acc;
  }
  if (nn > 0) cdfVals[nn - 1] = 1.0;

  const out = new Float64Array(tauGrid.length);
  for (let t = 0; t < tauGrid.length; t++) {
    const tv = tauGrid[t];
    let lo = 0, hi = nn;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (wSorted[mid] <= tv) lo = mid + 1;
      else hi = mid;
    }
    out[t] = lo > 0 ? cdfVals[lo - 1] : 0.0;
  }
  return out;
}

export function coorbitW1Distance(m1, m2, { capScale = null } = {}) {
  const n1 = m1.k * m1.k;
  const n2 = m2.k * m2.k;
  const x = new Float64Array(n1);
  const wx = new Float64Array(n1);
  for (let i = 0; i < m1.k; i++) {
    const mi = m1.masses[i];
    const off = i * m1.k;
    for (let j = 0; j < m1.k; j++) {
      const v = m1.W[off + j];
      x[off + j] = capScale === null ? v : capScale * Math.tanh(v / capScale);
      wx[off + j] = mi * m1.masses[j];
    }
  }
  const y = new Float64Array(n2);
  const wy = new Float64Array(n2);
  for (let i = 0; i < m2.k; i++) {
    const mi = m2.masses[i];
    const off = i * m2.k;
    for (let j = 0; j < m2.k; j++) {
      const v = m2.W[off + j];
      y[off + j] = capScale === null ? v : capScale * Math.tanh(v / capScale);
      wy[off + j] = mi * m2.masses[j];
    }
  }
  return wasserstein1d(x, y, wx, wy, 1);
}

/**
 * Exact Transportation Simplex (MODI method with explicit spanning-tree basis)
 * Solves min sum_{i,j} C[i*n + j] * G[i,j] s.t. row sums = p, col sums = q, G >= 0.
 */
export function solveEmdExact(pIn, qIn, C) {
  const m = pIn.length;
  const n = qIn.length;
  if (m === 0 || n === 0) return { obj: 0.0, plan: new Float64Array(0) };
  if (m === 1) {
    let obj = 0;
    const plan = Float64Array.from(qIn);
    for (let j = 0; j < n; j++) obj += qIn[j] * C[j];
    return { obj, plan };
  }
  if (n === 1) {
    let obj = 0;
    const plan = Float64Array.from(pIn);
    for (let i = 0; i < m; i++) obj += pIn[i] * C[i];
    return { obj, plan };
  }

  // Normalize slightly for numerical hygiene
  const p = Float64Array.from(pIn);
  const q = Float64Array.from(qIn);
  let sp = 0, sq = 0;
  for (let i = 0; i < m; i++) sp += p[i];
  for (let j = 0; j < n; j++) sq += q[j];
  for (let i = 0; i < m; i++) p[i] /= sp;
  for (let j = 0; j < n; j++) q[j] /= sq;

  // Build exact spanning-tree initial basic feasible solution (Northwest Corner guarantees m + n - 1 tree edges!)
  const inBasis = new Uint8Array(m * n);
  const flow = new Float64Array(m * n);
  const rowAdj = Array.from({ length: m }, () => []);
  const colAdj = Array.from({ length: n }, () => []);

  function addBasisEdge(i, j, val) {
    inBasis[i * n + j] = 1;
    flow[i * n + j] = val;
    rowAdj[i].push(j);
    colAdj[j].push(i);
  }
  function removeBasisEdge(i, j) {
    inBasis[i * n + j] = 0;
    flow[i * n + j] = 0;
    const ra = rowAdj[i];
    const idx1 = ra.indexOf(j);
    if (idx1 !== -1) ra.splice(idx1, 1);
    const ca = colAdj[j];
    const idx2 = ca.indexOf(i);
    if (idx2 !== -1) ca.splice(idx2, 1);
  }

  let ri = 0, cj = 0;
  let remP = p[0], remQ = q[0];
  while (ri < m && cj < n) {
    if (ri === m - 1 && cj === n - 1) {
      addBasisEdge(ri, cj, Math.max(0, 0.5 * (remP + remQ)));
      break;
    }
    if (cj === n - 1) {
      addBasisEdge(ri, cj, Math.max(0, remP));
      remQ -= remP;
      ri++;
      remP = ri < m ? p[ri] : 0;
    } else if (ri === m - 1) {
      addBasisEdge(ri, cj, Math.max(0, remQ));
      remP -= remQ;
      cj++;
      remQ = cj < n ? q[cj] : 0;
    } else if (remP <= remQ) {
      addBasisEdge(ri, cj, Math.max(0, remP));
      remQ -= remP;
      ri++;
      remP = p[ri];
    } else {
      addBasisEdge(ri, cj, Math.max(0, remQ));
      remP -= remQ;
      cj++;
      remQ = q[cj];
    }
  }

  const u = new Float64Array(m);
  const v = new Float64Array(n);
  const uVis = new Uint8Array(m);
  const vVis = new Uint8Array(n);
  const queue = new Int32Array(m + n);
  const parentNode = new Int32Array(m + n);

  const maxIter = Math.max(600, 12 * (m + n));
  const eps = 1e-11;

  for (let iter = 0; iter < maxIter; iter++) {
    // 1. Compute dual potentials u[i] + v[j] = C[i,j] on basis tree
    uVis.fill(0);
    vVis.fill(0);
    let head = 0, tail = 0;
    u[0] = 0.0;
    uVis[0] = 1;
    queue[tail++] = 0; // row node i encoded as i, col node j encoded as m + j
    while (head < tail) {
      const node = queue[head++];
      if (node < m) {
        const i = node;
        const ra = rowAdj[i];
        for (let t = 0; t < ra.length; t++) {
          const j = ra[t];
          if (!vVis[j]) {
            vVis[j] = 1;
            v[j] = C[i * n + j] - u[i];
            queue[tail++] = m + j;
          }
        }
      } else {
        const j = node - m;
        const ca = colAdj[j];
        for (let t = 0; t < ca.length; t++) {
          const i = ca[t];
          if (!uVis[i]) {
            uVis[i] = 1;
            u[i] = C[i * n + j] - v[j];
            queue[tail++] = i;
          }
        }
      }
    }

    // 2. Find most negative reduced cost (Bland's tie-break: first strictly better)
    let bestRC = -eps;
    let enterI = -1, enterJ = -1;
    for (let i = 0; i < m; i++) {
      const ui = u[i];
      const off = i * n;
      for (let j = 0; j < n; j++) {
        if (inBasis[off + j]) continue;
        const rc = C[off + j] - ui - v[j];
        if (rc < bestRC) {
          bestRC = rc;
          enterI = i;
          enterJ = j;
        }
      }
    }
    if (enterI === -1) break; // Optimal!

    // 3. Find unique path in basis tree between row enterI and col (m + enterJ)
    parentNode.fill(-1);
    head = 0; tail = 0;
    const target = m + enterJ;
    parentNode[enterI] = enterI;
    queue[tail++] = enterI;
    let found = false;
    while (head < tail && !found) {
      const node = queue[head++];
      if (node < m) {
        const ra = rowAdj[node];
        for (let t = 0; t < ra.length; t++) {
          const nxt = m + ra[t];
          if (parentNode[nxt] === -1) {
            parentNode[nxt] = node;
            if (nxt === target) { found = true; break; }
            queue[tail++] = nxt;
          }
        }
      } else {
        const ca = colAdj[node - m];
        for (let t = 0; t < ca.length; t++) {
          const nxt = ca[t];
          if (parentNode[nxt] === -1) {
            parentNode[nxt] = node;
            queue[tail++] = nxt;
          }
        }
      }
    }
    if (!found) break;

    // Reconstruct cycle edges: entering edge (enterI, enterJ) is +, then alternating -, +, -, ...
    const pathNodes = [];
    let cur = target;
    while (cur !== enterI) {
      pathNodes.push(cur);
      cur = parentNode[cur];
    }
    pathNodes.push(enterI);
    // pathNodes goes from (m+enterJ) -> ... -> enterI. Edges along path alternate -, +, -, ...
    // Let's trace from enterI -> ... -> (m+enterJ):
    pathNodes.reverse();
    let theta = Infinity;
    let leaveIdx = -1;
    const cycleEdges = [];
    for (let e = 0; e < pathNodes.length - 1; e++) {
      const a = pathNodes[e];
      const b = pathNodes[e + 1];
      const ei = a < m ? a : b;
      const ej = a < m ? b - m : a - m;
      const sign = e % 2 === 0 ? -1 : 1; // e=0 is adjacent to enterI (+), so it must decrease (-)
      cycleEdges.push([ei, ej, sign]);
      if (sign === -1) {
        const fl = flow[ei * n + ej];
        if (fl < theta) {
          theta = fl;
          leaveIdx = e;
        }
      }
    }

    // Pivot: add entering edge, adjust cycle flows, remove leaving edge
    addBasisEdge(enterI, enterJ, theta);
    for (let e = 0; e < cycleEdges.length; e++) {
      const [ei, ej, sign] = cycleEdges[e];
      flow[ei * n + ej] = Math.max(0.0, flow[ei * n + ej] + sign * theta);
    }
    const [li, lj] = cycleEdges[leaveIdx];
    removeBasisEdge(li, lj);
  }

  let obj = 0.0;
  for (let idx = 0; idx < m * n; idx++) {
    if (flow[idx] > 0) obj += flow[idx] * C[idx];
  }
  return { obj, plan: flow };
}

export function mpcotTlbDistance(
  m1,
  m2,
  { alpha = 0.25, useBoundary = true, capScale = null, p = 2 } = {}
) {
  const tr = (x) => (capScale === null ? x : capScale * Math.tanh(x / capScale));
  const k1 = m1.k, k2 = m2.k;
  const C1 = new Float64Array(k1 * k1);
  for (let i = 0; i < k1 * k1; i++) C1[i] = tr(m1.W[i]);
  const C2 = new Float64Array(k2 * k2);
  for (let i = 0; i < k2 * k2; i++) C2[i] = tr(m2.W[i]);

  const rows1 = Array.from({ length: k1 }, (_, i) =>
    sortedSamples(C1.subarray(i * k1, (i + 1) * k1), m1.masses));
  const rows2 = Array.from({ length: k2 }, (_, j) =>
    sortedSamples(C2.subarray(j * k2, (j + 1) * k2), m2.masses));

  const includeBnd = useBoundary && (m1.hasBoundary || m2.hasBoundary);
  const totalCost = new Float64Array(k1 * k2);

  for (let i = 0; i < k1; i++) {
    const h1 = tr(m1.hCentered[i]);
    const b1 = includeBnd ? tr(m1.boundaryDist[i]) : 0;
    for (let j = 0; j < k2; j++) {
      const sCost = transport1d(rows1[i], rows2[j], p);
      let fCost = 0.0;
      if (alpha > 0) {
        const dh = h1 - tr(m2.hCentered[j]);
        const db = includeBnd ? b1 - tr(m2.boundaryDist[j]) : 0;
        const mSq = includeBnd ? 0.5 * (dh * dh + db * db) : dh * dh;
        fCost = p === 2 ? mSq : Math.sqrt(Math.max(0, mSq));
      }
      totalCost[i * k2 + j] = (1.0 - alpha) * sCost + alpha * fCost;
    }
  }

  const { obj } = solveEmdExact(m1.masses, m2.masses, totalCost);
  return p === 2 ? 0.5 * Math.sqrt(Math.max(0.0, obj)) : 0.5 * Math.max(0.0, obj);
}

export function barrierImage(mn, { res = 24, maxDh = null, maxEb = null, sigma = null } = {}) {
  const k = mn.k;
  let mdh = maxDh ?? 0;
  let meb = maxEb ?? 0;
  if (maxDh === null || maxEb === null) {
    for (let i = 0; i < k; i++) {
      const hi = mn.heights[i];
      const off = i * k;
      for (let j = 0; j < k; j++) {
        const dh = Math.abs(hi - mn.heights[j]);
        const eb = Math.max(0.0, mn.W[off + j] - dh);
        if (maxDh === null && dh > mdh) mdh = dh;
        if (maxEb === null && eb > meb) meb = eb;
      }
    }
  }
  mdh = Math.max(mdh, 1e-6);
  meb = Math.max(meb, 1e-6);

  const gx = linspace(0, mdh, res, true);
  const gy = linspace(0, meb, res, true);
  const sx = sigma ?? mdh / (res * 0.6);
  const sy = sigma ?? meb / (res * 0.6);
  const inv2sx2 = 0.5 / (sx * sx);
  const inv2sy2 = 0.5 / (sy * sy);

  // img[ix * res + iy] matching Python barrier_image(mn)[ix, iy]
  const img = new Float64Array(res * res);
  const kx = new Float64Array(res);
  const ky = new Float64Array(res);

  for (let i = 0; i < k; i++) {
    const hi = mn.heights[i];
    const mi = mn.masses[i];
    const off = i * k;
    for (let j = 0; j < k; j++) {
      const p = mi * mn.masses[j];
      const dh = Math.abs(hi - mn.heights[j]);
      const eb = Math.max(0.0, mn.W[off + j] - dh);
      for (let a = 0; a < res; a++) {
        const d1 = dh - gx[a];
        kx[a] = Math.exp(-d1 * d1 * inv2sx2);
        const d2 = eb - gy[a];
        ky[a] = Math.exp(-d2 * d2 * inv2sy2);
      }
      for (let a = 0; a < res; a++) {
        const kp = p * kx[a];
        const rowOff = a * res;
        for (let b = 0; b < res; b++) {
          img[rowOff + b] += kp * ky[b];
        }
      }
    }
  }
  return { img, res, maxDh: mdh, maxEb: meb };
}

// ---------------------------------------------------------------------------
// 6. Ordinary H0 Persistence & Exact Bottleneck Distance (for PH vs MPCOT)
// ---------------------------------------------------------------------------

export function computeH0Persistence(domain, values, { superlevel = false } = {}) {
  const n = domain.nVertices;
  const f = new Float64Array(n);
  for (let i = 0; i < n; i++) f[i] = superlevel ? -values[i] : values[i];

  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => {
    const d = f[a] - f[b];
    return d !== 0 ? d : a - b;
  });

  const adj = Array.from({ length: n }, () => []);
  for (let i = 0; i < domain.edges.length; i++) {
    const [u, v] = domain.edges[i];
    adj[u].push(v);
    adj[v].push(u);
  }

  const parent = new Int32Array(n);
  const birthVal = new Float64Array(n);
  const birthRank = new Int32Array(n);
  const active = new Uint8Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;

  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };

  const pairs = [];
  for (let r = 0; r < n; r++) {
    const v = order[r];
    active[v] = 1;
    birthVal[v] = f[v];
    birthRank[v] = r;

    const nbs = adj[v];
    const compRoots = [];
    for (let i = 0; i < nbs.length; i++) {
      const nb = nbs[i];
      if (!active[nb]) continue;
      const root = find(nb);
      if (compRoots.indexOf(root) === -1) compRoots.push(root);
    }
    if (compRoots.length === 0) continue;

    // Elder rule: lowest birthRank survives
    let oldest = compRoots[0];
    for (let i = 1; i < compRoots.length; i++) {
      if (birthRank[compRoots[i]] < birthRank[oldest]) oldest = compRoots[i];
    }
    parent[v] = oldest;
    for (let i = 0; i < compRoots.length; i++) {
      const rOther = compRoots[i];
      if (rOther === oldest) continue;
      const b = birthVal[rOther];
      const d = f[v];
      if (d > b) {
        pairs.push({ birth: superlevel ? -b : b, death: superlevel ? -d : d, pers: d - b });
      }
      parent[rOther] = oldest;
    }
  }

  const globalMin = f[order[0]];
  const globalMax = f[order[n - 1]];
  return {
    pairs,
    essentialBirth: superlevel ? -globalMin : globalMin,
    essentialEnd: superlevel ? -globalMax : globalMax,
  };
}

function canMatchBottleneck(p1, p2, eps) {
  const n1 = p1.length;
  const n2 = p2.length;
  const N = n1 + n2;
  // Left nodes: 0..n1-1 (real p1), n1..n1+n2-1 (diag copies for p2)
  // Right nodes: 0..n2-1 (real p2), n2..n1+n2-1 (diag copies for p1)
  const adj = Array.from({ length: N }, () => []);
  for (let i = 0; i < n1; i++) {
    const [b1, d1] = p1[i];
    if (0.5 * Math.abs(d1 - b1) <= eps + 1e-12) {
      adj[i].push(n2 + i);
    }
    for (let j = 0; j < n2; j++) {
      const [b2, d2] = p2[j];
      if (Math.max(Math.abs(b1 - b2), Math.abs(d1 - d2)) <= eps + 1e-12) {
        adj[i].push(j);
      }
    }
  }
  for (let j = 0; j < n2; j++) {
    const [b2, d2] = p2[j];
    if (0.5 * Math.abs(d2 - b2) <= eps + 1e-12) {
      adj[n1 + j].push(j);
    }
    // Diagonal-to-diagonal edges have cost 0
    for (let i = 0; i < n1; i++) adj[n1 + j].push(n2 + i);
  }

  // Hopcroft-Karp
  const pairU = new Int32Array(N).fill(-1);
  const pairV = new Int32Array(N).fill(-1);
  const dist = new Int32Array(N);
  const q = new Int32Array(N);

  function bfs() {
    let head = 0, tail = 0;
    let foundFree = false;
    for (let u = 0; u < N; u++) {
      if (pairU[u] === -1) {
        dist[u] = 0;
        q[tail++] = u;
      } else {
        dist[u] = -1;
      }
    }
    while (head < tail) {
      const u = q[head++];
      const nbs = adj[u];
      for (let i = 0; i < nbs.length; i++) {
        const v = nbs[i];
        const pu = pairV[v];
        if (pu === -1) {
          foundFree = true;
        } else if (dist[pu] === -1) {
          dist[pu] = dist[u] + 1;
          q[tail++] = pu;
        }
      }
    }
    return foundFree;
  }

  function dfs(u) {
    const nbs = adj[u];
    for (let i = 0; i < nbs.length; i++) {
      const v = nbs[i];
      const pu = pairV[v];
      if (pu === -1 || (dist[pu] === dist[u] + 1 && dfs(pu))) {
        pairU[u] = v;
        pairV[v] = u;
        return true;
      }
    }
    dist[u] = -1;
    return false;
  }

  let matched = 0;
  while (bfs()) {
    for (let u = 0; u < N; u++) {
      if (pairU[u] === -1 && dfs(u)) matched++;
    }
  }
  return matched === N;
}

export function persistenceBottleneckDistance(pairs1, pairs2) {
  const p1 = pairs1.map((x) => [x.birth, x.death]);
  const p2 = pairs2.map((x) => [x.birth, x.death]);
  if (p1.length === 0 && p2.length === 0) return 0.0;

  const cands = [0.0];
  for (const [b, d] of p1) cands.push(0.5 * Math.abs(d - b));
  for (const [b, d] of p2) cands.push(0.5 * Math.abs(d - b));
  for (const [b1, d1] of p1) {
    for (const [b2, d2] of p2) {
      cands.push(Math.max(Math.abs(b1 - b2), Math.abs(d1 - d2)));
    }
  }
  cands.sort((a, b) => a - b);
  const uniq = [cands[0]];
  for (let i = 1; i < cands.length; i++) {
    if (cands[i] - uniq[uniq.length - 1] > 1e-12) uniq.push(cands[i]);
  }
  let lo = 0, hi = uniq.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (canMatchBottleneck(p1, p2, uniq[mid])) hi = mid;
    else lo = mid + 1;
  }
  return uniq[lo];
}

export function extendedH0PhBottleneck(domain, f1, f2) {
  const sub1 = computeH0Persistence(domain, f1, { superlevel: false });
  const sub2 = computeH0Persistence(domain, f2, { superlevel: false });
  const sup1 = computeH0Persistence(domain, f1, { superlevel: true });
  const sup2 = computeH0Persistence(domain, f2, { superlevel: true });
  const dSub = persistenceBottleneckDistance(sub1.pairs, sub2.pairs);
  const dSup = persistenceBottleneckDistance(sup1.pairs, sup2.pairs);
  const dExt = Math.max(
    Math.abs(sub1.essentialBirth - sub2.essentialBirth),
    Math.abs(sub1.essentialEnd - sub2.essentialEnd)
  );
  return {
    finiteSubBottleneck: dSub,
    extendedBottleneck: Math.max(dSub, dSup, dExt),
    sub1,
    sub2,
  };
}

// ---------------------------------------------------------------------------
// 7. Exact Marching Squares Level-Set Contours (Tagged by Reeb Arc!)
// ---------------------------------------------------------------------------

export function extractLevelContours(domain, values, level, vertexToArc = null) {
  const { ny, nx, x, y, periodicX, periodicY } = domain;
  const segments = [];
  const nyMax = ny - 1;
  const nxMax = nx - 1;

  for (let j = 0; j < nyMax; j++) {
    const y0 = y[j], y1 = y[j + 1];
    const row0 = j * nx, row1 = (j + 1) * nx;
    for (let i = 0; i < nxMax; i++) {
      const x0 = x[i], x1 = x[i + 1];
      const i00 = row0 + i, i10 = row0 + i + 1;
      const i01 = row1 + i, i11 = row1 + i + 1;
      const v00 = values[i00] - level;
      const v10 = values[i10] - level;
      const v11 = values[i11] - level;
      const v01 = values[i01] - level;

      // Exact PL-main / PL-anti triangle interpolation so contours match PL Reeb topology!
      const tris =
        domain.adjacencyKind === "pl-anti"
          ? [
              [x0, y0, v00, i00, x1, y0, v10, i10, x0, y1, v01, i01],
              [x1, y0, v10, i10, x1, y1, v11, i11, x0, y1, v01, i01],
            ]
          : [
              [x0, y0, v00, i00, x1, y0, v10, i10, x1, y1, v11, i11],
              [x0, y0, v00, i00, x0, y1, v01, i01, x1, y1, v11, i11],
            ];

      for (let t = 0; t < 2; t++) {
        const [ax, ay, av, ai, bx, by, bv, bi, cx, cy, cv, ci] = tris[t];
        const pts = [];
        const addEdge = (px, py, pv, qx, qy, qv) => {
          if ((pv <= 0 && qv > 0) || (pv > 0 && qv <= 0)) {
            const frac = pv / (pv - qv);
            pts.push([px + frac * (qx - px), py + frac * (qy - py)]);
          }
        };
        addEdge(ax, ay, av, bx, by, bv);
        addEdge(bx, by, bv, cx, cy, cv);
        addEdge(cx, cy, cv, ax, ay, av);
        if (pts.length === 2) {
          let arcId = -1;
          if (vertexToArc) {
            // Choose the vertex closest in value to the contour level for accurate arc tagging
            const da = Math.abs(av), db = Math.abs(bv), dc = Math.abs(cv);
            const bestV = da <= db && da <= dc ? ai : db <= dc ? bi : ci;
            arcId = vertexToArc[bestV];
          }
          segments.push({ x1: pts[0][0], y1: pts[0][1], x2: pts[1][0], y2: pts[1][1], arcId });
        }
      }
    }
  }
  return segments;
}

// ---------------------------------------------------------------------------
// 8. Flow-Area Barcode Layout & Density Profile (matches views/measured.py!)
// ---------------------------------------------------------------------------

export function layoutFlowAreaBarcode(rg, { nProfileBins = 28, maxHalfWidth = 0.38 } = {}) {
  const n = rg.nodes.length;
  const deg = rg.computeDegrees();
  const adj = Array.from({ length: n }, () => []);
  for (const a of rg.arcs) {
    adj[a.lo].push(a.hi);
    adj[a.hi].push(a.lo);
  }

  const leaves = [];
  for (const nd of rg.nodes) if (deg[nd.nodeId] <= 1) leaves.push(nd.nodeId);
  leaves.sort((i, j) => {
    const ki = rg.nodes[i].kind === "min" ? 0 : 1;
    const kj = rg.nodes[j].kind === "min" ? 0 : 1;
    if (ki !== kj) return ki - kj;
    const dh = rg.nodes[i].height - rg.nodes[j].height;
    return dh !== 0 ? dh : i - j;
  });

  const xPos = new Float64Array(n);
  const leafSet = new Set(leaves);
  if (leaves.length > 0) {
    leaves.forEach((nid, idx) => { xPos[nid] = idx; });
    const mid = 0.5 * (leaves.length - 1);
    for (let i = 0; i < n; i++) if (!leafSet.has(i)) xPos[i] = mid;
  } else {
    const byH = rg.nodes.slice().sort((a, b) => a.height - b.height);
    byH.forEach((nd, idx) => { xPos[nd.nodeId] = idx % 2; });
  }

  for (let it = 0; it < 40; it++) {
    const nextX = Float64Array.from(xPos);
    for (let i = 0; i < n; i++) {
      if (leafSet.has(i) || adj[i].length === 0) continue;
      let s = 0;
      for (const nb of adj[i]) s += xPos[nb];
      nextX[i] = s / adj[i].length;
    }
    xPos.set(nextX);
  }

  const sortedArcs = rg.arcs.slice().sort((a, b) => {
    const key = (arc) => {
      const loNd = rg.nodes[arc.lo];
      const hiNd = rg.nodes[arc.hi];
      const isMin = deg[arc.lo] === 1 && loNd.kind === "min";
      const isMax = deg[arc.hi] === 1 && hiNd.kind === "max";
      const grp = isMin ? 0 : isMax ? 2 : 1;
      const xc = 0.5 * (xPos[arc.lo] + xPos[arc.hi]);
      return [grp, xc, loNd.height, hiNd.height, arc.arcId];
    };
    const ka = key(a), kb = key(b);
    for (let t = 0; t < 5; t++) if (ka[t] !== kb[t]) return ka[t] - kb[t];
    return 0;
  });

  const arcLane = new Map();
  sortedArcs.forEach((a, lane) => arcLane.set(a.arcId, lane));

  const profiles = new Map();
  const allPosDens = [];
  for (const a of sortedArcs) {
    const h0 = rg.nodes[a.lo].height;
    const h1 = rg.nodes[a.hi].height;
    const span = Math.max(h1 - h0, 1e-9);
    const allH = Array.from(a.pointsH);
    const allM = Array.from(a.pointsM);
    if (deg[a.lo] === 1) {
      allH.push(h0);
      allM.push(rg.nodes[a.lo].ownMass);
    }
    if (deg[a.hi] === 1) {
      allH.push(h1);
      allM.push(rg.nodes[a.hi].ownMass);
    }
    const hs = linspace(h0, h1, nProfileBins, true);
    const dh = span / Math.max(1, nProfileBins - 1);
    const dens = new Float64Array(nProfileBins);
    let area = 0;
    for (let i = 0; i < allM.length; i++) area += allM[i];

    if (allH.length > 0) {
      const bw = Math.max(dh * 1.15, span * 0.09);
      const inv2bw2 = 0.5 / (bw * bw);
      for (let j = 0; j < allH.length; j++) {
        const hj = allH[j];
        const mj = allM[j];
        let colSum = 0;
        const kCol = new Float64Array(nProfileBins);
        for (let i = 0; i < nProfileBins; i++) {
          const d = hs[i] - hj;
          const kv = Math.exp(-d * d * inv2bw2);
          kCol[i] = kv;
          colSum += kv * dh;
        }
        const scale = colSum > 0 ? mj / colSum : 0;
        for (let i = 0; i < nProfileBins; i++) dens[i] += kCol[i] * scale;
      }
    }
    for (let i = 0; i < nProfileBins; i++) if (dens[i] > 0) allPosDens.push(dens[i]);
    profiles.set(a.arcId, { hs, dens, area });
  }

  let refDens = 1.0;
  if (allPosDens.length > 0) {
    allPosDens.sort((a, b) => a - b);
    const idx90 = Math.min(allPosDens.length - 1, Math.floor(0.9 * (allPosDens.length - 1)));
    refDens = Math.max(allPosDens[idx90], 1e-12);
  }

  const ribbons = sortedArcs.map((a, lane) => {
    const loNd = rg.nodes[a.lo];
    const hiNd = rg.nodes[a.hi];
    const { hs, dens, area } = profiles.get(a.arcId);
    const hw = new Float64Array(hs.length);
    for (let i = 0; i < hs.length; i++) {
      const ratio = Math.min(1.2, Math.max(0.0, dens[i] / refDens)) / 1.2;
      const w = maxHalfWidth * Math.sqrt(ratio);
      hw[i] = area >= 0.003 ? Math.max(w, 0.012) : 0.012;
    }
    const isMinLeaf = deg[a.lo] === 1 && loNd.kind === "min";
    const isMaxLeaf = deg[a.hi] === 1 && hiNd.kind === "max";
    const role = isMinLeaf ? "min" : isMaxLeaf ? "max" : "shared";
    return {
      arcId: a.arcId,
      lane,
      lo: a.lo,
      hi: a.hi,
      h0: loNd.height,
      h1: hiNd.height,
      dh: hiNd.height - loNd.height,
      area,
      role,
      loIsLeaf: deg[a.lo] === 1,
      hiIsLeaf: deg[a.hi] === 1,
      loBoundary: loNd.touchesBoundary,
      hiBoundary: hiNd.touchesBoundary,
      touchesBoundary: a.touchesBoundary || loNd.touchesBoundary || hiNd.touchesBoundary,
      hs,
      hw,
      dens,
    };
  });

  const connectors = [];
  for (const nd of rg.nodes) {
    const incLanes = [];
    for (const a of rg.arcs) {
      if (a.lo === nd.nodeId || a.hi === nd.nodeId) incLanes.push(arcLane.get(a.arcId));
    }
    if (incLanes.length >= 2) {
      incLanes.sort((a, b) => a - b);
      connectors.push({
        nodeId: nd.nodeId,
        height: nd.height,
        lanes: incLanes,
        minLane: incLanes[0],
        maxLane: incLanes[incLanes.length - 1],
      });
    }
  }

  let hMin = Infinity, hMax = -Infinity;
  for (const nd of rg.nodes) {
    if (nd.height < hMin) hMin = nd.height;
    if (nd.height > hMax) hMax = nd.height;
  }
  if (!Number.isFinite(hMin)) { hMin = 0; hMax = 1; }
  if (hMax <= hMin) hMax = hMin + 1;

  return { ribbons, connectors, hMin, hMax, refDens, betti1: rg.betti1() };
}

// ---------------------------------------------------------------------------
// 9. Velocity Field from Stream Function psi: (u, v) = (d psi / dy, -d psi / dx)
// ---------------------------------------------------------------------------

export function velocityFromPsi(domain, psi) {
  const { ny, nx, x, y, periodicX, periodicY, periodX, periodY } = domain;
  const u = new Float64Array(ny * nx);
  const v = new Float64Array(ny * nx);
  for (let j = 0; j < ny; j++) {
    const jm = periodicY ? (j - 1 + ny) % ny : Math.max(0, j - 1);
    const jp = periodicY ? (j + 1) % ny : Math.min(ny - 1, j + 1);
    let dy;
    if (periodicY) {
      const dy1 = j === 0 ? y[0] + periodY - y[ny - 1] : y[j] - y[j - 1];
      const dy2 = j === ny - 1 ? y[0] + periodY - y[ny - 1] : y[j + 1] - y[j];
      dy = dy1 + dy2;
    } else {
      dy = y[jp] - y[jm];
    }
    const invDy = dy > 0 ? 1.0 / dy : 0;
    for (let i = 0; i < nx; i++) {
      const im = periodicX ? (i - 1 + nx) % nx : Math.max(0, i - 1);
      const ip = periodicX ? (i + 1) % nx : Math.min(nx - 1, i + 1);
      let dx;
      if (periodicX) {
        const dx1 = i === 0 ? x[0] + periodX - x[nx - 1] : x[i] - x[i - 1];
        const dx2 = i === nx - 1 ? x[0] + periodX - x[nx - 1] : x[i + 1] - x[i];
        dx = dx1 + dx2;
      } else {
        dx = x[ip] - x[im];
      }
      const invDx = dx > 0 ? 1.0 / dx : 0;
      const idx = j * nx + i;
      u[idx] = (psi[jp * nx + i] - psi[jm * nx + i]) * invDy;
      v[idx] = -(psi[j * nx + ip] - psi[j * nx + im]) * invDx;
    }
  }
  return { u, v };
}
