/**
 * Analytical 2D Flow Presets and Interactive Vortex Field Evaluator.
 */

import { createGridDomain, linspace } from "./mpcot-core.js";

export function createPresets() {
  return {
    mixed_spikes: {
      id: "mixed_spikes",
      ny: 37,
      nx: 37,
      xRange: [-3, 3],
      yRange: [-3, 3],
      periodic: false,
      baseType: "rim",
      rimCoeff: 0.04,
      defaultPrune: 0.0,
      suggestedPrune: 0.015,
      vortices: [
        { id: "v1", x: -1.3, y: -0.8, amp: -1.6, sigma: 0.65, label: "Strong CCW" },
        { id: "v2", x: -0.2, y: 1.3, amp: -0.75, sigma: 0.85, label: "Broad CCW" },
        { id: "v3", x: 1.2, y: 0.6, amp: 1.8, sigma: 0.60, label: "Strong CW" },
        { id: "v4", x: 1.3, y: -1.3, amp: 1.0, sigma: 0.45, label: "Secondary CW" },
      ],
      spikes: [
        { id: "s1", x: -2.2, y: 1.9, value: -2.8, mode: "set" },
        { id: "s2", x: 2.2, y: -1.9, value: 3.2, mode: "set" },
      ],
      colorRange: [-2.1, 2.1],
    },

    shallow_deep: {
      id: "shallow_deep",
      ny: 37,
      nx: 37,
      xRange: [-3, 3],
      yRange: [-3, 3],
      periodic: false,
      baseType: "zero",
      rimCoeff: 0.0,
      defaultPrune: 0.0,
      suggestedPrune: 0.01,
      vortices: [
        { id: "v1", x: -1.2, y: -0.5, amp: -0.45, sigma: 0.95, label: "Shallow Broad" },
        { id: "v2", x: 1.5, y: 1.1, amp: -2.0, sigma: 0.28, label: "Deep Narrow" },
        { id: "v3", x: 0.8, y: -1.2, amp: 1.25, sigma: 0.55, label: "CW Eddy" },
      ],
      spikes: [{ id: "s1", x: -1.8, y: 1.8, value: -2.5, mode: "set" }],
      colorRange: [-2.0, 2.0],
    },

    duffing: {
      id: "duffing",
      ny: 35,
      nx: 39,
      xRange: [-2.0, 2.0],
      yRange: [-1.6, 1.6],
      periodic: false,
      baseType: "duffing",
      rimCoeff: 0.0,
      defaultPrune: 0.0,
      suggestedPrune: 0.005,
      vortices: [
        { id: "v1", x: -1.0, y: 0.0, amp: 0.0, sigma: 0.5, label: "Left Well", fixedDuffing: true },
        { id: "v2", x: 1.0, y: 0.0, amp: 0.0, sigma: 0.5, label: "Right Well", fixedDuffing: true },
      ],
      spikes: [],
      colorRange: [0.0, 2.5],
      colormap: "viridis",
    },

    quadrupole: {
      id: "quadrupole",
      ny: 35,
      nx: 35,
      xRange: [-2.5, 2.5],
      yRange: [-2.5, 2.5],
      periodic: false,
      baseType: "zero",
      rimCoeff: 0.0,
      defaultPrune: 0.0,
      suggestedPrune: 0.008,
      vortices: [
        { id: "v1", x: -0.95, y: -0.95, amp: -1.45, sigma: 0.52, label: "CCW 1" },
        { id: "v2", x: 0.95, y: 0.95, amp: -1.45, sigma: 0.52, label: "CCW 2" },
        { id: "v3", x: -0.95, y: 0.95, amp: 1.45, sigma: 0.52, label: "CW 1" },
        { id: "v4", x: 0.95, y: -0.95, amp: 1.45, sigma: 0.52, label: "CW 2" },
      ],
      spikes: [],
      colorRange: [-1.6, 1.6],
    },

    torus: {
      id: "torus",
      ny: 32,
      nx: 32,
      xRange: [0, 2 * Math.PI],
      yRange: [0, 2 * Math.PI],
      periodic: true,
      baseType: "torus_wave",
      rimCoeff: 0.0,
      defaultPrune: 0.0,
      suggestedPrune: 0.01,
      vortices: [],
      spikes: [],
      colorRange: [-1.8, 1.8],
    },
  };
}

export function clonePreset(preset) {
  return {
    ...preset,
    xRange: [...preset.xRange],
    yRange: [...preset.yRange],
    colorRange: preset.colorRange ? [...preset.colorRange] : null,
    vortices: preset.vortices.map((v) => ({ ...v })),
    spikes: preset.spikes.map((s) => ({ ...s })),
  };
}

export function buildDomainForState(state, adjacency = "pl-main") {
  const { ny, nx, xRange, yRange, periodic } = state;
  const x = linspace(xRange[0], xRange[1], nx, !periodic);
  const y = linspace(yRange[0], yRange[1], ny, !periodic);
  return createGridDomain({
    ny,
    nx,
    x,
    y,
    periodicX: periodic,
    periodicY: periodic,
    periodX: periodic ? xRange[1] - xRange[0] : null,
    periodY: periodic ? yRange[1] - yRange[0] : null,
    adjacency,
    weights: "area",
  });
}

export function evaluateField(state, domain) {
  const { ny, nx, x, y, periodicX, periodicY, periodX, periodY } = domain;
  const values = new Float64Array(ny * nx);
  const Lx = periodX ?? 1;
  const Ly = periodY ?? 1;

  for (let j = 0; j < ny; j++) {
    const yv = y[j];
    const rowOff = j * nx;
    for (let i = 0; i < nx; i++) {
      const xv = x[i];
      let val = 0.0;
      if (state.baseType === "rim") {
        val = state.rimCoeff * (xv * xv + yv * yv);
      } else if (state.baseType === "duffing") {
        // Flexible Duffing well using the two handle x-positions if dragged!
        const w1 = state.vortices[0];
        const w2 = state.vortices[1];
        const x1 = w1 ? w1.x : -1.0;
        const y1 = w1 ? w1.y : 0.0;
        const x2 = w2 ? w2.x : 1.0;
        const y2 = w2 ? w2.y : 0.0;
        const cx = 0.5 * (x1 + x2);
        const halfSep = Math.max(0.25, 0.5 * Math.hypot(x2 - x1, y2 - y1));
        const ang = Math.atan2(y2 - y1, x2 - x1);
        const dx = xv - cx;
        const dy = yv - 0.5 * (y1 + y2);
        const xr = (dx * Math.cos(ang) + dy * Math.sin(ang)) / halfSep;
        const yr = -dx * Math.sin(ang) + dy * Math.cos(ang);
        val = 0.25 * (xr * xr - 1.0) ** 2 + 0.5 * yr * yr;
      } else if (state.baseType === "torus_wave") {
        val = Math.cos(xv) + 0.45 * Math.sin(yv) + 0.35 * Math.cos(xv - yv);
      }

      for (let vi = 0; vi < state.vortices.length; vi++) {
        const vt = state.vortices[vi];
        if (vt.fixedDuffing) continue;
        let dx = xv - vt.x;
        let dy = yv - vt.y;
        if (periodicX) {
          dx = ((((dx + 0.5 * Lx) % Lx) + Lx) % Lx) - 0.5 * Lx;
        }
        if (periodicY) {
          dy = ((((dy + 0.5 * Ly) % Ly) + Ly) % Ly) - 0.5 * Ly;
        }
        const r2 = dx * dx + dy * dy;
        val += vt.amp * Math.exp(-r2 / (2.0 * vt.sigma * vt.sigma));
      }
      values[rowOff + i] = val;
    }
  }

  // Apply 1-pixel spikes at nearest grid vertex
  const spikeIndices = [];
  for (const sp of state.spikes) {
    let bestI = 0, bestDx = Infinity;
    for (let i = 0; i < nx; i++) {
      const d = Math.abs(x[i] - sp.x);
      if (d < bestDx) { bestDx = d; bestI = i; }
    }
    let bestJ = 0, bestDy = Infinity;
    for (let j = 0; j < ny; j++) {
      const d = Math.abs(y[j] - sp.y);
      if (d < bestDy) { bestDy = d; bestJ = j; }
    }
    const idx = bestJ * nx + bestI;
    if (sp.mode === "add") values[idx] += sp.value;
    else values[idx] = sp.value;
    spikeIndices.push({ ...sp, i: bestI, j: bestJ, idx, gx: x[bestI], gy: y[bestJ] });
  }

  return { values, spikeIndices };
}

/**
 * 5-Well Same-PD Same-COT Counterexample: H(q, p) = min(10, V(q) + p^2)
 * Wells at heights (0, 2, 3, 1, 4) with configurable 4 saddle heights.
 */
export function buildFiveWellField(saddles, { ny = 27, nx = 81 } = {}) {
  const q = linspace(0.0, 10.0, nx, true);
  // The rectangle contains the full H < 10 disk, including the deepest well.
  const p = linspace(-3.25, 3.25, ny, true);
  const domain = createGridDomain({ ny, nx, x: q, y: p, adjacency: "pl-main", weights: "uniform" });
  const ctrlV = [10.0, 0.0, saddles[0], 2.0, saddles[1], 3.0, saddles[2], 1.0, saddles[3], 4.0, 10.0];
  const H = new Float64Array(ny * nx);
  for (let j = 0; j < ny; j++) {
    const p2 = p[j] * p[j];
    const rowOff = j * nx;
    for (let i = 0; i < nx; i++) {
      const qi = q[i];
      const seg = Math.min(9, Math.max(0, Math.floor(qi)));
      const t = qi - seg;
      const vq = ctrlV[seg] * (1.0 - t) + ctrlV[seg + 1] * t;
      H[rowOff + i] = Math.min(10.0, vq + p2);
    }
  }
  return { domain, H };
}

// Cut the outer boundary band of H(q,p) = V(q) + p². The highest saddle
// separates two adjacent blocks of wells. All inner lobes have the same
// rotation, so their two words are unordered at each simple saddle.
export function fiveWellBoundaryWord(saddles) {
  if (new Set(saddles).size !== saddles.length) return null;
  function interiorWord(heights) {
    if (!heights.length) return "sigma_-";
    const cut = heights.indexOf(Math.max(...heights));
    const children = [interiorWord(heights.slice(0, cut)), interiorWord(heights.slice(cut + 1))];
    return `b--{${children.sort().join(",")}}`;
  }
  return `b_empty(${interiorWord(saddles)},beta_+{})`;
}

export function fiveWellPartitionAtEnergy(saddles, energy) {
  const wells = [0, 2, 3, 1, 4];
  const groups = [];
  let cur = [];
  for (let w = 0; w < 5; w++) {
    if (wells[w] <= energy) {
      cur.push(w + 1);
      if (w < 4 && saddles[w] > energy) {
        groups.push(cur);
        cur = [];
      }
    } else if (cur.length > 0) {
      groups.push(cur);
      cur = [];
    }
  }
  if (cur.length > 0) groups.push(cur);
  const sizes = groups.map((g) => g.length).sort((a, b) => a - b);
  return { groups, sizes, signature: `(${sizes.join(", ")})` };
}
