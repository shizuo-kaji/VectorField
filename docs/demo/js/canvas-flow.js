/**
 * High-DPI Interactive 2D Flow Canvas Renderer.
 * Renders smooth bilinear-interpolated scalar heatmaps, exact PL contour lines,
 * exact Reeb-arc preimage highlights q^-1(e), colored level-set slices psi = h,
 * animated advected flow particles (with periodic torus wrapping), velocity vectors,
 * and draggable vortex / 1-pixel spike handles.
 */

import { extractLevelContours, velocityFromPsi } from "./mpcot-core.js";

// ---------------------------------------------------------------------------
// Scientific Colormaps (RdBu_r, Viridis, Magma)
// ---------------------------------------------------------------------------

const RDBU_STOPS = [
  [0.0, [16, 48, 107]],
  [0.15, [33, 102, 172]],
  [0.32, [103, 169, 207]],
  [0.45, [209, 229, 240]],
  [0.5, [247, 247, 247]],
  [0.55, [253, 219, 199]],
  [0.68, [239, 138, 98]],
  [0.85, [178, 24, 43]],
  [1.0, [103, 0, 31]],
];

const VIRIDIS_STOPS = [
  [0.0, [68, 1, 84]],
  [0.25, [59, 82, 139]],
  [0.5, [33, 145, 140]],
  [0.75, [94, 201, 98]],
  [1.0, [253, 231, 37]],
];

const MAGMA_STOPS = [
  [0.0, [4, 3, 15]],
  [0.22, [45, 17, 95]],
  [0.45, [114, 31, 129]],
  [0.68, [183, 55, 121]],
  [0.86, [241, 115, 93]],
  [1.0, [252, 253, 191]],
];

export function sampleColormap(name, tRaw) {
  const t = tRaw < 0 ? 0 : tRaw > 1 ? 1 : tRaw;
  const stops = name === "viridis" ? VIRIDIS_STOPS : name === "magma" ? MAGMA_STOPS : RDBU_STOPS;
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / (t1 - t0);
      return [
        Math.round(c0[0] + f * (c1[0] - c0[0])),
        Math.round(c0[1] + f * (c1[1] - c0[1])),
        Math.round(c0[2] + f * (c1[2] - c0[2])),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

export const ROLE_COLORS = {
  min: "#2563eb",    // CCW blue
  max: "#dc2626",    // CW red
  shared: "#7c3aed", // Shared violet
};

// ---------------------------------------------------------------------------
// Interactive 2D Flow Canvas Controller
// ---------------------------------------------------------------------------

export class FlowCanvas {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.showAxes = options.showAxes ?? true;
    this.padding =
      options.padding ??
      (this.showAxes
        ? { left: 54, right: 16, top: 14, bottom: 34 }
        : { left: 2, right: 2, top: 2, bottom: 2 });
    this.colormap = options.colormap ?? "rdbu";
    this.showParticles = options.showParticles ?? true;
    this.showQuiver = options.showQuiver ?? false;
    this.axisLabels = options.axisLabels ?? ["x", "y"];

    this.domain = null;
    this.values = null;
    this.contourValues = null; // Optional secondary scalar (e.g., psi contours over omega heatmap)
    this.u = null;
    this.v = null;
    this.reeb = null;
    this.arcRoleMap = new Map();
    this.vMin = -1;
    this.vMax = 1;
    this.vortices = [];
    this.spikes = [];
    this.highlightArcId = null;
    this.sliceLevel = null;
    this.extraContourLevel = null; // e.g., E = 7.5 red contour in 5-well lab
    this.extraContourColor = "#ef4444";

    this.bgCanvas = document.createElement("canvas");
    this.bgDirty = true;

    this.particles = [];
    this.animId = null;
    this.running = false;
    this.lastFrameTime = 0;
  }

  getPlotRect() {
    const dpr = window.devicePixelRatio || 1;
    const w = this.canvas.width / dpr;
    const h = this.canvas.height / dpr;
    const p = this.padding;
    return {
      x: p.left,
      y: p.top,
      w: Math.max(20, w - p.left - p.right),
      h: Math.max(20, h - p.top - p.bottom),
      fullW: w,
      fullH: h,
      dpr,
    };
  }

  resizeToDisplaySize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    const dpr = window.devicePixelRatio || 1;
    const tw = Math.round(rect.width * dpr);
    const th = Math.round(rect.height * dpr);
    if (this.canvas.width !== tw || this.canvas.height !== th) {
      this.canvas.width = tw;
      this.canvas.height = th;
      this.bgDirty = true;
      return true;
    }
    return false;
  }

  setField({
    domain,
    values,
    contourValues = null,
    u = null,
    v = null,
    reeb = null,
    colorRange = null,
    colormap = null,
    vortices = [],
    spikes = [],
    extraContourLevel = null,
  }) {
    const domainChanged = !this.domain || this.domain.nx !== domain.nx || this.domain.ny !== domain.ny;
    this.domain = domain;
    this.values = values;
    this.contourValues = contourValues;
    this.reeb = reeb;
    if (colormap) this.colormap = colormap;
    this.vortices = vortices;
    this.spikes = spikes;
    this.extraContourLevel = extraContourLevel;

    // Role lookup for arc coloring
    this.arcRoleMap.clear();
    if (reeb) {
      const deg = reeb.computeDegrees();
      for (const a of reeb.arcs) {
        const loNd = reeb.nodes[a.lo];
        const hiNd = reeb.nodes[a.hi];
        const role =
          deg[a.lo] === 1 && loNd.kind === "min"
            ? "min"
            : deg[a.hi] === 1 && hiNd.kind === "max"
            ? "max"
            : "shared";
        this.arcRoleMap.set(a.arcId, role);
      }
    }

    if (colorRange) {
      this.vMin = colorRange[0];
      this.vMax = colorRange[1];
    } else {
      // Robust percentile-ish range so 1-pixel spikes don't wash out the entire colormap!
      const sorted = Float64Array.from(values).sort();
      const loIdx = Math.floor(sorted.length * 0.015);
      const hiIdx = Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.985));
      let mn = sorted[loIdx];
      let mx = sorted[hiIdx];
      if (mx <= mn + 1e-9) {
        mn = sorted[0];
        mx = sorted[sorted.length - 1];
      }
      if (this.colormap === "rdbu") {
        const absMax = Math.max(Math.abs(mn), Math.abs(mx), 1e-6);
        this.vMin = -absMax;
        this.vMax = absMax;
      } else {
        this.vMin = mn;
        this.vMax = mx > mn ? mx : mn + 1;
      }
    }

    if (u && v) {
      this.u = u;
      this.v = v;
    } else {
      const vel = velocityFromPsi(domain, contourValues ?? values);
      this.u = vel.u;
      this.v = vel.v;
    }

    if (domainChanged || this.particles.length === 0) {
      this.initParticles(190);
    }
    this.bgDirty = true;
    this.render();
  }

  setHighlightArc(arcId) {
    if (this.highlightArcId !== arcId) {
      this.highlightArcId = arcId;
      this.render();
    }
  }

  setSliceLevel(level) {
    if (this.sliceLevel !== level) {
      this.sliceLevel = level;
      this.render();
    }
  }

  setParticlesEnabled(enabled) {
    this.showParticles = enabled;
    if (enabled && !this.running) this.start();
    else if (!enabled && this.running) {
      this.stop();
      this.render();
    }
  }

  domainBounds() {
    const d = this.domain;
    const x0 = d.x[0];
    const x1 = d.periodicX ? d.x[0] + d.periodX : d.x[d.nx - 1];
    const y0 = d.y[0];
    const y1 = d.periodicY ? d.y[0] + d.periodY : d.y[d.ny - 1];
    return { x0, x1, y0, y1 };
  }

  dataToCanvas(x, y, plot) {
    const { x0, x1, y0, y1 } = this.domainBounds();
    const px = plot.x + ((x - x0) / (x1 - x0)) * plot.w;
    const py = plot.y + (1 - (y - y0) / (y1 - y0)) * plot.h;
    return [px, py];
  }

  canvasToData(cx, cy, plot) {
    const { x0, x1, y0, y1 } = this.domainBounds();
    const fx = (cx - plot.x) / plot.w;
    const fy = 1 - (cy - plot.y) / plot.h;
    return {
      x: x0 + fx * (x1 - x0),
      y: y0 + fy * (y1 - y0),
      inPlot: fx >= 0 && fx <= 1 && fy >= 0 && fy <= 1,
    };
  }

  nearestVertex(x, y) {
    const d = this.domain;
    let bi = 0, bdx = Infinity;
    for (let i = 0; i < d.nx; i++) {
      const dd = Math.abs(d.x[i] - x);
      if (dd < bdx) { bdx = dd; bi = i; }
    }
    let bj = 0, bdy = Infinity;
    for (let j = 0; j < d.ny; j++) {
      const dd = Math.abs(d.y[j] - y);
      if (dd < bdy) { bdy = dd; bj = j; }
    }
    return { i: bi, j: bj, idx: bj * d.nx + bi };
  }

  sampleVelocityAt(x, y) {
    const d = this.domain;
    const { x0, x1, y0, y1 } = this.domainBounds();
    let fx = ((x - x0) / (x1 - x0)) * (d.periodicX ? d.nx : d.nx - 1);
    let fy = ((y - y0) / (y1 - y0)) * (d.periodicY ? d.ny : d.ny - 1);
    if (d.periodicX) fx = ((fx % d.nx) + d.nx) % d.nx;
    else fx = Math.max(0, Math.min(d.nx - 1.0001, fx));
    if (d.periodicY) fy = ((fy % d.ny) + d.ny) % d.ny;
    else fy = Math.max(0, Math.min(d.ny - 1.0001, fy));

    const i0 = Math.floor(fx);
    const j0 = Math.floor(fy);
    const i1 = d.periodicX ? (i0 + 1) % d.nx : Math.min(d.nx - 1, i0 + 1);
    const j1 = d.periodicY ? (j0 + 1) % d.ny : Math.min(d.ny - 1, j0 + 1);
    const tx = fx - i0;
    const ty = fy - j0;

    const k00 = j0 * d.nx + i0;
    const k10 = j0 * d.nx + i1;
    const k01 = j1 * d.nx + i0;
    const k11 = j1 * d.nx + i1;

    const uVal =
      (1 - ty) * ((1 - tx) * this.u[k00] + tx * this.u[k10]) +
      ty * ((1 - tx) * this.u[k01] + tx * this.u[k11]);
    const vVal =
      (1 - ty) * ((1 - tx) * this.v[k00] + tx * this.v[k10]) +
      ty * ((1 - tx) * this.v[k01] + tx * this.v[k11]);
    return [uVal, vVal];
  }

  initParticles(count = 190) {
    if (!this.domain) return;
    const { x0, x1, y0, y1 } = this.domainBounds();
    this.particles = [];
    for (let k = 0; k < count; k++) {
      this.particles.push({
        x: x0 + Math.random() * (x1 - x0),
        y: y0 + Math.random() * (y1 - y0),
        px: 0,
        py: 0,
        age: Math.random() * 60,
        maxAge: 35 + Math.random() * 45,
        initialized: false,
      });
    }
  }

  stepParticles(dtSec) {
    if (!this.domain || !this.u) return;
    const d = this.domain;
    const { x0, x1, y0, y1 } = this.domainBounds();
    const Lx = x1 - x0;
    const Ly = y1 - y0;
    // Normalize speed visually so particles glide smoothly regardless of domain scale
    let maxSpd = 1e-6;
    for (let i = 0; i < this.u.length; i++) {
      const s = Math.hypot(this.u[i], this.v[i]);
      if (s > maxSpd) maxSpd = s;
    }
    const speedScale = (0.14 * Math.min(Lx, Ly)) / maxSpd;
    const dt = Math.min(0.05, dtSec) * speedScale;

    for (const pt of this.particles) {
      pt.px = pt.x;
      pt.py = pt.y;
      const [u1, v1] = this.sampleVelocityAt(pt.x, pt.y);
      const [u2, v2] = this.sampleVelocityAt(pt.x + 0.5 * dt * u1, pt.y + 0.5 * dt * v1);
      pt.x += dt * u2;
      pt.y += dt * v2;
      pt.age += 1;
      pt.initialized = true;

      let wrapped = false;
      if (d.periodicX) {
        if (pt.x < x0) { pt.x += Lx; wrapped = true; }
        else if (pt.x >= x1) { pt.x -= Lx; wrapped = true; }
      }
      if (d.periodicY) {
        if (pt.y < y0) { pt.y += Ly; wrapped = true; }
        else if (pt.y >= y1) { pt.y -= Ly; wrapped = true; }
      }
      if (wrapped) pt.initialized = false;

      const outOfBounds = !d.periodicX && (pt.x < x0 || pt.x > x1) || !d.periodicY && (pt.y < y0 || pt.y > y1);
      if (outOfBounds || pt.age > pt.maxAge || Math.hypot(u2, v2) < 0.01 * maxSpd) {
        pt.x = x0 + Math.random() * Lx;
        pt.y = y0 + Math.random() * Ly;
        pt.age = 0;
        pt.initialized = false;
      }
    }
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastFrameTime = performance.now();
    const tick = (now) => {
      if (!this.running) return;
      const dt = (now - this.lastFrameTime) / 1000;
      this.lastFrameTime = now;
      if (this.showParticles && this.domain) {
        this.stepParticles(dt);
        this.render();
      }
      this.animId = requestAnimationFrame(tick);
    };
    this.animId = requestAnimationFrame(tick);
  }

  stop() {
    this.running = false;
    if (this.animId !== null) {
      cancelAnimationFrame(this.animId);
      this.animId = null;
    }
  }

  rebuildBackground(plot) {
    const d = this.domain;
    const pw = Math.max(1, Math.round(plot.w));
    const ph = Math.max(1, Math.round(plot.h));
    this.bgCanvas.width = pw;
    this.bgCanvas.height = ph;
    const bctx = this.bgCanvas.getContext("2d");
    const imgData = bctx.createImageData(pw, ph);
    const data = imgData.data;

    const invRange = 1.0 / Math.max(this.vMax - this.vMin, 1e-9);
    const nxSpan = d.periodicX ? d.nx : d.nx - 1;
    const nySpan = d.periodicY ? d.ny : d.ny - 1;

    for (let py = 0; py < ph; py++) {
      const fy = (1 - py / Math.max(1, ph - 1)) * nySpan;
      const j0 = Math.min(d.ny - 1, Math.floor(fy));
      const j1 = d.periodicY ? (j0 + 1) % d.ny : Math.min(d.ny - 1, j0 + 1);
      const ty = fy - j0;
      const row0 = j0 * d.nx;
      const row1 = j1 * d.nx;
      const pixRow = py * pw * 4;

      for (let px = 0; px < pw; px++) {
        const fx = (px / Math.max(1, pw - 1)) * nxSpan;
        const i0 = Math.min(d.nx - 1, Math.floor(fx));
        const i1 = d.periodicX ? (i0 + 1) % d.nx : Math.min(d.nx - 1, i0 + 1);
        const tx = fx - i0;

        const val =
          (1 - ty) * ((1 - tx) * this.values[row0 + i0] + tx * this.values[row0 + i1]) +
          ty * ((1 - tx) * this.values[row1 + i0] + tx * this.values[row1 + i1]);
        const t = (val - this.vMin) * invRange;
        const [r, g, b] = sampleColormap(this.colormap, t);
        const off = pixRow + px * 4;
        data[off] = r;
        data[off + 1] = g;
        data[off + 2] = b;
        data[off + 3] = 255;
      }
    }
    bctx.putImageData(imgData, 0, 0);

    // Draw crisp background contour lines onto bgCanvas
    const cField = this.contourValues ?? this.values;
    const sorted = Float64Array.from(cField).sort();
    const cMin = sorted[Math.floor(sorted.length * 0.02)];
    const cMax = sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.98))];
    const nLevels = 11;
    const { x0, x1, y0, y1 } = this.domainBounds();
    bctx.save();
    bctx.strokeStyle = this.colormap === "viridis" ? "rgba(255,255,255,0.28)" : "rgba(15,23,42,0.32)";
    bctx.lineWidth = 0.85;
    for (let li = 1; li <= nLevels; li++) {
      const lev = cMin + (li / (nLevels + 1)) * (cMax - cMin);
      const segs = extractLevelContours(d, cField, lev, null);
      bctx.beginPath();
      for (let s = 0; s < segs.length; s++) {
        const sg = segs[s];
        const sx1 = ((sg.x1 - x0) / (x1 - x0)) * pw;
        const sy1 = (1 - (sg.y1 - y0) / (y1 - y0)) * ph;
        const sx2 = ((sg.x2 - x0) / (x1 - x0)) * pw;
        const sy2 = (1 - (sg.y2 - y0) / (y1 - y0)) * ph;
        bctx.moveTo(sx1, sy1);
        bctx.lineTo(sx2, sy2);
      }
      bctx.stroke();
    }
    bctx.restore();
    this.bgDirty = false;
  }

  render() {
    if (!this.domain || !this.values) return;
    this.resizeToDisplaySize();
    const plot = this.getPlotRect();
    if (this.bgDirty) this.rebuildBackground(plot);

    const ctx = this.ctx;
    ctx.save();
    ctx.setTransform(plot.dpr, 0, 0, plot.dpr, 0, 0);
    ctx.clearRect(0, 0, plot.fullW, plot.fullH);

    // 1. Background heatmap + contours
    ctx.drawImage(this.bgCanvas, plot.x, plot.y, plot.w, plot.h);

    // 2. Highlighted Reeb arc preimage region q^-1(e)
    if (this.highlightArcId !== null && this.reeb && this.reeb.vertexToArc) {
      const d = this.domain;
      const v2a = this.reeb.vertexToArc;
      const role = this.arcRoleMap.get(this.highlightArcId) || "shared";
      const hiColor = ROLE_COLORS[role] || "#7c3aed";
      const cellW = plot.w / (d.periodicX ? d.nx : d.nx - 1);
      const cellH = plot.h / (d.periodicY ? d.ny : d.ny - 1);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.x, plot.y, plot.w, plot.h);
      ctx.clip();

      // Subtle dim over non-selected region so preimage pops dramatically!
      ctx.fillStyle = "rgba(15, 23, 42, 0.34)";
      for (let j = 0; j < d.ny; j++) {
        for (let i = 0; i < d.nx; i++) {
          if (v2a[j * d.nx + i] !== this.highlightArcId) {
            const [cx, cy] = this.dataToCanvas(d.x[i], d.y[j], plot);
            ctx.fillRect(cx - 0.52 * cellW, cy - 0.52 * cellH, cellW * 1.04, cellH * 1.04);
          }
        }
      }
      // Luminous highlight tint over exact preimage vertices
      ctx.fillStyle = hiColor + "44";
      ctx.strokeStyle = "#ffffff";
      for (let j = 0; j < d.ny; j++) {
        for (let i = 0; i < d.nx; i++) {
          if (v2a[j * d.nx + i] === this.highlightArcId) {
            const [cx, cy] = this.dataToCanvas(d.x[i], d.y[j], plot);
            ctx.fillRect(cx - 0.52 * cellW, cy - 0.52 * cellH, cellW * 1.04, cellH * 1.04);
          }
        }
      }
      // Draw crisp boundary contours of the selected arc at h_lo and h_hi
      const arc = this.reeb.arcs[this.highlightArcId];
      if (arc) {
        const hLo = this.reeb.nodes[arc.lo].height;
        const hHi = this.reeb.nodes[arc.hi].height;
        for (const lev of [hLo + 1e-4 * (hHi - hLo), hHi - 1e-4 * (hHi - hLo)]) {
          const segs = extractLevelContours(d, this.values, lev, v2a);
          ctx.beginPath();
          for (const sg of segs) {
            if (sg.arcId !== this.highlightArcId) continue;
            const [sx1, sy1] = this.dataToCanvas(sg.x1, sg.y1, plot);
            const [sx2, sy2] = this.dataToCanvas(sg.x2, sg.y2, plot);
            ctx.moveTo(sx1, sy1);
            ctx.lineTo(sx2, sy2);
          }
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 3.2;
          ctx.stroke();
          ctx.strokeStyle = hiColor;
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // 3. Velocity quiver arrows (optional)
    if (this.showQuiver && this.u && this.v) {
      const d = this.domain;
      const stepX = Math.max(1, Math.round(d.nx / 14));
      const stepY = Math.max(1, Math.round(d.ny / 11));
      let maxS = 1e-6;
      for (let i = 0; i < this.u.length; i++) {
        const s = Math.hypot(this.u[i], this.v[i]);
        if (s > maxS) maxS = s;
      }
      const maxLen = Math.min(plot.w / 14, plot.h / 11) * 0.85;
      ctx.save();
      ctx.strokeStyle = "rgba(15, 23, 42, 0.55)";
      ctx.fillStyle = "rgba(15, 23, 42, 0.55)";
      ctx.lineWidth = 1.1;
      for (let j = Math.floor(stepY / 2); j < d.ny; j += stepY) {
        for (let i = Math.floor(stepX / 2); i < d.nx; i += stepX) {
          const idx = j * d.nx + i;
          const spd = Math.hypot(this.u[idx], this.v[idx]);
          if (spd < 0.03 * maxS) continue;
          const [cx, cy] = this.dataToCanvas(d.x[i], d.y[j], plot);
          const len = (spd / maxS) * maxLen;
          const ang = Math.atan2(-this.v[idx], this.u[idx]);
          const ex = cx + Math.cos(ang) * len;
          const ey = cy + Math.sin(ang) * len;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(ex, ey);
          ctx.stroke();
          const ah = 4;
          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - ah * Math.cos(ang - 0.5), ey - ah * Math.sin(ang - 0.5));
          ctx.lineTo(ex - ah * Math.cos(ang + 0.5), ey - ah * Math.sin(ang + 0.5));
          ctx.closePath();
          ctx.fill();
        }
      }
      ctx.restore();
    }

    // 4. Live advected flow particles
    if (this.showParticles && this.particles.length > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.x, plot.y, plot.w, plot.h);
      ctx.clip();
      const darkBg = this.colormap === "viridis";
      for (const pt of this.particles) {
        if (!pt.initialized) continue;
        const [sx1, sy1] = this.dataToCanvas(pt.px, pt.py, plot);
        const [sx2, sy2] = this.dataToCanvas(pt.x, pt.y, plot);
        if (Math.hypot(sx2 - sx1, sy2 - sy1) > 40) continue;
        const fade = Math.sin((pt.age / pt.maxAge) * Math.PI);
        const alpha = 0.72 * Math.max(0.08, fade);
        ctx.strokeStyle = darkBg
          ? `rgba(255, 255, 255, ${alpha.toFixed(2)})`
          : `rgba(15, 23, 42, ${(0.58 * alpha).toFixed(2)})`;
        ctx.lineWidth = 1.65;
        ctx.beginPath();
        ctx.moveTo(sx1, sy1);
        ctx.lineTo(sx2, sy2);
        ctx.stroke();
        ctx.fillStyle = darkBg
          ? `rgba(255, 255, 255, ${(alpha * 1.1).toFixed(2)})`
          : `rgba(15, 23, 42, ${(0.82 * alpha).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(sx2, sy2, 1.45, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 5. Extra emphasized contour (e.g., E = 7.5 in 5-Well Lab)
    if (this.extraContourLevel !== null) {
      const segs = extractLevelContours(this.domain, this.values, this.extraContourLevel, null);
      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.x, plot.y, plot.w, plot.h);
      ctx.clip();
      ctx.beginPath();
      for (const sg of segs) {
        const [sx1, sy1] = this.dataToCanvas(sg.x1, sg.y1, plot);
        const [sx2, sy2] = this.dataToCanvas(sg.x2, sg.y2, plot);
        ctx.moveTo(sx1, sy1);
        ctx.lineTo(sx2, sy2);
      }
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 4.0;
      ctx.stroke();
      ctx.strokeStyle = this.extraContourColor;
      ctx.lineWidth = 2.3;
      ctx.stroke();
      ctx.restore();
    }

    // 6. Live Level-Set Slice Contour psi = h (colored by Reeb arc!)
    if (this.sliceLevel !== null && this.reeb) {
      const segs = extractLevelContours(
        this.domain,
        this.values,
        this.sliceLevel,
        this.reeb.vertexToArc
      );
      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.x, plot.y, plot.w, plot.h);
      ctx.clip();
      // White halo first
      ctx.beginPath();
      for (const sg of segs) {
        const [sx1, sy1] = this.dataToCanvas(sg.x1, sg.y1, plot);
        const [sx2, sy2] = this.dataToCanvas(sg.x2, sg.y2, plot);
        ctx.moveTo(sx1, sy1);
        ctx.lineTo(sx2, sy2);
      }
      ctx.strokeStyle = "rgba(255,255,255,0.92)";
      ctx.lineWidth = 4.6;
      ctx.stroke();

      // Colored by arc role
      const byColor = new Map();
      for (const sg of segs) {
        const role = this.arcRoleMap.get(sg.arcId) || "shared";
        const col = ROLE_COLORS[role] || "#f59e0b";
        if (!byColor.has(col)) byColor.set(col, []);
        byColor.get(col).push(sg);
      }
      for (const [col, list] of byColor.entries()) {
        ctx.beginPath();
        for (const sg of list) {
          const [sx1, sy1] = this.dataToCanvas(sg.x1, sg.y1, plot);
          const [sx2, sy2] = this.dataToCanvas(sg.x2, sg.y2, plot);
          ctx.moveTo(sx1, sy1);
          ctx.lineTo(sx2, sy2);
        }
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      ctx.restore();
    }

    // 7. Draggable Vortex Handles & 1-Pixel Spike Markers
    for (const vt of this.vortices) {
      const [cx, cy] = this.dataToCanvas(vt.x, vt.y, plot);
      const isCCW = vt.amp <= 0;
      const col = isCCW ? ROLE_COLORS.min : ROLE_COLORS.max;
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,255,255,0.9)";
      ctx.fill();
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = col;
      ctx.stroke();
      // Rotation glyph inside handle
      ctx.fillStyle = col;
      ctx.font = "bold 11px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(vt.fixedDuffing ? "●" : isCCW ? "↺" : "↻", cx, cy + 0.5);
      ctx.restore();
    }

    for (const sp of this.spikes) {
      const [cx, cy] = this.dataToCanvas(sp.gx ?? sp.x, sp.gy ?? sp.y, plot);
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(Math.PI / 4);
      ctx.strokeStyle = "#10b981";
      ctx.fillStyle = "rgba(16, 185, 129, 0.22)";
      ctx.lineWidth = 2.2;
      ctx.fillRect(-6, -6, 12, 12);
      ctx.strokeRect(-6, -6, 12, 12);
      ctx.restore();

      const tag = `1-px (${sp.value > 0 ? "+" : ""}${sp.value.toFixed(1)})`;
      ctx.save();
      ctx.font = "bold 10px system-ui, sans-serif";
      const tw = ctx.measureText(tag).width + 10;
      const lx = cx + 10 + tw > plot.x + plot.w ? cx - tw - 10 : cx + 10;
      const ly = Math.max(plot.y + 4, Math.min(plot.y + plot.h - 20, cy - 9));
      ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
      ctx.beginPath();
      ctx.roundRect(lx, ly, tw, 17, 4);
      ctx.fill();
      ctx.fillStyle = "#6ee7b7";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(tag, lx + 5, ly + 8.5);
      ctx.restore();
    }

    // 8. Frame, Periodic Border Indicator, and Ticks
    ctx.strokeStyle = this.domain.periodicX ? "#7c3aed" : "#94a3b8";
    ctx.lineWidth = this.domain.periodicX ? 1.8 : 1.0;
    if (this.domain.periodicX) ctx.setLineDash([5, 4]);
    ctx.strokeRect(plot.x, plot.y, plot.w, plot.h);
    ctx.setLineDash([]);

    if (this.showAxes) {
      const { x0, x1, y0, y1 } = this.domainBounds();
      ctx.fillStyle = "#475569";
      ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (let k = 0; k <= 4; k++) {
        const f = k / 4;
        const xv = x0 + f * (x1 - x0);
        const px = plot.x + f * plot.w;
        ctx.fillText(Math.abs(xv) < 1e-6 ? "0" : xv.toFixed(1), px, plot.y + plot.h + 5);
      }
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let k = 0; k <= 4; k++) {
        const f = k / 4;
        const yv = y0 + f * (y1 - y0);
        const py = plot.y + (1 - f) * plot.h;
        ctx.fillText(Math.abs(yv) < 1e-6 ? "0" : yv.toFixed(1), plot.x - 6, py);
      }
      // Axis labels placed cleanly outside tick column
      ctx.fillStyle = "#334155";
      ctx.font = "600 11px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(this.axisLabels[0], plot.x + plot.w / 2, plot.fullH - 2);
      ctx.save();
      ctx.translate(4, plot.y + plot.h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = "top";
      ctx.fillText(this.axisLabels[1], 0, 0);
      ctx.restore();
    }

    ctx.restore();
  }
}
