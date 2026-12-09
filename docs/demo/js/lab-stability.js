/** Numerical comparisons of spike perturbations, twig splitting and a flat plateau. */

import {
  buildMeasuredReebGraph,
  coorbitW1Distance,
  createGridDomain,
  createRawDomain,
  extendedH0PhBottleneck,
  linspace,
  mpcotTlbDistance,
  rawGraphToMeasureNetwork,
  reebToMeasureNetwork,
} from "./mpcot-core.js";
import { FlowCanvas } from "./canvas-flow.js";
import { renderFlowAreaBarcode, renderLineChartSvg } from "./charts-svg.js";
import { onLangChange } from "./i18n.js";

export function initStabilityLab() {
  // --- Experiment A: 25x25 Duffing + 1-pixel spike ---
  const dom25 = createGridDomain({
    ny: 25,
    nx: 25,
    x: linspace(-2, 2, 25, true),
    y: linspace(-2, 2, 25, true),
    adjacency: "pl-main",
    weights: "uniform",
  });
  const fClean = new Float64Array(625);
  for (let j = 0; j < 25; j++) {
    const y = dom25.y[j];
    for (let i = 0; i < 25; i++) {
      const x = dom25.x[i];
      fClean[j * 25 + i] = (x * x - 1.0) ** 2 + y * y;
    }
  }
  const rgClean = buildMeasuredReebGraph(dom25, fClean);
  const mnClean = reebToMeasureNetwork(rgClean, { arcBins: 5 });

  let spikeAmp = 20.0;
  let capTau = 2.0;
  let spikeSign = -1;

  const ampSlider = document.getElementById("st-amp");
  const ampValEl = document.getElementById("st-amp-val");
  const tauSlider = document.getElementById("st-tau");
  const tauValEl = document.getElementById("st-tau-val");
  const signSel = document.getElementById("st-sign");

  const spikeCanvas = new FlowCanvas(document.getElementById("st-spike-canvas"), {
    colormap: "viridis",
    showParticles: false,
    axisLabels: ["x", "y"],
    padding: { left: 48, right: 10, top: 10, bottom: 30 },
  });
  const spikeBarSvg = document.getElementById("st-spike-barcode");
  const spikeCurveSvg = document.getElementById("st-spike-curve");

  const outPhExt = document.getElementById("st-out-phext");
  const outPhFin = document.getElementById("st-out-phfin");
  const outCw1 = document.getElementById("st-out-cw1");
  const outTlbCap = document.getElementById("st-out-tlbcap");
  const outRatio = document.getElementById("st-out-ratio");

  // Precompute sweep points for smooth curve (recomputed only when tau or sign changes)
  const sweepAmps = [0.5, 1, 2, 5, 10, 20, 35, 50];
  let sweepData = [];

  function evaluateSpike(amp) {
    const fSp = Float64Array.from(fClean);
    const spIdx = 5 * 25 + 12;
    if (amp > 0) {
      fSp[spIdx] += spikeSign * amp;
    }
    const rgSp = buildMeasuredReebGraph(dom25, fSp);
    const mnSp = reebToMeasureNetwork(rgSp, { arcBins: 5 });
    const ph = extendedH0PhBottleneck(dom25, fClean, fSp);
    const cw1 = coorbitW1Distance(mnClean, mnSp);
    const tlb1 = mpcotTlbDistance(mnClean, mnSp, { alpha: 0.0, p: 1 });
    const tlb1Cap = mpcotTlbDistance(mnClean, mnSp, { alpha: 0.0, p: 1, capScale: capTau });
    return { fSp, rgSp, phExt: ph.extendedBottleneck, phFin: ph.finiteSubBottleneck, cw1, tlb1, tlb1Cap, spIdx };
  }

  function rebuildSweep() {
    sweepData = sweepAmps.map((a) => {
      const r = evaluateSpike(a);
      return { amp: a, phExt: r.phExt, phFin: r.phFin, cw1: r.cw1, tlb1: r.tlb1, tlb1Cap: r.tlb1Cap };
    });
  }

  function renderExpA() {
    ampValEl.textContent = spikeAmp.toFixed(1);
    tauValEl.textContent = capTau.toFixed(1);
    const cur = evaluateSpike(spikeAmp);

    const spI = cur.spIdx % 25;
    const spJ = Math.floor(cur.spIdx / 25);
    spikeCanvas.setField({
      domain: dom25,
      values: cur.fSp,
      reeb: cur.rgSp,
      colorRange: [0, 5.5],
      colormap: "viridis",
      spikes: spikeAmp > 0 ? [{ gx: dom25.x[spI], gy: dom25.y[spJ], value: cur.fSp[cur.spIdx] }] : [],
    });

    renderFlowAreaBarcode(spikeBarSvg, cur.rgSp, {
      width: 340,
      height: 250,
      yLabel: "H (spike = hairline)",
      onHoverArc: (aid) => spikeCanvas.setHighlightArc(aid),
    });

    outPhExt.textContent = cur.phExt.toFixed(3);
    outPhFin.textContent = cur.phFin.toFixed(3);
    outCw1.textContent = cur.cw1.toFixed(4);
    outTlbCap.textContent = cur.tlb1Cap.toFixed(4);
    const ratio = cur.phExt / cur.tlb1Cap;
    outRatio.textContent = spikeAmp > 0 && Number.isFinite(ratio) ? `${Math.round(ratio).toLocaleString()}×` : "—";

    renderLineChartSvg(spikeCurveSvg, {
      width: 500,
      height: 280,
      xMin: 0,
      xMax: 52,
      yMin: 0.005,
      yMax: 80,
      logY: true,
      xLabel: "Spike amplitude |ΔH|",
      yLabel: "Distance to clean field (log)",
      verticalCursor: spikeAmp,
      verticalLabel: `|ΔH|=${spikeAmp.toFixed(0)}`,
      series: [
        { label: "Extended PH (d_B)", color: "#dc2626", points: sweepData.map((d) => [d.amp, Math.max(0.006, d.phExt)]) },
        { label: "Finite H₀ PH (d_B)", color: "#f97316", dash: "5 3", points: sweepData.map((d) => [d.amp, Math.max(0.006, d.phFin)]) },
        { label: "MPCOT Co-Orbit W₁", color: "#2563eb", points: sweepData.map((d) => [d.amp, Math.max(0.006, d.cw1)]) },
        { label: "MPCOT TLB₁", color: "#16a34a", points: sweepData.map((d) => [d.amp, Math.max(0.006, d.tlb1)]) },
        {
          label: `Bounded TLB₁ (τ=${capTau.toFixed(1)})`,
          color: "#7c3aed",
          width: 2.8,
          points: sweepData.map((d) => [d.amp, Math.max(0.006, d.tlb1Cap)]),
        },
      ],
      onClickX: (xv) => {
        spikeAmp = Math.max(0, Math.min(50, Math.round(xv)));
        ampSlider.value = String(spikeAmp);
        renderExpA();
      },
    });
  }

  // --- Experiment B: Twig-Splitting & Flat Plateau L_inf Stability ---
  const starDom = createRawDomain(4, [[0, 1], [1, 2], [1, 3]], [0.25, 0.25, 0.25, 0.25], [2]);
  const hStar0 = Float64Array.from([0.0, 1.0, 2.0, 1.0]);
  const mnStar0 = rawGraphToMeasureNetwork(starDom, hStar0);

  // 7x7 flat circular plateau
  const dom7 = createGridDomain({
    ny: 7,
    nx: 7,
    x: linspace(-1, 1, 7, true),
    y: linspace(-1, 1, 7, true),
    adjacency: "pl-main",
    weights: "uniform",
  });
  const fPlat0 = new Float64Array(49);
  const noise7 = new Float64Array(49);
  let seed = 1337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  for (let j = 0; j < 7; j++) {
    for (let i = 0; i < 7; i++) {
      const idx = j * 7 + i;
      fPlat0[idx] = Math.max(0.0, Math.hypot(dom7.x[i], dom7.y[j]) - 0.5);
      noise7[idx] = rand();
    }
  }
  const mnPlat0 = rawGraphToMeasureNetwork(dom7, fPlat0);

  const epsGrid = [0.002, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2];
  const twigPts = [];
  const platPts = [];
  const platCwPts = [];
  for (const eps of epsGrid) {
    // Twig: d_in = eps / 2
    const mnS = rawGraphToMeasureNetwork(starDom, [0.0, 1.0, 2.0, 1.0 - eps]);
    const tlbS = mpcotTlbDistance(mnStar0, mnS, { alpha: 0.0, p: 2 });
    twigPts.push([0.5 * eps, tlbS]);

    // Plateau
    const fp = new Float64Array(49);
    let mnD = Infinity, mxD = -Infinity;
    for (let k = 0; k < 49; k++) {
      const diff = eps * noise7[k];
      fp[k] = fPlat0[k] + diff;
      if (diff < mnD) mnD = diff;
      if (diff > mxD) mxD = diff;
    }
    const dIn = 0.5 * (mxD - mnD);
    const mnP = rawGraphToMeasureNetwork(dom7, fp);
    platPts.push([dIn, mpcotTlbDistance(mnPlat0, mnP, { alpha: 0.0, p: 2 })]);
    platCwPts.push([dIn, 0.5 * coorbitW1Distance(mnPlat0, mnP)]);
  }

  let epsCur = 0.05;
  const epsSlider = document.getElementById("st-eps");
  const epsValEl = document.getElementById("st-eps-val");
  const stabCurveSvg = document.getElementById("st-stab-curve");
  const twigSvg = document.getElementById("st-twig-svg");
  const ineqReadout = document.getElementById("st-ineq-readout");

  function renderTwigDiagram(eps) {
    const NS = "http://www.w3.org/2000/svg";
    const mk = (tag, attrs, txt) => {
      const n = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
      if (txt !== undefined) n.textContent = txt;
      return n;
    };
    twigSvg.replaceChildren();
    twigSvg.setAttribute("viewBox", "0 0 360 190");

    // Left: unperturbed h=(0,1,2,1) -> single band [0,2]
    twigSvg.appendChild(mk("text", { x: 86, y: 18, "text-anchor": "middle", fill: "#334155", "font-size": 11, "font-weight": 700 }, "h = (0, 1, 2, 1)"));
    twigSvg.appendChild(mk("line", { x1: 86, y1: 162, x2: 86, y2: 38, stroke: "#2563eb", "stroke-width": 8, "stroke-linecap": "round", opacity: 0.72 }));
    twigSvg.appendChild(mk("circle", { cx: 86, cy: 162, r: 4.5, fill: "#2563eb", stroke: "#0f172a" }));
    twigSvg.appendChild(mk("circle", { cx: 86, cy: 38, r: 4.5, fill: "#dc2626", stroke: "#0f172a" }));
    twigSvg.appendChild(mk("text", { x: 100, y: 102, fill: "#1e293b", "font-size": 10 }, "1 band [0, 2]"));

    // Arrow
    twigSvg.appendChild(mk("text", { x: 175, y: 102, "text-anchor": "middle", fill: "#64748b", "font-size": 16, "font-weight": 700 }, "→"));

    // Right: perturbed g_eps = (0, 1, 2, 1-eps) -> splits into 3 bands!
    const ySaddle = 100;
    const yTwig = ySaddle + Math.min(48, eps * 200);
    twigSvg.appendChild(mk("text", { x: 268, y: 18, "text-anchor": "middle", fill: "#334155", "font-size": 11, "font-weight": 700 }, `g_ε (ε = ${eps.toFixed(3)})`));
    if (eps > 0) {
      twigSvg.appendChild(mk("line", { x1: 230, y1: ySaddle, x2: 310, y2: ySaddle, stroke: "#475569", "stroke-dasharray": "3 2", "stroke-width": 1.3 }));
      twigSvg.appendChild(mk("line", { x1: 238, y1: 162, x2: 238, y2: ySaddle, stroke: "#2563eb", "stroke-width": 6, opacity: 0.75 }));
      twigSvg.appendChild(mk("line", { x1: 268, y1: ySaddle, x2: 268, y2: 38, stroke: "#7c3aed", "stroke-width": 6, opacity: 0.75 }));
      twigSvg.appendChild(mk("line", { x1: 300, y1: yTwig, x2: 300, y2: ySaddle, stroke: "#d97706", "stroke-width": 4.5, opacity: 0.9 }));
      twigSvg.appendChild(mk("circle", { cx: 300, cy: yTwig, r: 4, fill: "#d97706", stroke: "#0f172a" }));
      twigSvg.appendChild(mk("text", { x: 180, y: 182, "text-anchor": "middle", fill: "#b45309", "font-size": 9.8, "font-weight": 600 }, "Splits into 3 bands → Endpoint d_B jumps 0 → 0.5!"));
    } else {
      twigSvg.appendChild(mk("line", { x1: 268, y1: 162, x2: 268, y2: 38, stroke: "#2563eb", "stroke-width": 8, "stroke-linecap": "round", opacity: 0.72 }));
      twigSvg.appendChild(mk("text", { x: 180, y: 182, "text-anchor": "middle", fill: "#0f766e", "font-size": 9.8 }, "Unperturbed (d = 0)"));
    }
  }

  function renderExpB() {
    epsValEl.textContent = epsCur.toFixed(3);
    const dIn = 0.5 * epsCur;
    const mnS = rawGraphToMeasureNetwork(starDom, [0.0, 1.0, 2.0, 1.0 - epsCur]);
    const halfCw1 = 0.5 * coorbitW1Distance(mnStar0, mnS);
    const tlb1 = mpcotTlbDistance(mnStar0, mnS, { alpha: 0.0, p: 1 });
    const tlb2 = mpcotTlbDistance(mnStar0, mnS, { alpha: 0.0, p: 2 });
    const oldBn = epsCur > 0 ? 0.5 : 0.0;

    ineqReadout.innerHTML =
      `<code>½W₁ = ${halfCw1.toFixed(4)}</code> · <code>TLB₁ = ${tlb1.toFixed(4)}</code> · <code>TLB₂ = ${tlb2.toFixed(
        4
      )}</code> · <code>d_in = ${dIn.toFixed(4)}</code> &nbsp;|&nbsp; <span class="alert-inline">Old Endpoint d_B = ${oldBn.toFixed(
        3
      )}</span>`;

    renderTwigDiagram(epsCur);

    renderLineChartSvg(stabCurveSvg, {
      width: 500,
      height: 280,
      xMin: 0,
      xMax: 0.21,
      yMin: 0,
      yMax: 0.55,
      logY: false,
      diagonalBound: true,
      xLabel: "Input distance d_in = inf_c ||f − g − c||_∞",
      yLabel: "Output distance",
      verticalCursor: dIn,
      verticalLabel: `d_in=${dIn.toFixed(3)}`,
      series: [
        { label: "Old Endpoint Bottleneck (= 0.5 jump!)", color: "#dc2626", dash: "3 3", markers: false, points: [[0.001, 0.5], [0.21, 0.5]] },
        { label: "Twig split: MPCOT TLB₂", color: "#7c3aed", points: twigPts },
        { label: "Flat plateau: MPCOT TLB₂", color: "#16a34a", points: platPts },
        { label: "Flat plateau: ½ Co-Orbit W₁", color: "#2563eb", dash: "5 3", points: platCwPts },
      ],
      onClickX: (xv) => {
        epsCur = Math.max(0, Math.min(0.2, xv * 2));
        epsSlider.value = epsCur.toFixed(3);
        renderExpB();
      },
    });
  }

  ampSlider.addEventListener("input", () => {
    spikeAmp = parseFloat(ampSlider.value);
    renderExpA();
  });
  tauSlider.addEventListener("input", () => {
    capTau = parseFloat(tauSlider.value);
    rebuildSweep();
    renderExpA();
  });
  signSel.addEventListener("change", () => {
    spikeSign = signSel.value === "pos" ? 1 : -1;
    rebuildSweep();
    renderExpA();
  });
  epsSlider.addEventListener("input", () => {
    epsCur = parseFloat(epsSlider.value);
    renderExpB();
  });

  onLangChange(() => {
    renderExpA();
    renderExpB();
  });

  rebuildSweep();
  renderExpA();
  renderExpB();

  return {
    onShow() {
      spikeCanvas.resizeToDisplaySize();
      spikeCanvas.bgDirty = true;
      spikeCanvas.render();
    },
    onHide() {},
  };
}
