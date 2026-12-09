/**
 * Lab 4: 2D Incompressible Navier-Stokes Co-Rotating Vortex Merger on Torus T^2.
 * Uses real pseudo-spectral RK4 frames + FGW tracking exported from `src/vectorfield`,
 * paired with live in-browser Reeb preimage extraction so hovering any barcode ribbon
 * illuminates the exact vortex core on the periodic torus!
 */

import {
  buildMeasuredReebGraph,
  coarsenMeasuredReeb,
  createGridDomain,
  linspace,
} from "./mpcot-core.js";
import { FlowCanvas } from "./canvas-flow.js";
import {
  renderFlowAreaBarcode,
  renderLineChartSvg,
  renderTrackingDiagramSvg,
  updateBarcodeHighlight,
} from "./charts-svg.js";
import { onLangChange, t } from "./i18n.js";

export function initMergerLab(nsData) {
  const n = nsData.n;
  const L = nsData.L;
  const xs = linspace(0, L, n, false);
  const domain = createGridDomain({
    ny: n,
    nx: n,
    x: xs,
    y: xs,
    periodicX: true,
    periodicY: true,
    periodX: L,
    periodY: L,
    adjacency: "pl-main",
    weights: "area",
  });

  // Precompute coarsened Reeb graphs per frame for instant 60fps scrubbing & preimage highlighting
  const omegaReebs = nsData.omegaFrames.map((arr) => {
    const rg = buildMeasuredReebGraph(domain, Float64Array.from(arr));
    return coarsenMeasuredReeb(rg, { minExcessVolume: 0.012, maxArcs: 16 }).reeb;
  });
  const psiReebs = nsData.psiFrames.map((arr) => {
    const rg = buildMeasuredReebGraph(domain, Float64Array.from(arr));
    return coarsenMeasuredReeb(rg, { minExcessVolume: 0.003, maxArcs: 16 }).reeb;
  });

  let frameIdx = 0;
  let fieldVar = "omega"; // 'omega' | 'psi'
  let playing = false;
  let playTimer = null;
  let highlightArcId = null;

  const canvasEl = document.getElementById("ns-canvas");
  const barcodeSvg = document.getElementById("ns-barcode-svg");
  const trackSvg = document.getElementById("ns-track-svg");
  const peakSvg = document.getElementById("ns-peak-svg");

  const playBtn = document.getElementById("ns-play");
  const timeSlider = document.getElementById("ns-time");
  const timeValEl = document.getElementById("ns-time-val");
  const varSel = document.getElementById("ns-var");
  const badgeEl = document.getElementById("ns-frame-badge");

  timeSlider.min = "0";
  timeSlider.max = String(nsData.times.length - 1);
  timeSlider.value = "0";

  const flowCanvas = new FlowCanvas(canvasEl, {
    colormap: "rdbu",
    showParticles: true,
    axisLabels: ["x (periodic 2π)", "y (periodic 2π)"],
  });

  function renderFrame() {
    const tv = nsData.times[frameIdx];
    timeValEl.textContent = `t = ${tv.toFixed(2)}`;
    timeSlider.value = String(frameIdx);

    const omega = Float64Array.from(nsData.omegaFrames[frameIdx]);
    const psi = Float64Array.from(nsData.psiFrames[frameIdx]);
    const rg = fieldVar === "omega" ? omegaReebs[frameIdx] : psiReebs[frameIdx];
    const tracking = fieldVar === "omega" ? nsData.omegaTracking : nsData.psiTracking;

    badgeEl.textContent = `t = ${tv.toFixed(2)} · ${rg.arcs.length} bands · Reeb β₁ = ${rg.betti1()} · Z(t) = ${nsData.enstrophy[frameIdx].toFixed(3)}`;

    flowCanvas.setField({
      domain,
      values: fieldVar === "omega" ? omega : psi,
      contourValues: psi,
      reeb: rg,
      colorRange: fieldVar === "omega" ? [-5.0, 5.0] : null,
      colormap: "rdbu",
    });
    flowCanvas.setHighlightArc(highlightArcId);

    renderFlowAreaBarcode(barcodeSvg, rg, {
      width: 470,
      height: 310,
      highlightArcId,
      fixedYRange: fieldVar === "omega" ? [-4.2, 6.2] : null,
      yLabel: fieldVar === "omega" ? "Vorticity ω" : "Stream fn ψ",
      onHoverArc: (aid) => {
        highlightArcId = aid;
        flowCanvas.setHighlightArc(aid);
        updateBarcodeHighlight(barcodeSvg, aid);
      },
    });

    renderTrackingDiagramSvg(trackSvg, tracking, nsData.times, {
      width: 500,
      height: 270,
      currentFrameIdx: frameIdx,
      onSelectFrame: (idx) => {
        frameIdx = idx;
        highlightArcId = null;
        renderFrame();
      },
    });

    const wSteps = nsData.omegaTracking.steps;
    const pSteps = nsData.psiTracking.steps;
    const maxY = Math.max(
      ...wSteps.map((s) => s.fgw),
      ...pSteps.map((s) => s.fgw * 4)
    ) * 1.15;

    const zMin = Math.min(...nsData.enstrophy) * 0.96;
    const zMax = Math.max(...nsData.enstrophy) * 1.03;

    renderLineChartSvg(peakSvg, {
      width: 500,
      height: 270,
      xMin: nsData.times[0],
      xMax: nsData.times[nsData.times.length - 1],
      yMin: 0,
      yMax: maxY,
      xLabel: "Time t",
      yLabel: "Step MPCOT distance",
      verticalCursor: tv,
      verticalLabel: `t=${tv.toFixed(2)}`,
      series: [
        { label: "Vorticity ω: Step FGW₂", color: "#7c3aed", width: 2.6, points: wSteps.map((s) => [s.timeMid, s.fgw]) },
        { label: "Vorticity ω: Step TLB₂ (convex)", color: "#16a34a", dash: "5 3", points: wSteps.map((s) => [s.timeMid, s.tlb]) },
        { label: "Stream fn ψ: Step FGW₂ (×4)", color: "#2563eb", dash: "2 3", points: pSteps.map((s) => [s.timeMid, s.fgw * 4]) },
      ],
      rightAxis: {
        label: "Enstrophy Z(t)",
        color: "#dc2626",
        yMin: zMin,
        yMax: zMax,
        points: nsData.times.map((tm, i) => [tm, nsData.enstrophy[i]]),
      },
      onClickX: (tClick) => {
        let best = 0, bd = Infinity;
        nsData.times.forEach((tm, idx) => {
          const d = Math.abs(tm - tClick);
          if (d < bd) { bd = d; best = idx; }
        });
        frameIdx = best;
        highlightArcId = null;
        renderFrame();
      },
    });
  }

  function setPlaying(next) {
    playing = next;
    playBtn.textContent = playing ? `⏸ ${t("btnPause")}` : `▶ ${t("btnPlay")}`;
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
    if (playing) {
      playTimer = setInterval(() => {
        frameIdx = (frameIdx + 1) % nsData.times.length;
        highlightArcId = null;
        renderFrame();
      }, 550);
    }
  }

  playBtn.addEventListener("click", () => setPlaying(!playing));
  timeSlider.addEventListener("input", () => {
    setPlaying(false);
    frameIdx = parseInt(timeSlider.value, 10);
    highlightArcId = null;
    renderFrame();
  });
  varSel.addEventListener("change", () => {
    fieldVar = varSel.value;
    highlightArcId = null;
    renderFrame();
  });

  // Jump directly to merger peak button
  document.getElementById("ns-jump-merger").addEventListener("click", () => {
    setPlaying(false);
    frameIdx = 10; // t = 2.00 right at merger onset -> 11 is t = 2.20
    highlightArcId = null;
    renderFrame();
  });

  onLangChange(() => {
    playBtn.textContent = playing ? `⏸ ${t("btnPause")}` : `▶ ${t("btnPlay")}`;
    renderFrame();
  });

  playBtn.textContent = `▶ ${t("btnPlay")}`;
  renderFrame();

  return {
    onShow() {
      flowCanvas.resizeToDisplaySize();
      flowCanvas.bgDirty = true;
      flowCanvas.render();
      flowCanvas.start();
    },
    onHide() {
      setPlaying(false);
      flowCanvas.stop();
    },
  };
}
