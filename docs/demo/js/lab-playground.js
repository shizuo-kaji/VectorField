/**
 * Lab 1: Interactive 2D Flow x Reeb Graph x Flow-Area Barcode x PCOT Diagram Playground.
 * Everything computes live in-browser in < 10 ms:
 *  - Drag vortices directly on the 2D flow canvas
 *  - Click to add CCW eddies, CW eddies, or 1-pixel spikes
 *  - Bidirectional hover/cross-highlighting between 2D preimage q^-1(e),
 *    Flow-Area Barcode ribbons, and (dh, A_eff) PCOT Diagram points
 *  - Live height slice h (both via slider and by dragging directly on the barcode)
 *  - Live excess-volume pruning V_min + bounded kernel tau tanh(./tau)
 */

import {
  barrierImage,
  buildMeasuredReebGraph,
  coarsenMeasuredReeb,
  coorbitCdf,
  extractReebVortexFeatures,
  linspace,
  reebToMeasureNetwork,
} from "./mpcot-core.js";
import { buildDomainForState, clonePreset, createPresets, evaluateField } from "./presets.js";
import { FlowCanvas } from "./canvas-flow.js";
import {
  renderBarrierImageSvg,
  renderCdfChartSvg,
  renderFlowAreaBarcode,
  renderHeightAreaDiagram,
  updateBarcodeHighlight,
} from "./charts-svg.js";
import { onLangChange, t } from "./i18n.js";

export function initPlaygroundLab() {
  const presets = createPresets();
  let currentPresetId = "mixed_spikes";
  let state = clonePreset(presets[currentPresetId]);
  let tool = "move";
  let adjacency = "pl-main";
  let pruneVolume = 0.0;
  let useBounded = false;
  let capScale = 2.0;
  let sliceEnabled = false;
  let sliceLevel = 0.0;
  let rightViewMode = "diagram"; // 'diagram' | 'barrier' | 'cdf'

  let domain = null;
  let values = null;
  let spikeIndices = [];
  let rgFull = null;
  let rgDisplay = null;
  let allFeatures = [];
  let mnDisplay = null;
  let highlightArcId = null;
  let lastReebMs = 0;

  // DOM elements
  const presetSel = document.getElementById("pg-preset");
  const toolBtns = document.querySelectorAll("[data-pg-tool]");
  const btnReset = document.getElementById("pg-reset");
  const btnClearSpikes = document.getElementById("pg-clear-spikes");
  const pruneSlider = document.getElementById("pg-prune");
  const pruneValEl = document.getElementById("pg-prune-val");
  const boundedChk = document.getElementById("pg-bounded");
  const tauWrap = document.getElementById("pg-tau-wrap");
  const tauSlider = document.getElementById("pg-tau");
  const tauValEl = document.getElementById("pg-tau-val");
  const sliceSlider = document.getElementById("pg-slice");
  const sliceValEl = document.getElementById("pg-slice-val");
  const sliceOffBtn = document.getElementById("pg-slice-off");
  const particlesChk = document.getElementById("pg-particles");
  const adjSel = document.getElementById("pg-adj");
  const viewModeBtns = document.querySelectorAll("[data-pg-view]");

  const canvasEl = document.getElementById("pg-flow-canvas");
  const barcodeSvg = document.getElementById("pg-barcode-svg");
  const rightSvg = document.getElementById("pg-right-svg");
  const inspectorEl = document.getElementById("pg-inspector");

  const statBands = document.getElementById("pg-stat-bands");
  const statBetti = document.getElementById("pg-stat-betti");
  const statMass = document.getElementById("pg-stat-mass");
  const statErr = document.getElementById("pg-stat-err");
  const statTime = document.getElementById("pg-stat-time");

  const flowCanvas = new FlowCanvas(canvasEl, {
    colormap: "rdbu",
    showParticles: true,
    axisLabels: ["x", "y"],
  });

  function recompute({ rebuildDomain = false } = {}) {
    if (rebuildDomain || !domain) {
      domain = buildDomainForState(state, adjacency);
    }
    const ev = evaluateField(state, domain);
    values = ev.values;
    spikeIndices = ev.spikeIndices;

    const t0 = performance.now();
    rgFull = buildMeasuredReebGraph(domain, values);
    lastReebMs = performance.now() - t0;

    // Extract full vortex features for the (dh, A_eff) diagram
    allFeatures = extractReebVortexFeatures(rgFull, { capScale: useBounded ? capScale : null });

    // Coarsen according to V_min slider
    if (pruneVolume > 0) {
      const res = coarsenMeasuredReeb(rgFull, {
        minExcessVolume: pruneVolume,
        capScale: useBounded ? capScale : null,
      });
      rgDisplay = res.reeb;
    } else {
      rgDisplay = rgFull;
    }

    // Update slice slider range
    let hMin = Infinity, hMax = -Infinity;
    for (const nd of rgDisplay.nodes) {
      if (nd.height < hMin) hMin = nd.height;
      if (nd.height > hMax) hMax = nd.height;
    }
    sliceSlider.min = hMin.toFixed(3);
    sliceSlider.max = hMax.toFixed(3);
    sliceSlider.step = ((hMax - hMin) / 140).toFixed(4);
    if (!sliceEnabled) {
      sliceLevel = 0.5 * (hMin + hMax);
      sliceSlider.value = sliceLevel.toFixed(3);
      sliceValEl.textContent = t("sliceOff");
    } else {
      sliceLevel = Math.max(hMin, Math.min(hMax, sliceLevel));
      sliceSlider.value = sliceLevel.toFixed(3);
      sliceValEl.textContent = sliceLevel.toFixed(2);
    }

    mnDisplay = null; // Lazy compute only if barrier/cdf view is active
    renderAll();
  }

  function updateInspector(info = null) {
    if (!info) {
      inspectorEl.textContent =
        state.periodic
          ? "T² periodic domain: Reeb β₁ = " + rgDisplay.betti1()
          : `${rgDisplay.arcs.length} bands · ${state.vortices.length} vortices · ${state.spikes.length} spikes`;
      return;
    }
    inspectorEl.textContent = info;
  }

  function renderBarcode() {
    renderFlowAreaBarcode(barcodeSvg, rgDisplay, {
      width: 470,
      height: 365,
      highlightArcId,
      sliceLevel: sliceEnabled ? sliceLevel : null,
      yLabel: state.baseType === "duffing" ? "Hamiltonian H" : "Height ψ",
      onHoverArc: (arcId, rb) => {
        highlightArcId = arcId;
        flowCanvas.setHighlightArc(arcId);
        updateBarcodeHighlight(barcodeSvg, arcId);
        if (rb) {
          const rLbl = rb.role === "min" ? "CCW Min (σ₋)" : rb.role === "max" ? "CW Max (σ₊)" : "Shared Band";
          updateInspector(
            `Band b${rb.lane} [${rLbl}] · h ∈ [${rb.h0.toFixed(2)}, ${rb.h1.toFixed(2)}] · Δh = ${rb.dh.toFixed(
              2
            )} · Area = ${(rb.area * 100).toFixed(2)}%`
          );
        } else {
          updateInspector(null);
        }
      },
      onSliceChange: (hVal) => {
        sliceEnabled = true;
        sliceLevel = hVal;
        sliceSlider.value = hVal.toFixed(3);
        sliceValEl.textContent = hVal.toFixed(2);
        flowCanvas.setSliceLevel(hVal);
        renderBarcode();
      },
    });
  }

  function renderRightPanel() {
    if (rightViewMode === "diagram") {
      renderHeightAreaDiagram(rightSvg, allFeatures, {
        width: 430,
        height: 365,
        pruneVolume,
        capScale: useBounded ? capScale : null,
        highlightArcId,
        onHoverFeature: (f) => {
          if (f && rgDisplay.vertexToArc && f.extremumVertex >= 0) {
            const aid = rgDisplay.vertexToArc[f.extremumVertex];
            highlightArcId = aid >= 0 ? aid : null;
            flowCanvas.setHighlightArc(highlightArcId);
            updateBarcodeHighlight(barcodeSvg, highlightArcId);
            updateInspector(
              `${f.sign < 0 ? "CCW Min" : "CW Max"} · Δh = ${f.dh.toFixed(3)} · A_eff = ${(
                f.effectiveArea * 100
              ).toFixed(2)}% · Excess Vol V = ${f.excessVolume.toFixed(4)}`
            );
          } else {
            highlightArcId = null;
            flowCanvas.setHighlightArc(null);
            updateBarcodeHighlight(barcodeSvg, null);
            updateInspector(null);
          }
        },
      });
    } else {
      if (!mnDisplay) mnDisplay = reebToMeasureNetwork(rgDisplay, { arcBins: 4 });
      if (rightViewMode === "barrier") {
        const bi = barrierImage(mnDisplay, { res: 24 });
        renderBarrierImageSvg(rightSvg, bi, { width: 430, height: 365 });
      } else {
        let wMax = 0.5;
        for (let i = 0; i < mnDisplay.W.length; i++) if (mnDisplay.W[i] > wMax) wMax = mnDisplay.W[i];
        const tauGrid = linspace(0, wMax * 1.04, 120, true);
        const cdf = coorbitCdf(mnDisplay, tauGrid);
        renderCdfChartSvg(
          rightSvg,
          tauGrid,
          [{ values: cdf, color: "#2563eb", width: 2.5, label: "Current flow C_f(τ)" }],
          { width: 430, height: 365 }
        );
      }
    }
  }

  function renderAll() {
    flowCanvas.setField({
      domain,
      values,
      reeb: rgDisplay,
      colorRange: state.colorRange,
      colormap: state.colormap || "rdbu",
      vortices: state.vortices,
      spikes: spikeIndices,
    });
    flowCanvas.setHighlightArc(highlightArcId);
    flowCanvas.setSliceLevel(sliceEnabled ? sliceLevel : null);

    renderBarcode();
    renderRightPanel();

    statBands.textContent = `${rgDisplay.arcs.length}${rgDisplay.arcs.length !== rgFull.arcs.length ? ` / ${rgFull.arcs.length}` : ""}`;
    statBetti.textContent = String(rgDisplay.betti1());
    statMass.textContent = rgDisplay.totalMass().toFixed(4);
    statErr.textContent = rgDisplay.coarseningErrorBound.toFixed(4);
    statTime.textContent = `${lastReebMs.toFixed(1)} ms`;
    updateInspector(null);
  }

  // --- Direct Canvas Pointer Interactions (Drag Vortices, Add Eddies/Spikes, Hover Highlight) ---
  let dragVortex = null;

  function getCanvasCoords(evt) {
    const rect = canvasEl.getBoundingClientRect();
    return [evt.clientX - rect.left, evt.clientY - rect.top];
  }

  canvasEl.addEventListener("pointerdown", (evt) => {
    const plot = flowCanvas.getPlotRect();
    const [cx, cy] = getCanvasCoords(evt);
    const pt = flowCanvas.canvasToData(cx, cy, plot);
    if (!pt.inPlot) return;

    if (tool === "move") {
      // Hit-test vortex handles
      let best = null, bestDist = 18;
      for (const vt of state.vortices) {
        const [vx, vy] = flowCanvas.dataToCanvas(vt.x, vt.y, plot);
        const d = Math.hypot(cx - vx, cy - vy);
        if (d < bestDist) { bestDist = d; best = vt; }
      }
      if (best) {
        dragVortex = best;
        canvasEl.setPointerCapture(evt.pointerId);
        canvasEl.style.cursor = "grabbing";
      }
      return;
    }

    if (tool === "add_ccw" || tool === "add_cw") {
      state.vortices.push({
        id: `v-${Date.now()}`,
        x: pt.x,
        y: pt.y,
        amp: tool === "add_ccw" ? -1.45 : 1.45,
        sigma: 0.58,
        label: tool === "add_ccw" ? "CCW" : "CW",
      });
      recompute();
    } else if (tool === "add_spike_neg" || tool === "add_spike_pos") {
      state.spikes.push({
        id: `s-${Date.now()}`,
        x: pt.x,
        y: pt.y,
        value: tool === "add_spike_neg" ? -3.2 : 3.2,
        mode: "set",
      });
      recompute();
    }
  });

  canvasEl.addEventListener("pointermove", (evt) => {
    const plot = flowCanvas.getPlotRect();
    const [cx, cy] = getCanvasCoords(evt);
    const pt = flowCanvas.canvasToData(cx, cy, plot);

    if (dragVortex) {
      const { x0, x1, y0, y1 } = flowCanvas.domainBounds();
      dragVortex.x = Math.max(x0 + 0.05 * (x1 - x0), Math.min(x1 - 0.05 * (x1 - x0), pt.x));
      dragVortex.y = Math.max(y0 + 0.05 * (y1 - y0), Math.min(y1 - 0.05 * (y1 - y0), pt.y));
      recompute();
      return;
    }

    if (!pt.inPlot || !rgDisplay || !rgDisplay.vertexToArc) {
      if (highlightArcId !== null) {
        highlightArcId = null;
        flowCanvas.setHighlightArc(null);
        updateBarcodeHighlight(barcodeSvg, null);
      }
      return;
    }

    // Cursor hint if hovering over draggable vortex
    if (tool === "move") {
      let overHandle = false;
      for (const vt of state.vortices) {
        const [vx, vy] = flowCanvas.dataToCanvas(vt.x, vt.y, plot);
        if (Math.hypot(cx - vx, cy - vy) < 15) { overHandle = true; break; }
      }
      canvasEl.style.cursor = overHandle ? "grab" : "crosshair";
    } else {
      canvasEl.style.cursor = "cell";
    }

    const nv = flowCanvas.nearestVertex(pt.x, pt.y);
    const aid = rgDisplay.vertexToArc[nv.idx];
    if (aid >= 0 && aid !== highlightArcId) {
      highlightArcId = aid;
      flowCanvas.setHighlightArc(aid);
      updateBarcodeHighlight(barcodeSvg, aid);
      updateInspector(
        `(x=${pt.x.toFixed(2)}, y=${pt.y.toFixed(2)}) · ψ=${values[nv.idx].toFixed(2)} · Band area=${(
          rgDisplay.arcMass(aid) * 100
        ).toFixed(1)}%`
      );
    }
  });

  canvasEl.addEventListener("pointerup", () => {
    dragVortex = null;
    canvasEl.style.cursor = tool === "move" ? "crosshair" : "cell";
  });

  canvasEl.addEventListener("pointerleave", () => {
    if (!dragVortex && highlightArcId !== null) {
      highlightArcId = null;
      flowCanvas.setHighlightArc(null);
      updateBarcodeHighlight(barcodeSvg, null);
      updateInspector(null);
    }
  });

  // --- Controls ---
  presetSel.addEventListener("change", () => {
    currentPresetId = presetSel.value;
    state = clonePreset(presets[currentPresetId]);
    pruneVolume = state.defaultPrune;
    pruneSlider.value = String(pruneVolume);
    pruneValEl.textContent = pruneVolume.toFixed(3);
    sliceEnabled = false;
    highlightArcId = null;
    recompute({ rebuildDomain: true });
  });

  toolBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tool = btn.getAttribute("data-pg-tool");
      toolBtns.forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  btnReset.addEventListener("click", () => {
    state = clonePreset(presets[currentPresetId]);
    pruneVolume = 0;
    pruneSlider.value = "0";
    pruneValEl.textContent = "0.000";
    sliceEnabled = false;
    highlightArcId = null;
    recompute({ rebuildDomain: true });
  });

  btnClearSpikes.addEventListener("click", () => {
    state.spikes = [];
    recompute();
  });

  pruneSlider.addEventListener("input", () => {
    pruneVolume = parseFloat(pruneSlider.value);
    pruneValEl.textContent = pruneVolume.toFixed(3);
    recompute();
  });

  boundedChk.addEventListener("change", () => {
    useBounded = boundedChk.checked;
    tauWrap.style.display = useBounded ? "flex" : "none";
    recompute();
  });

  tauSlider.addEventListener("input", () => {
    capScale = parseFloat(tauSlider.value);
    tauValEl.textContent = capScale.toFixed(1);
    recompute();
  });

  sliceSlider.addEventListener("input", () => {
    sliceEnabled = true;
    sliceLevel = parseFloat(sliceSlider.value);
    sliceValEl.textContent = sliceLevel.toFixed(2);
    flowCanvas.setSliceLevel(sliceLevel);
    renderBarcode();
  });

  sliceOffBtn.addEventListener("click", () => {
    sliceEnabled = false;
    sliceValEl.textContent = t("sliceOff");
    flowCanvas.setSliceLevel(null);
    renderBarcode();
  });

  particlesChk.addEventListener("change", () => {
    flowCanvas.setParticlesEnabled(particlesChk.checked);
  });

  adjSel.addEventListener("change", () => {
    adjacency = adjSel.value;
    recompute({ rebuildDomain: true });
  });

  viewModeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      rightViewMode = btn.getAttribute("data-pg-view");
      viewModeBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderRightPanel();
    });
  });

  onLangChange(() => {
    if (!sliceEnabled) sliceValEl.textContent = t("sliceOff");
    renderRightPanel();
  });

  recompute({ rebuildDomain: true });
  flowCanvas.start();

  return {
    onShow() {
      flowCanvas.resizeToDisplaySize();
      flowCanvas.bgDirty = true;
      flowCanvas.render();
      if (particlesChk.checked) flowCanvas.start();
    },
    onHide() {
      flowCanvas.stop();
    },
  };
}
