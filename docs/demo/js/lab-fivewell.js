/**
 * Lab 2: 5-Well Same-PD Same-COT Counterexample (Interactive Explorer).
 * Compares Flow A (8, 7, 9, 6) vs customizable Flow B (default 8, 9, 7, 6)
 * on H(q, p) = min(10, V(q) + p^2) with interactive energy slice E,
 * live H0 Persistence Diagram overlay, Flow-Area Barcodes, Co-Orbit CDF,
 * and 2D Barrier Image Difference (B - A).
 */

import {
  barrierImage,
  buildMeasuredReebGraph,
  coorbitCdf,
  coorbitW1Distance,
  extendedH0PhBottleneck,
  linspace,
  mpcotTlbDistance,
  reebToMeasureNetwork,
} from "./mpcot-core.js";
import { buildFiveWellField, fiveWellBoundaryWord, fiveWellPartitionAtEnergy } from "./presets.js";
import { FlowCanvas } from "./canvas-flow.js";
import {
  renderBarrierImageSvg,
  renderCdfChartSvg,
  renderFlowAreaBarcode,
  renderPersistenceDiagramOverlay,
  updateBarcodeHighlight,
} from "./charts-svg.js";
import { onLangChange, t } from "./i18n.js";

export function initFiveWellLab() {
  const saddlesA = [8.0, 7.0, 9.0, 6.0];
  let saddlesB = [8.0, 9.0, 7.0, 6.0];
  let energyE = 7.5;

  const canvasA = new FlowCanvas(document.getElementById("fw-canvas-a"), {
    colormap: "viridis",
    showParticles: false,
    axisLabels: ["q", "p"],
    padding: { left: 48, right: 12, top: 10, bottom: 30 },
  });
  const canvasB = new FlowCanvas(document.getElementById("fw-canvas-b"), {
    colormap: "viridis",
    showParticles: false,
    axisLabels: ["q", "p"],
    padding: { left: 48, right: 12, top: 10, bottom: 30 },
  });

  const barSvgA = document.getElementById("fw-barcode-a");
  const barSvgB = document.getElementById("fw-barcode-b");
  const pdSvg = document.getElementById("fw-pd-svg");
  const cdfSvg = document.getElementById("fw-cdf-svg");
  const diffSvg = document.getElementById("fw-diff-svg");

  const energySlider = document.getElementById("fw-energy");
  const energyValEl = document.getElementById("fw-energy-val");
  const partAEl = document.getElementById("fw-part-a");
  const partBEl = document.getElementById("fw-part-b");
  const flowBHeader = document.getElementById("fw-b-header");

  const mPhEl = document.getElementById("fw-m-ph");
  const mCotEl = document.getElementById("fw-m-cot");
  const mCw1El = document.getElementById("fw-m-cw1");
  const mTlbEl = document.getElementById("fw-m-tlb");
  const mBiEl = document.getElementById("fw-m-bi");

  const sSliders = [0, 1, 2, 3].map((k) => document.getElementById(`fw-s${k}`));
  const sVals = [0, 1, 2, 3].map((k) => document.getElementById(`fw-s${k}-val`));

  // Precompute Flow A once
  const fwA = buildFiveWellField(saddlesA);
  const wordA = fiveWellBoundaryWord(saddlesA);
  const rgA = buildMeasuredReebGraph(fwA.domain, fwA.H);
  const mnA = reebToMeasureNetwork(rgA, { arcBins: 5 });
  const biA = barrierImage(mnA, { res: 24, maxDh: 10, maxEb: 10 });
  const tauGrid = linspace(0, 10, 120, true);
  const cdfA = coorbitCdf(mnA, tauGrid);

  let fwB = null, rgB = null, mnB = null, biB = null, cdfB = null, phRes = null;
  let cw1 = 0, tlb2 = 0, biL2 = 0;

  function recomputeB() {
    fwB = buildFiveWellField(saddlesB);
    rgB = buildMeasuredReebGraph(fwB.domain, fwB.H);
    mnB = reebToMeasureNetwork(rgB, { arcBins: 5 });
    biB = barrierImage(mnB, { res: 24, maxDh: 10, maxEb: 10 });
    cdfB = coorbitCdf(mnB, tauGrid);
    phRes = extendedH0PhBottleneck(fwA.domain, fwA.H, fwB.H);
    cw1 = coorbitW1Distance(mnA, mnB);
    tlb2 = mpcotTlbDistance(mnA, mnB, { alpha: 0.0, p: 2 });
    let sumSq = 0;
    for (let i = 0; i < biA.img.length; i++) {
      const d = biB.img[i] - biA.img[i];
      sumSq += d * d;
    }
    biL2 = Math.sqrt(sumSq);
    renderAll();
  }

  let hiArcA = null;
  let hiArcB = null;

  function renderBarcodes() {
    renderFlowAreaBarcode(barSvgA, rgA, {
      width: 440,
      height: 270,
      highlightArcId: hiArcA,
      fixedYRange: [0, 10],
      extraHorizontalLine: energyE,
      extraHorizontalLabel: `E=${energyE.toFixed(1)}`,
      yLabel: "Energy H",
      onHoverArc: (aid) => {
        hiArcA = aid;
        canvasA.setHighlightArc(aid);
        updateBarcodeHighlight(barSvgA, aid);
      },
    });
    renderFlowAreaBarcode(barSvgB, rgB, {
      width: 440,
      height: 270,
      highlightArcId: hiArcB,
      fixedYRange: [0, 10],
      extraHorizontalLine: energyE,
      extraHorizontalLabel: `E=${energyE.toFixed(1)}`,
      yLabel: "Energy H",
      onHoverArc: (aid) => {
        hiArcB = aid;
        canvasB.setHighlightArc(aid);
        updateBarcodeHighlight(barSvgB, aid);
      },
    });
  }

  function renderEnergyOnly() {
    energyValEl.textContent = energyE.toFixed(2);
    const pA = fiveWellPartitionAtEnergy(saddlesA, energyE);
    const pB = fiveWellPartitionAtEnergy(saddlesB, energyE);
    partAEl.textContent = `${t("wellsGrouped")}: ${pA.signature}`;
    partBEl.textContent = `${t("wellsGrouped")}: ${pB.signature}`;
    partBEl.classList.toggle("badge-diff", pA.signature !== pB.signature);

    canvasA.extraContourLevel = energyE;
    canvasB.extraContourLevel = energyE;
    canvasA.render();
    canvasB.render();
    renderBarcodes();
  }

  function renderAll() {
    flowBHeader.textContent = `${t("flowBTitle")} (${saddlesB.map((v) => v.toFixed(1)).join(", ")})`;
    canvasA.setField({
      domain: fwA.domain,
      values: fwA.H,
      reeb: rgA,
      colorRange: [0, 10],
      colormap: "viridis",
      extraContourLevel: energyE,
    });
    canvasB.setField({
      domain: fwB.domain,
      values: fwB.H,
      reeb: rgB,
      colorRange: [0, 10],
      colormap: "viridis",
      extraContourLevel: energyE,
    });

    // Metric scorecard
    mPhEl.textContent = phRes.extendedBottleneck.toFixed(3);
    mPhEl.classList.toggle("zero-alert", phRes.extendedBottleneck < 1e-4);

    const wordB = fiveWellBoundaryWord(saddlesB);
    mCotEl.textContent = t(wordB === null ? "cotTies" : wordB === wordA ? "cotIdentical" : "cotDifferent");
    mCotEl.title = wordB ?? t("cotTies");
    mCw1El.textContent = cw1.toFixed(3);
    mTlbEl.textContent = tlb2.toFixed(3);
    mBiEl.textContent = biL2.toFixed(4);

    renderEnergyOnly();

    renderPersistenceDiagramOverlay(pdSvg, phRes.sub1, phRes.sub2, { width: 340, height: 265, maxVal: 10 });
    renderCdfChartSvg(
      cdfSvg,
      tauGrid,
      [
        { values: cdfA, color: "#2563eb", width: 2.3, label: "Flow A (8,7,9,6)" },
        { values: cdfB, color: "#dc2626", width: 2.3, dash: "5 3", label: `Flow B (W₁=${cw1.toFixed(3)})` },
      ],
      { width: 380, height: 265, shadeBetween: [cdfA, cdfB] }
    );

    const diffImg = new Float64Array(biA.img.length);
    for (let i = 0; i < diffImg.length; i++) diffImg[i] = biB.img[i] - biA.img[i];
    renderBarrierImageSvg(
      diffSvg,
      { img: diffImg, res: biA.res, maxDh: 10, maxEb: 10 },
      { width: 360, height: 265, diverging: true }
    );
  }

  // Controls
  energySlider.addEventListener("input", () => {
    energyE = parseFloat(energySlider.value);
    renderEnergyOnly();
  });

  document.querySelectorAll("[data-fw-e]").forEach((btn) => {
    btn.addEventListener("click", () => {
      energyE = parseFloat(btn.getAttribute("data-fw-e"));
      energySlider.value = String(energyE);
      renderEnergyOnly();
    });
  });

  sSliders.forEach((sl, idx) => {
    sl.addEventListener("input", () => {
      saddlesB[idx] = parseFloat(sl.value);
      sVals[idx].textContent = saddlesB[idx].toFixed(1);
      recomputeB();
    });
  });

  document.getElementById("fw-btn-swap").addEventListener("click", () => {
    saddlesB = [8.0, 9.0, 7.0, 6.0];
    sSliders.forEach((sl, i) => { sl.value = String(saddlesB[i]); sVals[i].textContent = saddlesB[i].toFixed(1); });
    energyE = 7.5;
    energySlider.value = "7.5";
    recomputeB();
  });

  document.getElementById("fw-btn-match").addEventListener("click", () => {
    saddlesB = [...saddlesA];
    sSliders.forEach((sl, i) => { sl.value = String(saddlesB[i]); sVals[i].textContent = saddlesB[i].toFixed(1); });
    recomputeB();
  });

  onLangChange(() => renderAll());

  recomputeB();

  return {
    onShow() {
      canvasA.resizeToDisplaySize();
      canvasB.resizeToDisplaySize();
      canvasA.bgDirty = true;
      canvasB.bgDirty = true;
      canvasA.render();
      canvasB.render();
    },
    onHide() {},
  };
}
