/** Synthetic velocity fields, FGW interpolation and ensemble barycenters. */

import {
  buildMeasuredReebGraph,
  coarsenMeasuredReeb,
  createGridDomain,
  extractReebVortexFeatures,
  linspace,
} from "./mpcot-core.js";
import { FlowCanvas } from "./canvas-flow.js";
import {
  renderBarrierImageSvg,
  renderCdfChartSvg,
  renderFlowAreaBarcode,
  renderHeightAreaDiagram,
  renderLineChartSvg,
  updateBarcodeHighlight,
} from "./charts-svg.js";
import { onLangChange, t } from "./i18n.js";

export function initFieldAndGeodesicLab(fieldData, geoBaryData) {
  // -------------------------------------------------------------------------
  // Part A: Synthetic wake and vortex velocity fields
  // -------------------------------------------------------------------------
  let fieldKey = "syntheticWake";
  let fieldMode = "hhd"; // 'hhd' | 'lsq'
  let fieldPruneFrac = 0.0025;
  let highlightArcId = null;

  const fieldSel = document.getElementById("field-dataset");
  const modeSel = document.getElementById("field-mode");
  const pruneSlider = document.getElementById("field-prune");
  const pruneValEl = document.getElementById("field-prune-val");
  const energyBarEl = document.getElementById("field-energy-bar");
  const energyLegendEl = document.getElementById("field-energy-legend");

  const fieldCanvas = new FlowCanvas(document.getElementById("field-canvas"), {
    colormap: "rdbu",
    showParticles: true,
    showQuiver: true,
    axisLabels: ["x", "y"],
  });
  const fieldBarSvg = document.getElementById("field-barcode-svg");
  const fieldDiagSvg = document.getElementById("field-diag-svg");

  const fieldCache = new Map();

  function getFieldPrepared(key, mode) {
    const ck = `${key}:${mode}`;
    if (fieldCache.has(ck)) return fieldCache.get(ck);
    const ds = fieldData[key];
    const domain = createGridDomain({
      ny: ds.ny,
      nx: ds.nx,
      x: Float64Array.from(ds.x),
      y: Float64Array.from(ds.y),
      adjacency: "pl-main",
      weights: "area",
    });
    const psi = Float64Array.from(ds[mode].psi);
    const u = Float64Array.from(ds.u);
    const v = Float64Array.from(ds.v);
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < psi.length; i++) {
      if (psi[i] < mn) mn = psi[i];
      if (psi[i] > mx) mx = psi[i];
    }
    const ptp = Math.max(mx - mn, 1e-6);
    const rgFull = buildMeasuredReebGraph(domain, psi);
    const features = extractReebVortexFeatures(rgFull);
    const res = { ds, domain, psi, u, v, ptp, rgFull, features };
    fieldCache.set(ck, res);
    return res;
  }

  function renderField() {
    const prep = getFieldPrepared(fieldKey, fieldMode);
    const pruneVol = fieldPruneFrac * prep.ptp;
    pruneValEl.textContent = fieldPruneFrac.toFixed(4);

    const { reeb: rgC } = coarsenMeasuredReeb(prep.rgFull, {
      minExcessVolume: pruneVol,
      maxArcs: 16,
    });

    // Percentages use input energy; HHD bar widths normalize to the component sum.
    const info = prep.ds[fieldMode];
    if (fieldMode === "hhd") {
      const pHam = info.hamRatio * 100;
      const pHarm = info.harmRatio * 100;
      const pGrad = info.gradRatio * 100;
      const total = Math.max(pHam + pHarm + pGrad, 1e-6);
      energyBarEl.innerHTML = `
        <div class="ebar-seg ebar-ham" style="width:${(pHam / total) * 100}%"></div>
        <div class="ebar-seg ebar-harm" style="width:${(pHarm / total) * 100}%"></div>
        <div class="ebar-seg ebar-grad" style="width:${(pGrad / total) * 100}%"></div>
      `;
      energyLegendEl.innerHTML = `
        <span><i class="dot dot-ham"></i>${t("fieldHam")}: <b>${pHam.toFixed(1)}%</b></span>
        <span><i class="dot dot-harm"></i>${t("fieldHarm")}: <b>${pHarm.toFixed(1)}%</b></span>
        <span><i class="dot dot-grad"></i>${t("fieldGrad")}: <b>${pGrad.toFixed(1)}%</b></span>
      `;
    } else {
      const pHam = info.hamRatio * 100;
      const pRes = info.resRatio * 100;
      energyBarEl.innerHTML = `
        <div class="ebar-seg ebar-ham" style="width:${pHam}%"></div>
        <div class="ebar-seg ebar-res" style="width:${pRes}%"></div>
      `;
      energyLegendEl.innerHTML = `
        <span><i class="dot dot-ham"></i>${t("fieldHam")} (ψ): <b>${pHam.toFixed(2)}%</b></span>
        <span><i class="dot dot-res"></i>${t("fieldRes")}: <b>${pRes.toFixed(2)}%</b></span>
      `;
    }

    fieldCanvas.setField({
      domain: prep.domain,
      values: prep.psi,
      u: prep.u,
      v: prep.v,
      reeb: rgC,
      colormap: "rdbu",
    });
    fieldCanvas.setHighlightArc(highlightArcId);

    renderFlowAreaBarcode(fieldBarSvg, rgC, {
      width: 440,
      height: 315,
      highlightArcId,
      yLabel: fieldMode === "hhd" ? "HHD Eddy ψ" : "Total Stream fn ψ",
      onHoverArc: (aid) => {
        highlightArcId = aid;
        fieldCanvas.setHighlightArc(aid);
        updateBarcodeHighlight(fieldBarSvg, aid);
      },
    });

    renderHeightAreaDiagram(fieldDiagSvg, prep.features, {
      width: 390,
      height: 315,
      pruneVolume: pruneVol,
      onHoverFeature: (f) => {
        if (f && rgC.vertexToArc && f.extremumVertex >= 0) {
          highlightArcId = rgC.vertexToArc[f.extremumVertex];
          fieldCanvas.setHighlightArc(highlightArcId);
          updateBarcodeHighlight(fieldBarSvg, highlightArcId);
        } else {
          highlightArcId = null;
          fieldCanvas.setHighlightArc(null);
          updateBarcodeHighlight(fieldBarSvg, null);
        }
      },
    });
  }

  fieldSel.addEventListener("change", () => {
    fieldKey = fieldSel.value;
    highlightArcId = null;
    renderField();
  });
  modeSel.addEventListener("change", () => {
    fieldMode = modeSel.value;
    highlightArcId = null;
    renderField();
  });
  pruneSlider.addEventListener("input", () => {
    fieldPruneFrac = parseFloat(pruneSlider.value);
    highlightArcId = null;
    renderField();
  });

  // -------------------------------------------------------------------------
  // Part B: FGW interpolation (Dipole -> Quadrupole)
  // -------------------------------------------------------------------------
  const geo = geoBaryData.geodesic;
  const tauGrid = Float64Array.from(geoBaryData.tauGrid);
  let lamIdx = 5; // lambda = 0.50 midpoint default
  let geoPlaying = false;
  let geoTimer = null;

  const lamSlider = document.getElementById("geo-lambda");
  const lamValEl = document.getElementById("geo-lambda-val");
  const geoPlayBtn = document.getElementById("geo-play");
  const geoCdfSvg = document.getElementById("geo-cdf-svg");
  const geoDistSvg = document.getElementById("geo-dist-svg");
  const geoBiSvg = document.getElementById("geo-bi-svg");
  const dipCanvas = new FlowCanvas(document.getElementById("geo-dip-canvas"), {
    colormap: "rdbu",
    showParticles: false,
    showAxes: false,
  });
  const quadCanvas = new FlowCanvas(document.getElementById("geo-quad-canvas"), {
    colormap: "rdbu",
    showParticles: false,
    showAxes: false,
  });

  const dom25 = createGridDomain({
    ny: geoBaryData.fieldN,
    nx: geoBaryData.fieldN,
    x: linspace(-2.5, 2.5, geoBaryData.fieldN, true),
    y: linspace(-2.5, 2.5, geoBaryData.fieldN, true),
  });
  dipCanvas.setField({ domain: dom25, values: Float64Array.from(geoBaryData.dipoleField), colorRange: [-1.6, 1.6] });
  quadCanvas.setField({ domain: dom25, values: Float64Array.from(geoBaryData.quadrupoleField), colorRange: [-1.6, 1.6] });

  function renderGeodesic() {
    const fr = geo.frames[lamIdx];
    lamValEl.textContent = `λ = ${fr.lambda.toFixed(2)}`;
    lamSlider.value = String(lamIdx);

    // Co-Orbit CDF morphing along geodesic
    const cdfSeries = [
      { values: geo.frames[0].cdf, color: "#2563eb", width: 1.7, opacity: 0.45, label: "Dipole (λ=0)" },
      { values: geo.frames[geo.frames.length - 1].cdf, color: "#dc2626", width: 1.7, opacity: 0.45, label: "Quadrupole (λ=1)" },
      { values: fr.cdf, color: "#7c3aed", width: 3.0, label: `Interpolant γ(λ=${fr.lambda.toFixed(2)})` },
    ];
    renderCdfChartSvg(geoCdfSvg, tauGrid, cdfSeries, { width: 410, height: 255 });

    // Distance progression chart
    renderLineChartSvg(geoDistSvg, {
      width: 410,
      height: 255,
      xMin: 0,
      xMax: 1,
      yMin: 0,
      yMax: geo.totalDistance * 1.12,
      xLabel: "Interpolation weight λ",
      yLabel: "FGW₂ distance",
      verticalCursor: fr.lambda,
      verticalLabel: `λ=${fr.lambda.toFixed(1)}`,
      series: [
        { label: "FGW₂ to dipole (estimated)", color: "#2563eb", points: geo.frames.map((f) => [f.lambda, f.distToDipole]) },
        { label: "FGW₂ to quadrupole (estimated)", color: "#dc2626", points: geo.frames.map((f) => [f.lambda, f.distToQuadrupole]) },
      ],
      onClickX: (xv) => {
        lamIdx = Math.max(0, Math.min(geo.frames.length - 1, Math.round(xv * (geo.frames.length - 1))));
        renderGeodesic();
      },
    });

    // Barrier image at current lambda
    renderBarrierImageSvg(
      geoBiSvg,
      {
        img: Float64Array.from(fr.barrierImage),
        res: geoBaryData.barrierRes,
        maxDh: geoBaryData.barrierMax,
        maxEb: geoBaryData.barrierMax,
      },
      { width: 360, height: 255, title: `Interpolated Barrier Image (λ = ${fr.lambda.toFixed(2)})` }
    );
  }

  function setGeoPlaying(next) {
    geoPlaying = next;
    geoPlayBtn.textContent = geoPlaying ? `⏸ ${t("btnPause")}` : `▶ ${t("btnPlay")}`;
    if (geoTimer) { clearInterval(geoTimer); geoTimer = null; }
    if (geoPlaying) {
      geoTimer = setInterval(() => {
        lamIdx = (lamIdx + 1) % geo.frames.length;
        renderGeodesic();
      }, 450);
    }
  }

  lamSlider.min = "0";
  lamSlider.max = String(geo.frames.length - 1);
  lamSlider.addEventListener("input", () => {
    setGeoPlaying(false);
    lamIdx = parseInt(lamSlider.value, 10);
    renderGeodesic();
  });
  geoPlayBtn.addEventListener("click", () => setGeoPlaying(!geoPlaying));

  // -------------------------------------------------------------------------
  // Part C: FGW Barycenter Denoising
  // -------------------------------------------------------------------------
  const bary = geoBaryData.barycenter;
  const baryCdfSvg = document.getElementById("bary-cdf-svg");
  const baryStatsEl = document.getElementById("bary-stats");

  function renderBarycenter() {
    const series = [
      ...bary.noisyCdfs.map((c, idx) => ({
        values: c,
        color: "#94a3b8",
        width: 1.0,
        opacity: 0.52,
        label: idx === 0 ? "10 noisy+2-spike flows" : null,
      })),
      { values: bary.cleanCdf, color: "#0f172a", width: 2.5, label: "Clean ground truth" },
      { values: bary.baryCdf, color: "#dc2626", width: 2.6, dash: "5 3", label: "FGW Barycenter (mean)" },
    ];
    renderCdfChartSvg(baryCdfSvg, tauGrid, series, { width: 470, height: 265 });
    baryStatsEl.innerHTML =
      `Bounded FGW₂ → Clean: <b>${bary.baryDistFgw.toFixed(4)}</b> (vs noisy mean ${bary.meanNoisyDistFgw.toFixed(4)}) &nbsp;·&nbsp; ` +
      `Co-Orbit W₁: <b>${bary.baryDistW1.toFixed(4)}</b> (vs ${bary.meanNoisyDistW1.toFixed(4)})`;
  }

  onLangChange(() => {
    geoPlayBtn.textContent = geoPlaying ? `⏸ ${t("btnPause")}` : `▶ ${t("btnPlay")}`;
    renderField();
    renderBarycenter();
  });

  renderField();
  geoPlayBtn.textContent = `▶ ${t("btnPlay")}`;
  renderGeodesic();
  renderBarycenter();

  return {
    onShow() {
      fieldCanvas.resizeToDisplaySize();
      fieldCanvas.bgDirty = true;
      fieldCanvas.render();
      fieldCanvas.start();
      dipCanvas.resizeToDisplaySize();
      dipCanvas.bgDirty = true;
      dipCanvas.render();
      quadCanvas.resizeToDisplaySize();
      quadCanvas.bgDirty = true;
      quadCanvas.render();
    },
    onHide() {
      setGeoPlaying(false);
      fieldCanvas.stop();
    },
  };
}
