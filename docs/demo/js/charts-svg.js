/**
 * Publication-Grade Interactive SVG Visualizations for Measured PCOT:
 *  - Flow-Area Barcode (linked ribbons, area % pills, saddle dashed connectors, live h-slice drag)
 *  - Height (dh) x Effective Core Area (A_eff) PCOT Diagram (hyperbola V contours, 4 regimes)
 *  - 2D Barrier Image & Signed Difference Heatmap
 *  - Co-Orbit Area CDF Comparison Plot
 *  - Overlaid Ordinary H0 Persistence Diagrams
 *  - General Scientific Line Chart (Log-Y spike sweep, 1-Lipschitz cone, dual-axis merger peak)
 *  - Interactive FGW Vortex Core Tracking Timeline
 */

import { layoutFlowAreaBarcode } from "./mpcot-core.js";
import { ROLE_COLORS, sampleColormap } from "./canvas-flow.js";
import { t } from "./i18n.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function fmt(x, d = 2) {
  if (!Number.isFinite(x)) return "—";
  if (Math.abs(x) < 1e-9) return "0";
  if (Math.abs(x) >= 100) return x.toFixed(0);
  if (Math.abs(x) < 0.01) return x.toExponential(1);
  return Number(x.toFixed(d)).toString();
}

function niceTicks(lo, hi, count = 5) {
  if (hi <= lo) return [lo];
  const span = hi - lo;
  const rawStep = span / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm <= 1.5 ? 1 : norm <= 3 ? 2 : norm <= 7 ? 5 : 10) * mag;
  const start = Math.ceil(lo / step) * step;
  const ticks = [];
  for (let v = start; v <= hi + 1e-9 * step; v += step) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : v);
  }
  return ticks.length ? ticks : [lo, hi];
}

// ---------------------------------------------------------------------------
// 1. Flow-Area Barcode (Interactive Violin / Ribbon Reeb Barcode)
// ---------------------------------------------------------------------------

export function renderFlowAreaBarcode(
  svg,
  rg,
  {
    width = 480,
    height = 350,
    highlightArcId = null,
    sliceLevel = null,
    extraHorizontalLine = null,
    extraHorizontalLabel = null,
    fixedYRange = null,
    onHoverArc = null,
    onSliceChange = null,
    yLabel = "h",
  } = {}
) {
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const layout = layoutFlowAreaBarcode(rg, { nProfileBins: 28, maxHalfWidth: 0.4 });
  const { ribbons, connectors, betti1 } = layout;
  const nArcs = Math.max(1, ribbons.length);

  const yLoRaw = fixedYRange ? fixedYRange[0] : layout.hMin;
  const yHiRaw = fixedYRange ? fixedYRange[1] : layout.hMax;
  const yPad = 0.07 * Math.max(yHiRaw - yLoRaw, 1e-6);
  const yLo = yLoRaw - yPad;
  const yHi = yHiRaw + yPad;

  const pad = { left: 48, right: 18, top: 26, bottom: 34 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;

  const laneToX = (lane) => pad.left + ((lane + 0.5) / nArcs) * pw;
  const laneScale = pw / nArcs;
  const hToY = (h) => pad.top + (1 - (h - yLo) / (yHi - yLo)) * ph;
  const yToH = (py) => yLo + (1 - (py - pad.top) / ph) * (yHi - yLo);

  // Grid & Y-axis ticks
  const gGrid = el("g");
  for (const tk of niceTicks(yLoRaw, yHiRaw, 5)) {
    const py = hToY(tk);
    if (py < pad.top - 4 || py > pad.top + ph + 4) continue;
    gGrid.appendChild(
      el("line", { x1: pad.left, y1: py, x2: pad.left + pw, y2: py, stroke: "#e2e8f0", "stroke-width": 1 })
    );
    gGrid.appendChild(
      el("text", { x: pad.left - 7, y: py + 3.5, "text-anchor": "end", fill: "#64748b", "font-size": 10.5, class: "mono-tick" }, fmt(tk, 2))
    );
  }
  svg.appendChild(gGrid);

  // Frame
  svg.appendChild(
    el("rect", { x: pad.left, y: pad.top, width: pw, height: ph, fill: "none", stroke: "#cbd5e1", "stroke-width": 1 })
  );

  // Cycle badge cleanly above top frame border when beta_1 >= 1
  if (betti1 > 0) {
    const badgeG = el("g");
    badgeG.appendChild(
      el("rect", {
        x: pad.left + pw - 92,
        y: 3,
        width: 92,
        height: 19,
        rx: 9.5,
        fill: "#f3e8ff",
        stroke: "#9333ea",
        "stroke-width": 1,
      })
    );
    badgeG.appendChild(
      el(
        "text",
        {
          x: pad.left + pw - 46,
          y: 16,
          "text-anchor": "middle",
          fill: "#6b21a8",
          "font-size": 10,
          "font-weight": 700,
        },
        `Reeb β₁ = ${betti1}`
      )
    );
    svg.appendChild(badgeG);
  }

  // Saddle horizontal dashed connectors
  const gConn = el("g");
  for (const c of connectors) {
    const py = hToY(c.height);
    const x1 = laneToX(c.minLane);
    const x2 = laneToX(c.maxLane);
    gConn.appendChild(
      el("line", {
        x1,
        y1: py,
        x2,
        y2: py,
        stroke: "#475569",
        "stroke-dasharray": "4 3",
        "stroke-width": 1.25,
        opacity: 0.78,
      })
    );
    for (const ln of c.lanes) {
      gConn.appendChild(
        el("circle", { cx: laneToX(ln), cy: py, r: 3.1, fill: "#1e293b", stroke: "#ffffff", "stroke-width": 0.8 })
      );
    }
  }
  svg.appendChild(gConn);

  // Ribbons
  const gRibbons = el("g");
  for (const rb of ribbons) {
    const cx = laneToX(rb.lane);
    const col = ROLE_COLORS[rb.role] || ROLE_COLORS.shared;
    const isHi = highlightArcId === rb.arcId;
    const dimmed = highlightArcId !== null && !isHi;

    const leftPts = [];
    const rightPts = [];
    const maxPxHW = Math.min(28, laneScale * 0.43);
    for (let i = 0; i < rb.hs.length; i++) {
      const py = hToY(rb.hs[i]);
      const pxHW = Math.max(1.3, (rb.hw[i] / 0.4) * maxPxHW);
      leftPts.push(`${(cx - pxHW).toFixed(1)},${py.toFixed(1)}`);
      rightPts.push(`${(cx + pxHW).toFixed(1)},${py.toFixed(1)}`);
    }
    rightPts.reverse();
    const polyD = `M ${leftPts.join(" L ")} L ${rightPts.join(" L ")} Z`;

    const rgGroup = el("g", {
      class: "barcode-ribbon",
      "data-arc-id": rb.arcId,
      "data-base-color": col,
      style: `cursor:pointer; opacity:${dimmed ? 0.25 : 1}; transition: opacity 110ms;`,
    });

    // Invisible wide hit area for effortless hovering on hair-thin spike needles!
    rgGroup.appendChild(
      el("rect", {
        x: cx - Math.max(9, laneScale * 0.44),
        y: hToY(rb.h1) - 4,
        width: Math.max(18, laneScale * 0.88),
        height: Math.max(10, hToY(rb.h0) - hToY(rb.h1) + 8),
        fill: "transparent",
      })
    );

    rgGroup.appendChild(
      el("path", {
        class: "ribbon-body",
        d: polyD,
        fill: col,
        "fill-opacity": isHi ? 0.88 : 0.65,
        stroke: isHi ? "#0f172a" : col,
        "stroke-width": isHi ? 2.1 : 1.0,
      })
    );
    rgGroup.appendChild(
      el("line", {
        x1: cx,
        y1: hToY(rb.h0),
        x2: cx,
        y2: hToY(rb.h1),
        stroke: "#0f172a",
        "stroke-width": 0.7,
        opacity: 0.4,
      })
    );

    // Leaf markers (square if touching boundary, circle for min, triangle for max)
    if (rb.loIsLeaf) {
      const py = hToY(rb.h0);
      if (rb.loBoundary) {
        rgGroup.appendChild(
          el("rect", { x: cx - 3.8, y: py - 3.8, width: 7.6, height: 7.6, fill: col, stroke: "#0f172a", "stroke-width": 1.1 })
        );
      } else {
        rgGroup.appendChild(
          el("circle", { cx, cy: py, r: 4.1, fill: col, stroke: "#0f172a", "stroke-width": 1.1 })
        );
      }
    }
    if (rb.hiIsLeaf) {
      const py = hToY(rb.h1);
      if (rb.hiBoundary) {
        rgGroup.appendChild(
          el("rect", { x: cx - 3.8, y: py - 3.8, width: 7.6, height: 7.6, fill: col, stroke: "#0f172a", "stroke-width": 1.1 })
        );
      } else {
        rgGroup.appendChild(
          el("polygon", {
            points: `${cx},${py - 4.8} ${cx - 4.4},${py + 3.4} ${cx + 4.4},${py + 3.4}`,
            fill: col,
            stroke: "#0f172a",
            "stroke-width": 1.1,
          })
        );
      }
    }

    // Area % pill badge (avoid horizontal collision when many lanes are tightly packed)
    const minAreaForPill = laneScale < 21 ? 0.055 : 0.028;
    if (rb.area >= minAreaForPill && hToY(rb.h0) - hToY(rb.h1) >= 13) {
      const yMid = hToY(0.5 * (rb.h0 + rb.h1));
      const pct = `${Math.round(rb.area * 100)}%`;
      const compact = laneScale < 26;
      const bw = compact ? (pct.length >= 3 ? 23 : 18) : (pct.length >= 3 ? 28 : 22);
      const bh = compact ? 13 : 15;
      rgGroup.appendChild(
        el("rect", {
          x: cx - bw / 2,
          y: yMid - bh / 2,
          width: bw,
          height: bh,
          rx: 3.5,
          fill: "rgba(15, 23, 42, 0.74)",
        })
      );
      rgGroup.appendChild(
        el(
          "text",
          {
            x: cx,
            y: yMid + (compact ? 2.8 : 3.4),
            "text-anchor": "middle",
            fill: "#ffffff",
            "font-size": compact ? 8.2 : 9.5,
            "font-weight": 700,
          },
          pct
        )
      );
    }

    // Tooltip title
    const roleLabel = rb.role === "min" ? "CCW Min" : rb.role === "max" ? "CW Max" : "Shared";
    rgGroup.appendChild(
      el(
        "title",
        {},
        `b${rb.lane} (${roleLabel}) · h ∈ [${rb.h0.toFixed(2)}, ${rb.h1.toFixed(2)}] · Δh = ${rb.dh.toFixed(2)} · Area = ${(
          rb.area * 100
        ).toFixed(2)}%`
      )
    );

    if (onHoverArc) {
      rgGroup.addEventListener("mouseenter", () => onHoverArc(rb.arcId, rb));
      rgGroup.addEventListener("mouseleave", () => onHoverArc(null, null));
    }

    // X-axis lane label
    if (nArcs <= 18 || rb.lane % 2 === 0) {
      gRibbons.appendChild(
        el(
          "text",
          {
            x: cx,
            y: pad.top + ph + 14,
            "text-anchor": "middle",
            fill: isHi ? "#0f172a" : "#64748b",
            "font-size": nArcs > 14 ? 8.5 : 10,
            "font-weight": isHi ? 700 : 400,
          },
          `b${rb.lane}`
        )
      );
    }

    gRibbons.appendChild(rgGroup);
  }
  svg.appendChild(gRibbons);

  // Extra reference line (e.g., E = 7.5 in 5-Well Lab)
  if (extraHorizontalLine !== null && extraHorizontalLine >= yLo && extraHorizontalLine <= yHi) {
    const py = hToY(extraHorizontalLine);
    svg.appendChild(
      el("line", {
        x1: pad.left,
        y1: py,
        x2: pad.left + pw,
        y2: py,
        stroke: "#ef4444",
        "stroke-width": 2.0,
        "stroke-dasharray": "5 3",
      })
    );
    if (extraHorizontalLabel) {
      svg.appendChild(
        el("rect", { x: pad.left + 4, y: py - 15, width: 54, height: 14, rx: 3, fill: "#ef4444" })
      );
      svg.appendChild(
        el(
          "text",
          { x: pad.left + 31, y: py - 5, "text-anchor": "middle", fill: "#fff", "font-size": 9.5, "font-weight": 700 },
          extraHorizontalLabel
        )
      );
    }
  }

  // Interactive height slice line
  if (sliceLevel !== null && sliceLevel >= yLo && sliceLevel <= yHi) {
    const py = hToY(sliceLevel);
    const activeCount = ribbons.filter((r) => sliceLevel >= r.h0 && sliceLevel <= r.h1).length;
    svg.appendChild(
      el("line", {
        x1: pad.left,
        y1: py,
        x2: pad.left + pw,
        y2: py,
        stroke: "#d97706",
        "stroke-width": 2.2,
      })
    );
    const pillTxt = `h=${sliceLevel.toFixed(2)} (${activeCount})`;
    const pwPill = pillTxt.length * 6.2 + 10;
    svg.appendChild(
      el("rect", {
        x: pad.left + pw - pwPill - 4,
        y: Math.max(pad.top + 2, py - 16),
        width: pwPill,
        height: 15,
        rx: 4,
        fill: "#d97706",
      })
    );
    svg.appendChild(
      el(
        "text",
        {
          x: pad.left + pw - pwPill / 2 - 4,
          y: Math.max(pad.top + 12.5, py - 5.5),
          "text-anchor": "middle",
          fill: "#ffffff",
          "font-size": 9.5,
          "font-weight": 700,
        },
        pillTxt
      )
    );
  }

  // Axis titles
  svg.appendChild(
    el(
      "text",
      {
        x: 13,
        y: pad.top + ph / 2,
        transform: `rotate(-90 13 ${pad.top + ph / 2})`,
        "text-anchor": "middle",
        fill: "#334155",
        "font-size": 11,
        "font-weight": 600,
      },
      yLabel
    )
  );
  svg.appendChild(
    el(
      "text",
      {
        x: pad.left + pw / 2,
        y: height - 4,
        "text-anchor": "middle",
        fill: "#475569",
        "font-size": 10.5,
      },
      "Orbit bands (width ∝ √(dν/dh))"
    )
  );

  // Drag vertically on SVG to interactively scrub height slice h
  if (onSliceChange) {
    let dragging = false;
    const updateFromEvt = (evt) => {
      const rect = svg.getBoundingClientRect();
      const sy = ((evt.clientY - rect.top) / rect.height) * height;
      const hVal = Math.max(yLoRaw, Math.min(yHiRaw, yToH(sy)));
      onSliceChange(hVal);
    };
    svg.onpointerdown = (evt) => {
      dragging = true;
      svg.setPointerCapture(evt.pointerId);
      updateFromEvt(evt);
    };
    svg.onpointermove = (evt) => {
      if (dragging) updateFromEvt(evt);
    };
    svg.onpointerup = () => { dragging = false; };
  }
}

export function updateBarcodeHighlight(svg, highlightArcId) {
  svg.querySelectorAll(".barcode-ribbon").forEach((g) => {
    const aid = Number(g.getAttribute("data-arc-id"));
    const col = g.getAttribute("data-base-color") || "#2563eb";
    const isHi = highlightArcId !== null && aid === highlightArcId;
    const dimmed = highlightArcId !== null && !isHi;
    g.style.opacity = dimmed ? "0.24" : "1";
    const body = g.querySelector(".ribbon-body");
    if (body) {
      body.setAttribute("fill-opacity", isHi ? "0.88" : "0.65");
      body.setAttribute("stroke", isHi ? "#0f172a" : col);
      body.setAttribute("stroke-width", isHi ? "2.1" : "1.0");
    }
  });
}

// ---------------------------------------------------------------------------
// 2. Height (dh) x Effective Core Area (A_eff) PCOT Diagram
// ---------------------------------------------------------------------------

export function renderHeightAreaDiagram(
  svg,
  features,
  {
    width = 430,
    height = 350,
    pruneVolume = 0.0,
    capScale = null,
    highlightArcId = null,
    onHoverFeature = null,
  } = {}
) {
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const pad = { left: 52, right: 16, top: 18, bottom: 36 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;

  if (!features || features.length === 0) {
    svg.appendChild(el("text", { x: width / 2, y: height / 2, "text-anchor": "middle", fill: "#64748b", "font-size": 12 }, "No leaf features"));
    return;
  }

  const maxDh = Math.max(...features.map((f) => f.dh), 0.1) * 1.15;
  const maxA = Math.max(...features.map((f) => f.effectiveArea), 0.05) * 1.24;

  const toX = (dh) => pad.left + (dh / maxDh) * pw;
  const toY = (a) => pad.top + (1 - a / maxA) * ph;

  // Clip region for hyperbolas
  const clipId = `ha-clip-${Math.random().toString(36).slice(2, 8)}`;
  const defs = el("defs");
  const cp = el("clipPath", { id: clipId });
  cp.appendChild(el("rect", { x: pad.left, y: pad.top, width: pw, height: ph }));
  defs.appendChild(cp);
  svg.appendChild(defs);

  // Subtle quadrant annotations
  const gReg = el("g", { opacity: 0.72 });
  gReg.appendChild(el("text", { x: pad.left + 8, y: pad.top + 15, fill: "#64748b", "font-size": 9.5, "font-style": "italic" }, t("regimeShallow")));
  gReg.appendChild(el("text", { x: pad.left + pw - 8, y: pad.top + 15, "text-anchor": "end", fill: "#0f766e", "font-size": 9.5, "font-weight": 600 }, t("regimeLarge")));
  gReg.appendChild(el("text", { x: pad.left + pw - 8, y: pad.top + ph - 8, "text-anchor": "end", fill: "#b45309", "font-size": 9.5, "font-weight": 600 }, t("regimeSpike")));
  svg.appendChild(gReg);

  // Grid & axes
  for (const tk of niceTicks(0, maxDh, 5)) {
    const px = toX(tk);
    svg.appendChild(el("line", { x1: px, y1: pad.top, x2: px, y2: pad.top + ph, stroke: "#e2e8f0" }));
    svg.appendChild(el("text", { x: px, y: pad.top + ph + 14, "text-anchor": "middle", fill: "#64748b", "font-size": 10 }, fmt(tk, 2)));
  }
  for (const tk of niceTicks(0, maxA, 5)) {
    const py = toY(tk);
    svg.appendChild(el("line", { x1: pad.left, y1: py, x2: pad.left + pw, y2: py, stroke: "#e2e8f0" }));
    svg.appendChild(
      el("text", { x: pad.left - 7, y: py + 3.5, "text-anchor": "end", fill: "#64748b", "font-size": 10 }, `${(tk * 100).toFixed(0)}%`)
    );
  }
  svg.appendChild(el("rect", { x: pad.left, y: pad.top, width: pw, height: ph, fill: "none", stroke: "#cbd5e1" }));

  // Constant Excess-Volume hyperbolas V = dh * A_eff
  const gHyp = el("g", { "clip-path": `url(#${clipId})` });
  const guideVols = [];
  if (pruneVolume > 0) guideVols.push({ v: pruneVolume, primary: true });
  const posVols = features.map((f) => f.excessVolume).filter((v) => v > 0).sort((a, b) => a - b);
  if (posVols.length) {
    for (const q of [0.5, 0.85]) {
      const vq = posVols[Math.min(posVols.length - 1, Math.floor(q * posVols.length))];
      if (vq > 0 && (pruneVolume <= 0 || Math.abs(vq - pruneVolume) > 0.18 * vq)) {
        guideVols.push({ v: vq, primary: false });
      }
    }
  }

  for (const gv of guideVols) {
    const pts = [];
    for (let s = 1; s <= 90; s++) {
      const dh = (s / 90) * maxDh;
      const effA = gv.v / dh;
      if (effA <= maxA * 1.6) pts.push(`${toX(dh).toFixed(1)},${toY(effA).toFixed(1)}`);
    }
    if (pts.length > 1) {
      if (gv.primary) {
        // Shaded pruning region below hyperbola!
        const areaPath = `M ${toX(0).toFixed(1)},${toY(maxA).toFixed(1)} L ${pts.join(" L ")} L ${toX(maxDh).toFixed(1)},${toY(0).toFixed(1)} L ${toX(0).toFixed(1)},${toY(0).toFixed(1)} Z`;
        gHyp.appendChild(el("path", { d: areaPath, fill: "#f59e0b", "fill-opacity": 0.08 }));
      }
      gHyp.appendChild(
        el("polyline", {
          points: pts.join(" "),
          fill: "none",
          stroke: gv.primary ? "#d97706" : "#94a3b8",
          "stroke-width": gv.primary ? 1.8 : 1.0,
          "stroke-dasharray": gv.primary ? "5 3" : "2 3",
        })
      );
      const labelDh = maxDh * 0.56;
      const labelA = gv.v / labelDh;
      const ly = toY(labelA) - 4;
      if (labelA > 0.04 * maxA && labelA < 0.88 * maxA && ly < pad.top + ph - 26) {
        gHyp.appendChild(
          el(
            "text",
            {
              x: toX(labelDh),
              y: ly,
              fill: gv.primary ? "#b45309" : "#64748b",
              "font-size": 9.5,
              "font-weight": gv.primary ? 700 : 400,
            },
            `V=${fmt(gv.v, 3)}`
          )
        );
      }
    }
  }
  svg.appendChild(gHyp);

  // Feature points
  const gPts = el("g");
  let spikeLabelIdx = 0;
  for (const f of features) {
    const cx = toX(f.dh);
    const cy = toY(f.effectiveArea);
    const col = f.sign < 0 ? ROLE_COLORS.min : ROLE_COLORS.max;
    const scoreV = capScale !== null && f.boundedVolume !== undefined ? f.boundedVolume : f.excessVolume;
    const isPruned = pruneVolume > 0 && scoreV <= pruneVolume;
    const isSpike = f.effectiveArea < 0.005 && f.dh > 0.25 * maxDh;
    const isHi = highlightArcId !== null && f.origArcId === highlightArcId;

    const grp = el("g", { style: "cursor:pointer;" });
    if (isHi) {
      grp.appendChild(el("circle", { cx, cy, r: 11, fill: col, "fill-opacity": 0.18, stroke: col, "stroke-width": 1.6 }));
    }
    if (f.sign > 0) {
      const r = isPruned ? 5.2 : 6.4;
      grp.appendChild(
        el("polygon", {
          points: `${cx},${cy - r} ${cx - r},${cy + r * 0.85} ${cx + r},${cy + r * 0.85}`,
          fill: isPruned ? "#ffffff" : col,
          stroke: col,
          "stroke-width": isPruned ? 2.0 : 1.2,
        })
      );
    } else {
      grp.appendChild(
        el("circle", {
          cx,
          cy,
          r: isPruned ? 4.8 : 6.0,
          fill: isPruned ? "#ffffff" : col,
          stroke: col,
          "stroke-width": isPruned ? 2.0 : 1.2,
        })
      );
    }
    if (isSpike) {
      const labelY = Math.min(pad.top + ph - 24, cy - 22) - spikeLabelIdx * 14;
      spikeLabelIdx++;
      grp.appendChild(
        el("line", { x1: cx, y1: cy - 6, x2: cx - 4, y2: labelY + 3, stroke: "#059669", "stroke-width": 0.9, opacity: 0.7 })
      );
      grp.appendChild(
        el(
          "text",
          {
            x: cx - 6,
            y: labelY,
            "text-anchor": "end",
            fill: "#059669",
            "font-size": 9.3,
            "font-weight": 700,
          },
          `spike (${(f.effectiveArea * 100).toFixed(2)}%)`
        )
      );
    }
    grp.appendChild(
      el(
        "title",
        {},
        `${f.sign < 0 ? "CCW Min" : "CW Max"} · Δh=${f.dh.toFixed(3)} · A_eff=${(f.effectiveArea * 100).toFixed(2)}% · V=${f.excessVolume.toFixed(
          4
        )}${isPruned ? " [pruned]" : ""}`
      )
    );
    if (onHoverFeature) {
      grp.addEventListener("mouseenter", () => onHoverFeature(f));
      grp.addEventListener("mouseleave", () => onHoverFeature(null));
    }
    gPts.appendChild(grp);
  }
  svg.appendChild(gPts);

  // Axis labels
  svg.appendChild(
    el("text", { x: pad.left + pw / 2, y: height - 5, "text-anchor": "middle", fill: "#334155", "font-size": 11, "font-weight": 600 }, "Height persistence Δh (flux)")
  );
  svg.appendChild(
    el(
      "text",
      {
        x: 13,
        y: pad.top + ph / 2,
        transform: `rotate(-90 13 ${pad.top + ph / 2})`,
        "text-anchor": "middle",
        fill: "#334155",
        "font-size": 11,
        "font-weight": 600,
      },
      "Effective core area A_eff = V / Δh"
    )
  );
}

// ---------------------------------------------------------------------------
// 3. 2D Barrier Image & Difference Heatmap
// ---------------------------------------------------------------------------

export function renderBarrierImageSvg(
  svg,
  { img, res, maxDh, maxEb },
  { width = 400, height = 320, diverging = false, title = null } = {}
) {
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const pad = { left: 48, right: 16, top: title ? 26 : 16, bottom: 36 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;

  let vMax = 1e-9;
  for (let i = 0; i < img.length; i++) {
    const a = Math.abs(img[i]);
    if (a > vMax) vMax = a;
  }

  const cw = pw / res;
  const ch = ph / res;
  const gCells = el("g");
  for (let ix = 0; ix < res; ix++) {
    for (let iy = 0; iy < res; iy++) {
      const val = img[ix * res + iy];
      const tNorm = diverging ? 0.5 + 0.5 * (val / vMax) : val / vMax;
      const [r, g, b] = sampleColormap(diverging ? "rdbu" : "magma", tNorm);
      gCells.appendChild(
        el("rect", {
          x: (pad.left + ix * cw).toFixed(2),
          y: (pad.top + (res - 1 - iy) * ch).toFixed(2),
          width: (cw + 0.45).toFixed(2),
          height: (ch + 0.45).toFixed(2),
          fill: `rgb(${r},${g},${b})`,
        })
      );
    }
  }
  svg.appendChild(gCells);
  svg.appendChild(el("rect", { x: pad.left, y: pad.top, width: pw, height: ph, fill: "none", stroke: "#cbd5e1" }));

  for (let k = 0; k <= 4; k++) {
    const f = k / 4;
    svg.appendChild(
      el("text", { x: pad.left + f * pw, y: pad.top + ph + 14, "text-anchor": "middle", fill: "#64748b", "font-size": 10 }, fmt(f * maxDh, 1))
    );
    svg.appendChild(
      el("text", { x: pad.left - 7, y: pad.top + (1 - f) * ph + 3.5, "text-anchor": "end", fill: "#64748b", "font-size": 10 }, fmt(f * maxEb, 1))
    );
  }
  if (title) {
    svg.appendChild(el("text", { x: pad.left + pw / 2, y: 15, "text-anchor": "middle", fill: "#0f172a", "font-size": 11.5, "font-weight": 700 }, title));
  }
  svg.appendChild(
    el("text", { x: pad.left + pw / 2, y: height - 5, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, "|h(x) − h(y)|")
  );
  svg.appendChild(
    el(
      "text",
      {
        x: 13,
        y: pad.top + ph / 2,
        transform: `rotate(-90 13 ${pad.top + ph / 2})`,
        "text-anchor": "middle",
        fill: "#334155",
        "font-size": 10.5,
        "font-weight": 600,
      },
      "Excess barrier E_f = w_f − |Δh|"
    )
  );
}

// ---------------------------------------------------------------------------
// 4. Co-Orbit CDF Comparison Chart
// ---------------------------------------------------------------------------

export function renderCdfChartSvg(
  svg,
  tauGrid,
  seriesList,
  { width = 400, height = 270, shadeBetween = null, xLabel = "Band-span threshold τ", yLabel = "Co-orbit prob. C_f(τ)" } = {}
) {
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const pad = { left: 48, right: 16, top: 18, bottom: 36 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;

  const xMax = tauGrid[tauGrid.length - 1] || 1;
  const toX = (v) => pad.left + (v / xMax) * pw;
  const toY = (v) => pad.top + (1 - v) * ph;

  for (let k = 0; k <= 4; k++) {
    const f = k / 4;
    const py = pad.top + (1 - f) * ph;
    const px = pad.left + f * pw;
    svg.appendChild(el("line", { x1: pad.left, y1: py, x2: pad.left + pw, y2: py, stroke: "#e2e8f0" }));
    svg.appendChild(el("line", { x1: px, y1: pad.top, x2: px, y2: pad.top + ph, stroke: "#e2e8f0" }));
    svg.appendChild(el("text", { x: px, y: pad.top + ph + 14, "text-anchor": "middle", fill: "#64748b", "font-size": 10 }, fmt(f * xMax, 1)));
    svg.appendChild(el("text", { x: pad.left - 7, y: py + 3.5, "text-anchor": "end", fill: "#64748b", "font-size": 10 }, f.toFixed(2)));
  }
  svg.appendChild(el("rect", { x: pad.left, y: pad.top, width: pw, height: ph, fill: "none", stroke: "#cbd5e1" }));

  if (shadeBetween && shadeBetween.length === 2) {
    const [yA, yB] = shadeBetween;
    const top = [];
    const bot = [];
    for (let i = 0; i < tauGrid.length; i++) {
      top.push(`${toX(tauGrid[i]).toFixed(1)},${toY(yA[i]).toFixed(1)}`);
      bot.push(`${toX(tauGrid[i]).toFixed(1)},${toY(yB[i]).toFixed(1)}`);
    }
    bot.reverse();
    svg.appendChild(
      el("path", { d: `M ${top.join(" L ")} L ${bot.join(" L ")} Z`, fill: "#64748b", "fill-opacity": 0.2 })
    );
  }

  for (const s of seriesList) {
    const pts = [];
    for (let i = 0; i < tauGrid.length; i++) {
      pts.push(`${toX(tauGrid[i]).toFixed(1)},${toY(s.values[i]).toFixed(1)}`);
    }
    svg.appendChild(
      el("polyline", {
        points: pts.join(" "),
        fill: "none",
        stroke: s.color,
        "stroke-width": s.width ?? 2.2,
        "stroke-dasharray": s.dash ?? null,
        opacity: s.opacity ?? 1,
      })
    );
  }

  // Legend (bottom-right)
  const legendItems = seriesList.filter((s) => s.label);
  if (legendItems.length) {
    const lh = legendItems.length * 16 + 10;
    const lw = 152;
    const lx = pad.left + pw - lw - 6;
    const ly = pad.top + ph - lh - 6;
    svg.appendChild(el("rect", { x: lx, y: ly, width: lw, height: lh, rx: 6, fill: "rgba(255,255,255,0.92)", stroke: "#e2e8f0" }));
    legendItems.forEach((s, idx) => {
      const y = ly + 13 + idx * 16;
      svg.appendChild(el("line", { x1: lx + 8, y1: y, x2: lx + 26, y2: y, stroke: s.color, "stroke-width": s.width ?? 2.2, "stroke-dasharray": s.dash ?? null }));
      svg.appendChild(el("text", { x: lx + 31, y: y + 3.5, fill: "#1e293b", "font-size": 10 }, s.label));
    });
  }

  svg.appendChild(el("text", { x: pad.left + pw / 2, y: height - 5, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, xLabel));
  svg.appendChild(
    el("text", { x: 13, y: pad.top + ph / 2, transform: `rotate(-90 13 ${pad.top + ph / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, yLabel)
  );
}

// ---------------------------------------------------------------------------
// 5. Overlaid Ordinary H0 Persistence Diagrams (5-Well Lab)
// ---------------------------------------------------------------------------

export function renderPersistenceDiagramOverlay(svg, pdA, pdB, { width = 340, height = 270, maxVal = 10 } = {}) {
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const pad = { left: 46, right: 18, top: 22, bottom: 36 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;

  const toX = (v) => pad.left + (v / maxVal) * pw;
  const toY = (v) => pad.top + (1 - v / maxVal) * ph;

  for (let k = 0; k <= 5; k++) {
    const v = (k / 5) * maxVal;
    const px = toX(v), py = toY(v);
    svg.appendChild(el("line", { x1: pad.left, y1: py, x2: pad.left + pw, y2: py, stroke: "#e2e8f0" }));
    svg.appendChild(el("line", { x1: px, y1: pad.top, x2: px, y2: pad.top + ph, stroke: "#e2e8f0" }));
    svg.appendChild(el("text", { x: px, y: pad.top + ph + 14, "text-anchor": "middle", fill: "#64748b", "font-size": 10 }, fmt(v, 0)));
    svg.appendChild(el("text", { x: pad.left - 7, y: py + 3.5, "text-anchor": "end", fill: "#64748b", "font-size": 10 }, fmt(v, 0)));
  }
  // Diagonal
  svg.appendChild(
    el("line", { x1: toX(0), y1: toY(0), x2: toX(maxVal), y2: toY(maxVal), stroke: "#94a3b8", "stroke-dasharray": "4 4" })
  );
  svg.appendChild(el("rect", { x: pad.left, y: pad.top, width: pw, height: ph, fill: "none", stroke: "#cbd5e1" }));

  // Flow A: solid blue circle
  for (const pt of pdA.pairs) {
    svg.appendChild(
      el("circle", { cx: toX(pt.birth), cy: toY(pt.death), r: 6.2, fill: "#2563eb", "fill-opacity": 0.72, stroke: "#1e3a8a", "stroke-width": 1.2 })
    );
  }
  // Flow B: crisp red ring / cross on top
  for (const pt of pdB.pairs) {
    const cx = toX(pt.birth), cy = toY(pt.death);
    svg.appendChild(el("circle", { cx, cy, r: 8.6, fill: "none", stroke: "#dc2626", "stroke-width": 2.0 }));
    svg.appendChild(el("line", { x1: cx - 3.2, y1: cy - 3.2, x2: cx + 3.2, y2: cy + 3.2, stroke: "#dc2626", "stroke-width": 1.6 }));
    svg.appendChild(el("line", { x1: cx - 3.2, y1: cy + 3.2, x2: cx + 3.2, y2: cy - 3.2, stroke: "#dc2626", "stroke-width": 1.6 }));
  }

  // Legend
  const lx = pad.left + pw - 108;
  const ly = pad.top + ph - 44;
  svg.appendChild(el("rect", { x: lx, y: ly, width: 102, height: 38, rx: 6, fill: "rgba(255,255,255,0.92)", stroke: "#e2e8f0" }));
  svg.appendChild(el("circle", { cx: lx + 14, cy: ly + 13, r: 4.5, fill: "#2563eb" }));
  svg.appendChild(el("text", { x: lx + 25, y: ly + 16.5, fill: "#1e293b", "font-size": 10 }, "Flow A (H₀ PD)"));
  svg.appendChild(el("circle", { cx: lx + 14, cy: ly + 28, r: 5.5, fill: "none", stroke: "#dc2626", "stroke-width": 1.8 }));
  svg.appendChild(el("text", { x: lx + 25, y: ly + 31.5, fill: "#1e293b", "font-size": 10 }, "Flow B (H₀ PD)"));

  svg.appendChild(el("text", { x: pad.left + pw / 2, y: height - 5, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, "Birth"));
  svg.appendChild(el("text", { x: 13, y: pad.top + ph / 2, transform: `rotate(-90 13 ${pad.top + ph / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, "Death"));
}

// ---------------------------------------------------------------------------
// 6. General Scientific Line Chart (Log-Y, Linear, Dual-Y, Reference Markers)
// ---------------------------------------------------------------------------

export function renderLineChartSvg(
  svg,
  {
    width = 480,
    height = 290,
    xMin,
    xMax,
    yMin,
    yMax,
    logY = false,
    xLabel = "",
    yLabel = "",
    series = [],
    rightAxis = null,
    verticalCursor = null,
    verticalLabel = null,
    diagonalBound = false,
    onClickX = null,
  }
) {
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const pad = { left: 54, right: rightAxis ? 54 : 18, top: 24, bottom: 38 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;

  const toX = (v) => pad.left + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * pw;
  const toY = (v) => {
    if (logY) {
      const lv = Math.log10(Math.max(v, yMin));
      const l0 = Math.log10(yMin);
      const l1 = Math.log10(yMax);
      return pad.top + (1 - (lv - l0) / Math.max(l1 - l0, 1e-9)) * ph;
    }
    return pad.top + (1 - (v - yMin) / Math.max(yMax - yMin, 1e-9)) * ph;
  };

  // Grid X
  for (const tk of niceTicks(xMin, xMax, 5)) {
    const px = toX(tk);
    svg.appendChild(el("line", { x1: px, y1: pad.top, x2: px, y2: pad.top + ph, stroke: "#e2e8f0" }));
    svg.appendChild(el("text", { x: px, y: pad.top + ph + 14, "text-anchor": "middle", fill: "#64748b", "font-size": 10 }, fmt(tk, 2)));
  }

  // Grid Y
  const yTicks = logY
    ? (() => {
        const out = [];
        for (let e = Math.ceil(Math.log10(yMin)); e <= Math.floor(Math.log10(yMax)); e++) out.push(Math.pow(10, e));
        return out;
      })()
    : niceTicks(yMin, yMax, 5);

  for (const tk of yTicks) {
    const py = toY(tk);
    svg.appendChild(el("line", { x1: pad.left, y1: py, x2: pad.left + pw, y2: py, stroke: "#e2e8f0" }));
    const label = logY ? `10^${Math.round(Math.log10(tk))}` : fmt(tk, 3);
    svg.appendChild(el("text", { x: pad.left - 7, y: py + 3.5, "text-anchor": "end", fill: "#64748b", "font-size": 10 }, label));
  }

  // Shaded 1-Lipschitz cone (y <= x)
  if (diagonalBound && !logY) {
    const m = Math.min(xMax, yMax);
    const poly = `${toX(0)},${toY(0)} ${toX(m)},${toY(m)} ${toX(xMax)},${toY(m)} ${toX(xMax)},${toY(0)}`;
    svg.appendChild(el("polygon", { points: poly, fill: "#10b981", "fill-opacity": 0.08 }));
    svg.appendChild(
      el("line", { x1: toX(0), y1: toY(0), x2: toX(m), y2: toY(m), stroke: "#0f172a", "stroke-width": 1.6, "stroke-dasharray": "5 4" })
    );
  }

  svg.appendChild(el("rect", { x: pad.left, y: pad.top, width: pw, height: ph, fill: "none", stroke: "#cbd5e1" }));

  // Vertical cursor (badge placed cleanly ABOVE the top border so it never collides with legends!)
  if (verticalCursor !== null && verticalCursor >= xMin && verticalCursor <= xMax) {
    const cx = toX(verticalCursor);
    svg.appendChild(el("line", { x1: cx, y1: pad.top, x2: cx, y2: pad.top + ph, stroke: "#d97706", "stroke-width": 2.0, "stroke-dasharray": "4 3" }));
    if (verticalLabel) {
      const pillW = Math.max(58, verticalLabel.length * 6.4 + 12);
      const pillX = Math.max(pad.left, Math.min(pad.left + pw - pillW, cx - pillW / 2));
      svg.appendChild(el("rect", { x: pillX, y: 3, width: pillW, height: 17, rx: 4, fill: "#d97706" }));
      svg.appendChild(
        el("text", { x: pillX + pillW / 2, y: 14.5, "text-anchor": "middle", fill: "#fff", "font-size": 9.5, "font-weight": 700 }, verticalLabel)
      );
    }
  }

  // Primary series
  for (const s of series) {
    const pts = s.points.map(([xv, yv]) => `${toX(xv).toFixed(1)},${toY(yv).toFixed(1)}`);
    svg.appendChild(
      el("polyline", {
        points: pts.join(" "),
        fill: "none",
        stroke: s.color,
        "stroke-width": s.width ?? 2.2,
        "stroke-dasharray": s.dash ?? null,
      })
    );
    if (s.markers !== false) {
      for (const [xv, yv] of s.points) {
        svg.appendChild(el("circle", { cx: toX(xv), cy: toY(yv), r: s.markerR ?? 3.4, fill: s.color, stroke: "#ffffff", "stroke-width": 0.9 }));
      }
    }
  }

  // Optional right axis series (e.g., Enstrophy Z(t))
  if (rightAxis) {
    const rToY = (v) => pad.top + (1 - (v - rightAxis.yMin) / Math.max(rightAxis.yMax - rightAxis.yMin, 1e-9)) * ph;
    for (const tk of niceTicks(rightAxis.yMin, rightAxis.yMax, 4)) {
      const py = rToY(tk);
      svg.appendChild(el("text", { x: pad.left + pw + 7, y: py + 3.5, "text-anchor": "start", fill: rightAxis.color, "font-size": 10 }, fmt(tk, 2)));
    }
    const pts = rightAxis.points.map(([xv, yv]) => `${toX(xv).toFixed(1)},${rToY(yv).toFixed(1)}`);
    svg.appendChild(el("polyline", { points: pts.join(" "), fill: "none", stroke: rightAxis.color, "stroke-width": 2.0, "stroke-dasharray": "3 2" }));
    for (const [xv, yv] of rightAxis.points) {
      svg.appendChild(el("circle", { cx: toX(xv), cy: rToY(yv), r: 3.1, fill: rightAxis.color, stroke: "#fff", "stroke-width": 0.8 }));
    }
    svg.appendChild(
      el(
        "text",
        {
          x: width - 12,
          y: pad.top + ph / 2,
          transform: `rotate(90 ${width - 12} ${pad.top + ph / 2})`,
          "text-anchor": "middle",
          fill: rightAxis.color,
          "font-size": 10.5,
          "font-weight": 600,
        },
        rightAxis.label
      )
    );
  }

  // Legend
  const legendEntries = [
    ...series.filter((s) => s.label).map((s) => ({ label: s.label, color: s.color, dash: s.dash })),
    ...(rightAxis?.label ? [{ label: rightAxis.label, color: rightAxis.color, dash: "3 2" }] : []),
  ];
  if (legendEntries.length) {
    const lh = legendEntries.length * 15 + 8;
    const maxLen = Math.max(...legendEntries.map((e) => e.label.length));
    const lw = Math.min(pw - 12, Math.max(120, maxLen * 6.2 + 34));
    const lx = pad.left + 8;
    const ly = pad.top + 8;
    svg.appendChild(el("rect", { x: lx, y: ly, width: lw, height: lh, rx: 6, fill: "rgba(255,255,255,0.92)", stroke: "#e2e8f0" }));
    legendEntries.forEach((e, idx) => {
      const y = ly + 12 + idx * 15;
      svg.appendChild(el("line", { x1: lx + 8, y1: y, x2: lx + 24, y2: y, stroke: e.color, "stroke-width": 2.2, "stroke-dasharray": e.dash ?? null }));
      svg.appendChild(el("text", { x: lx + 29, y: y + 3.5, fill: "#1e293b", "font-size": 9.8 }, e.label));
    });
  }

  svg.appendChild(el("text", { x: pad.left + pw / 2, y: height - 5, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, xLabel));
  svg.appendChild(
    el("text", { x: 14, y: pad.top + ph / 2, transform: `rotate(-90 14 ${pad.top + ph / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, yLabel)
  );

  if (onClickX) {
    svg.style.cursor = "pointer";
    svg.onclick = (evt) => {
      const rect = svg.getBoundingClientRect();
      const sx = ((evt.clientX - rect.left) / rect.width) * width;
      const frac = Math.max(0, Math.min(1, (sx - pad.left) / pw));
      onClickX(xMin + frac * (xMax - xMin));
    };
  }
}

// ---------------------------------------------------------------------------
// 7. Interactive FGW Vortex Core Tracking Diagram
// ---------------------------------------------------------------------------

export function renderTrackingDiagramSvg(
  svg,
  tracking,
  times,
  { width = 520, height = 290, currentFrameIdx = 0, onSelectFrame = null } = {}
) {
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const pad = { left: 48, right: 16, top: 18, bottom: 38 };
  const pw = width - pad.left - pad.right;
  const ph = height - pad.top - pad.bottom;

  const tMin = times[0];
  const tMax = times[times.length - 1];
  let hMin = Infinity, hMax = -Infinity;
  for (const tr of tracking.tracks) {
    for (const h of tr.heightsMid) {
      if (h < hMin) hMin = h;
      if (h > hMax) hMax = h;
    }
  }
  const hPad = 0.1 * Math.max(hMax - hMin, 1e-3);
  hMin -= hPad;
  hMax += hPad;

  const toX = (tv) => pad.left + ((tv - tMin) / Math.max(tMax - tMin, 1e-9)) * pw;
  const toY = (hv) => pad.top + (1 - (hv - hMin) / Math.max(hMax - hMin, 1e-9)) * ph;

  // Grid
  for (const tk of niceTicks(tMin, tMax, 6)) {
    const px = toX(tk);
    svg.appendChild(el("line", { x1: px, y1: pad.top, x2: px, y2: pad.top + ph, stroke: "#e2e8f0" }));
    svg.appendChild(el("text", { x: px, y: pad.top + ph + 14, "text-anchor": "middle", fill: "#64748b", "font-size": 10 }, tk.toFixed(1)));
  }
  for (const tk of niceTicks(hMin + hPad, hMax - hPad, 5)) {
    const py = toY(tk);
    svg.appendChild(el("line", { x1: pad.left, y1: py, x2: pad.left + pw, y2: py, stroke: "#e2e8f0" }));
    svg.appendChild(el("text", { x: pad.left - 7, y: py + 3.5, "text-anchor": "end", fill: "#64748b", "font-size": 10 }, fmt(tk, 1)));
  }
  svg.appendChild(el("rect", { x: pad.left, y: pad.top, width: pw, height: ph, fill: "none", stroke: "#cbd5e1" }));

  // Current time highlight band
  const curX = toX(times[currentFrameIdx]);
  svg.appendChild(el("line", { x1: curX, y1: pad.top, x2: curX, y2: pad.top + ph, stroke: "#d97706", "stroke-width": 2.4 }));

  // Merge / split connectors first
  for (const st of tracking.steps) {
    for (const ev of st.events) {
      if (ev.kind === "merge") {
        const xt = toX(ev.timeTo), yt = toY(ev.targetH[0]);
        for (const sh of ev.sourceH) {
          svg.appendChild(
            el("line", { x1: toX(ev.timeFrom), y1: toY(sh), x2: xt, y2: yt, stroke: "#334155", "stroke-dasharray": "3 2", "stroke-width": 1.2 })
          );
        }
      } else if (ev.kind === "split") {
        const xs = toX(ev.timeFrom), ys = toY(ev.sourceH[0]);
        for (const th of ev.targetH) {
          svg.appendChild(
            el("line", { x1: xs, y1: ys, x2: toX(ev.timeTo), y2: toY(th), stroke: "#64748b", "stroke-dasharray": "2 2", "stroke-width": 1.1 })
          );
        }
      }
    }
  }

  // Tracks (width proportional to area!)
  for (const tr of tracking.tracks) {
    const col = tr.sign < 0 ? ROLE_COLORS.min : tr.sign > 0 ? ROLE_COLORS.max : ROLE_COLORS.shared;
    for (let i = 0; i < tr.times.length - 1; i++) {
      const lw = 1.4 + 11.0 * 0.5 * (tr.areas[i] + tr.areas[i + 1]);
      svg.appendChild(
        el("line", {
          x1: toX(tr.times[i]),
          y1: toY(tr.heightsMid[i]),
          x2: toX(tr.times[i + 1]),
          y2: toY(tr.heightsMid[i + 1]),
          stroke: col,
          "stroke-width": lw,
          "stroke-linecap": "round",
          opacity: 0.82,
        })
      );
    }
    for (let i = 0; i < tr.times.length; i++) {
      const r = 2.6 + 6.5 * Math.sqrt(tr.areas[i]);
      const isCur = tr.frames[i] === currentFrameIdx;
      const dot = el("circle", {
        cx: toX(tr.times[i]),
        cy: toY(tr.heightsMid[i]),
        r: isCur ? r + 1.5 : r,
        fill: col,
        stroke: isCur ? "#0f172a" : "#ffffff",
        "stroke-width": isCur ? 1.8 : 0.9,
      });
      dot.appendChild(
        el("title", {}, `t=${tr.times[i].toFixed(2)} · h_mid=${tr.heightsMid[i].toFixed(2)} · Area=${(tr.areas[i] * 100).toFixed(1)}%`)
      );
      svg.appendChild(dot);
    }
  }

  // Merge / Split markers on top
  for (const st of tracking.steps) {
    for (const ev of st.events) {
      if (ev.kind === "merge") {
        const cx = toX(ev.timeTo), cy = toY(ev.targetH[0]);
        const tri = el("polygon", {
          points: `${cx},${cy + 6.5} ${cx - 6},${cy - 4.5} ${cx + 6},${cy - 4.5}`,
          fill: "#f59e0b",
          stroke: "#0f172a",
          "stroke-width": 1.1,
        });
        tri.appendChild(el("title", {}, `Merge event at t=${ev.timeTo.toFixed(2)} (transferred mass=${(ev.mass * 100).toFixed(1)}%)`));
        svg.appendChild(tri);
      } else if (ev.kind === "split") {
        const cx = toX(ev.timeFrom), cy = toY(ev.sourceH[0]);
        const tri = el("polygon", {
          points: `${cx},${cy - 6.5} ${cx - 5.5},${cy + 4.5} ${cx + 5.5},${cy + 4.5}`,
          fill: "#34d399",
          stroke: "#0f172a",
          "stroke-width": 1.0,
        });
        tri.appendChild(el("title", {}, `Split event at t=${ev.timeFrom.toFixed(2)}`));
        svg.appendChild(tri);
      }
    }
  }

  svg.appendChild(el("text", { x: pad.left + pw / 2, y: height - 5, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, "Time t"));
  svg.appendChild(
    el("text", { x: 14, y: pad.top + ph / 2, transform: `rotate(-90 14 ${pad.top + ph / 2})`, "text-anchor": "middle", fill: "#334155", "font-size": 10.5, "font-weight": 600 }, "Band midpoint height h")
  );

  if (onSelectFrame) {
    svg.style.cursor = "pointer";
    svg.onclick = (evt) => {
      const rect = svg.getBoundingClientRect();
      const sx = ((evt.clientX - rect.left) / rect.width) * width;
      const tClick = tMin + Math.max(0, Math.min(1, (sx - pad.left) / pw)) * (tMax - tMin);
      let bestIdx = 0, bestDist = Infinity;
      times.forEach((tv, idx) => {
        const d = Math.abs(tv - tClick);
        if (d < bestDist) { bestDist = d; bestIdx = idx; }
      });
      onSelectFrame(bestIdx);
    };
  }
}
