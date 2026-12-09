/**
 * Main entry point for the Measured Persistent COT (MPCOT) Interactive Web App.
 * Coordinates tab navigation, lazy data loading, language toggle (JA / EN),
 * and clean animation lifecycle across the 5 interactive laboratories.
 */

import { applyStaticI18n, getLang, setLang } from "./i18n.js";
import { initPlaygroundLab } from "./lab-playground.js";
import { initFiveWellLab } from "./lab-fivewell.js";
import { initStabilityLab } from "./lab-stability.js";
import { initMergerLab } from "./lab-merger.js";
import { initFieldAndGeodesicLab } from "./lab-fields.js";

const labs = new Map();
let activeTab = "playground";
let datasetsPromise = null;

function loadDatasets() {
  if (!datasetsPromise) {
    datasetsPromise = fetch("./demo/data/demo_datasets.json").then((res) => {
      if (!res.ok) throw new Error(`Failed to load demo_datasets.json (${res.status})`);
      return res.json();
    });
  }
  return datasetsPromise;
}

async function ensureLabInitialized(tabId) {
  if (labs.has(tabId)) return labs.get(tabId);
  if (tabId === "playground") {
    labs.set(tabId, initPlaygroundLab());
  } else if (tabId === "fivewell") {
    labs.set(tabId, initFiveWellLab());
  } else if (tabId === "stability") {
    labs.set(tabId, initStabilityLab());
  } else if (tabId === "merger" || tabId === "fields") {
    const data = await loadDatasets();
    if (!labs.has("merger")) labs.set("merger", initMergerLab(data.nsMerger));
    if (!labs.has("fields")) labs.set("fields", initFieldAndGeodesicLab(data.syntheticFields, data.geodesicAndBarycenter));
  }
  return labs.get(tabId);
}

async function switchTab(tabId) {
  const prevLab = labs.get(activeTab);
  if (prevLab?.onHide) prevLab.onHide();

  activeTab = tabId;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const isSel = btn.getAttribute("data-tab") === tabId;
    btn.classList.toggle("active", isSel);
    btn.setAttribute("aria-selected", String(isSel));
  });
  document.querySelectorAll(".lab-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `lab-${tabId}`);
  });

  try {
    const lab = await ensureLabInitialized(tabId);
    if (lab?.onShow) {
      requestAnimationFrame(() => lab.onShow());
    }
  } catch (err) {
    console.error(err);
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  applyStaticI18n();

  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchTab(btn.getAttribute("data-tab"));
    });
  });

  // Bilingual JA / EN switch
  document.querySelectorAll("[data-lang-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const lang = btn.getAttribute("data-lang-btn");
      setLang(lang);
      document.querySelectorAll("[data-lang-btn]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-lang-btn") === getLang());
      });
    });
  });

  // Initialize default tab immediately, prefetch datasets in background
  await switchTab("playground");
  loadDatasets().catch(() => {});

  // Keep canvases crisp on window resize
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      const lab = labs.get(activeTab);
      if (lab?.onShow) lab.onShow();
    }, 120);
  });
});
