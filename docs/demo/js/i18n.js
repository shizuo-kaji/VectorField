/**
 * Bilingual (Japanese / English) UI Dictionary for the Measured PCOT Interactive Demo.
 */

export const I18N = {
  ja: {
    brandSub: "面積測度・最適輸送に基づく 2次元流れの位相的データ解析",
    heroTitle: "Measured Persistent COT (MPCOT) インタラクティブ・デモ",
    heroLead:
      "2次元流れの位相構造（渦の接続・回転向き・境界・周期サイクル）に、Reeb グラフへの押し出し面積測度 ν = q*μ を載せることで、PH の 5本柱（表現・距離・安定性・ベクトル化・可視化）を一貫して実現します。",
    pillFluxTitle: "高さ差 Δh = 流量 (Flux)",
    pillFluxDesc: "2本の流線の間の輸送量。バーコードの縦の長さ。",
    pillAreaTitle: "押し出し測度 ν = q*μ (面積・軌道周期)",
    pillAreaDesc: "同値点集合へ潰される面積。幅 dν/dh = 軌道周期 T(h)。",
    pillStabTitle: "入力摂動と距離",
    pillStabDesc: "1点のスパイクがあるときの構造距離を、有界化の有無で比較します。",

    tab1: "1. 直観ラボ（流れ × バーコード）",
    tab2: "2. 5井戸反例（PH vs MPCOT）",
    tab3: "3. 安定性・スパイク耐性",
    tab4: "4. 2D NS 渦合体トラッキング",
    tab5: "5. 合成速度場と FGW 補間",

    // Lab 1
    lab1Title: "2D 流れ場から Flow-Area Barcode・PCOT 図をリアルタイムに体験する",
    lab1Desc:
      "2D 流れ場の渦ハンドルをドラッグしたり、新しい渦・1-px スパイクを追加したり、バーコード上の高さスライス h や帯にカーソルを合わせてみてください。流れの物理領域 q⁻¹(e) と位相表現が双方向に連動します。",
    presetLabel: "プリセット流れ場",
    preset_mixed_spikes: "混合符号の多渦場 + 2 Spikes",
    preset_shallow_deep: "浅い大渦 vs 深い小渦 vs スパイク",
    preset_duffing: "Duffing 二重井戸（ホモクリニック鞍点）",
    preset_quadrupole: "対称四重極（4渦）",
    preset_torus: "周期トーラス T²（Reeb グラフの β₁ = 1）",
    toolLabel: "クリック操作",
    tool_move: "移動 / 調査",
    tool_add_ccw: "+ CCW 渦（青・極小）",
    tool_add_cw: "+ CW 渦（赤・極大）",
    tool_add_spike_neg: "+ 1-px スパイク（負）",
    tool_add_spike_pos: "+ 1-px スパイク（正）",
    btnReset: "プリセットに戻す",
    btnClearSpikes: "スパイク消去",
    lblPrune: "超過体積 縮約閾値 V_min",
    lblBounded: "有界カーネル τ tanh(·/τ)",
    lblTau: "上限スケール τ",
    lblSlice: "高さスライス h（等高線 ψ = h）",
    lblParticles: "流線粒子アニメーション",
    lblAdj: "三角形分割",
    panelFlowTitle: "2D 流れ場 ψ(x, y) & 流線",
    panelFlowHint: "渦をドラッグして移動 · ホバーで対応する帯を強調",
    panelBarcodeTitle: "Flow-Area Barcode（流束–面積バーコード）",
    panelBarcodeHint: "幅 ∝ √(dν/dh)（軌道周期密度） · 帯にホバーで 2D 領域 q⁻¹(e) を表示 · 縦ドラッグで h スライス",
    panelDiagTitle: "高さ Δh × 有効コア面積 A_eff PCOT 図",
    panelDiagHint: "破線は等超過体積 V = Δh·A_eff。白抜きが縮約対象、スパイクは右下底へ分離。",
    viewMode_diagram: "Δh × A_eff",
    viewMode_barrier: "2D 障壁",
    viewMode_cdf: "CDF",
    statBands: "軌道帯 (arcs)",
    statBetti: "サイクル β₁",
    statMass: "保存総質量",
    statErrBound: "縮約誤差上界",
    statReebTime: "Reeb 抽出時間",
    legendCCW: "極小・CCW 渦 (σ₋)",
    legendCW: "極大・CW 渦 (σ₊)",
    legendShared: "共有帯（鞍点間）",
    legendSaddle: "鞍点接続",
    legendSpike: "1-px スパイク",
    regimeLarge: "支配的大渦",
    regimeShallow: "浅く広い大渦",
    regimeNarrow: "深く狭い小渦",
    regimeSpike: "1-px スパイク領域",
    sliceOff: "OFF",

    // Lab 2
    lab2Title: "なぜ通常 PH では足りないか？ — 5井戸「同一 PD・同一 COT 語」反例",
    lab2Desc:
      "2次元ハミルトン系 H(q,p) = V(q) + p² の5つの井戸 (0, 2, 3, 1, 4) で、中央の2つの鞍点高さ（7 と 9）だけを入れ替えます。通常の Persistence Diagram（H₀）も境界カット COT 語も 100% 同一になりますが、エネルギー E = 7.5 の赤等高線が囲む井戸の組は Flow A の (1, 2, 2) と Flow B の (1, 1, 3) で明確に異なります。",
    lblEnergySlice: "エネルギー水準 E（赤等高線）",
    btnE65: "E = 6.5",
    btnE75: "E = 7.5（決定的な差！）",
    btnE85: "E = 8.5",
    lblFlowBSaddles: "Flow B の 4 鞍点高さ（ドラッグして変化を観察）",
    btnSwapSaddles: "s₂ ↔ s₃ を入替（反例）",
    btnMatchA: "Flow A と一致させる",
    metricPhBn: "通常 Extended PH (d_B)",
    metricCotWord: "5井戸モデルの境界カット COT 語",
    metricCw1: "MPCOT Co-Orbit W₁",
    metricTlb2: "MPCOT 凸 TLB₂",
    metricBiL2: "2D 障壁画像差 L²",
    cotIdentical: "一致",
    cotTies: "同値鞍点のため判定対象外",
    cotDifferent: "構造変化",
    flowATitle: "Flow A: 鞍点 (8, 7, 9, 6)",
    flowBTitle: "Flow B: 鞍点",
    wellsGrouped: "E 以下の井戸配分",
    pdOverlayTitle: "通常 H₀ Persistence Diagram 重ね描き（A vs B）",
    pdOverlaySub: "反例では全点が完全一致 → PH 距離 = 0.000",
    cdfCompareTitle: "Co-Orbit Area CDF C_f(τ)",
    barrierDiffTitle: "2D 障壁画像の差分 (B − A)",

    // Lab 3
    lab3Title: "微小摂動と1点スパイクによる距離の変化",
    lab3Desc: "同じ格子上で摂動前後の場を比較します。ここでの TLB は高さ特徴を使わない構造項（α = 0）です。τ を変えて有界化の効果を調べられます。",
    expATitle: "実験 A：1-px 高振幅スパイク耐性（25×25 Duffing 二重井戸，スパイク面積 η = 0.16%）",
    lblSpikeAmp: "スパイクの高さ変化 |ΔH|",
    lblCapScale: "有界カーネル上限 τ",
    lblSpikeSign: "符号",
    signNeg: "負スパイク (−)",
    signPos: "正スパイク (+)",
    spikeCurveTitle: "スパイク振幅 vs 無雑音場からの距離（対数軸）",
    expBTitle: "実験 B：短い枝と平坦領域の摂動",
    lblEps: "入力摂動 ε",
    twigExplain: "4頂点の高さ (0, 1, 2, 1) の末端を 1 − ε に変えると、加法定数を除いた入力差は ε/2 です。この例の端点ボトルネック距離と MPCOT の構造距離を比較します。",
    stabCurveTitle: "入力差と構造距離の実測値",
    robustRatioLabel: "距離の比（Extended PH / 有界 TLB₁）",

    // Lab 4
    lab4Title: "2D 非圧縮 Navier–Stokes 同符号渦合体（周期トーラス T²）& FGW 追跡",
    lab4Desc: "周期トーラス上の2次元 Navier–Stokes 方程式を擬スペクトル法と RK4 で解いた17フレームです。渦度と流れ関数について、FGW カップリングから推定した渦の対応を比較できます。",
    btnPlay: "再生",
    btnPause: "一時停止",
    lblFieldVar: "解析対象スカラー場",
    varOmega: "渦度 ω（個々の渦核の合体を解像）",
    varPsi: "流れ関数 ψ（大域的な循環・流量）",
    lblTime: "時刻 t",
    btnJumpMerger: "t ≈ 2.0（合体時刻へ）",
    panelTorusTitle: "周期トーラス T² 上の流れ（ω 色マップ + ψ 等高線 + 流線粒子）",
    panelNsBarcodeTitle: "時刻 t の Flow-Area Barcode（Reeb グラフの β₁ = 1）",
    panelTrackTitle: "FGW 渦コア時系列トラッキング（太さ ∝ 面積・▼ 合流 / ▲ 分裂）",
    panelPeakTitle: "フレーム間の距離とエンストロフィー Z(t)",
    mergerPeakNote: "距離は隣接フレームを比較した計算値です。渦度と流れ関数の切り替えで、渦の合流前後の変化を調べられます。",

    // Lab 5
    lab5Title: "合成速度場の分解、FGW 補間とバリセンター",
    lab5Desc: "解析式で生成した後流と渦を Natural HHD と最小二乗法で比較します。非等間隔の渦サンプルは両手法とも等間隔に再標本化します。下の図は双極子と四重極の数値 FGW カップリングに基づく補間です。",
    fieldDatasetLabel: "合成速度場",
    fieldWake: "後流の渦対（等間隔格子）",
    fieldVortex: "一様流と単一渦（非等間隔格子）",
    fieldModeLabel: "流れ関数 ψ の抽出法",
    fieldHHD: "Natural HHD（背景一様風を除去して渦を抽出）",
    fieldLSQ: "Least-Squares（背景流を含む全流線 ψ）",
    fieldEnergyNote: "数値は各成分と入力場のエネルギー比です。Natural HHD の各成分は直交しない場合があり、棒の幅は成分エネルギーの合計で正規化しています。",
    fieldHam: "Hamiltonian",
    fieldHarm: "Harmonic（背景風）",
    fieldGrad: "Gradient（発散）",
    fieldRes: "残差（非保存）",
    geoSectionTitle: "双極子から四重極への FGW 補間",
    lblLambda: "補間比率 λ",
    geoDistTitle: "各端点への FGW₂ 距離の推定値",
    barySectionTitle: "雑音を加えた双極子の FGW バリセンター",
    baryCdfTitle: "10個の標本と推定平均の Co-Orbit CDF",
    mathGuide: "Measured PCOT の数学ガイドと安定性の証明",
    footerNote: "格子の位相と TLB はブラウザで数値計算します。時系列追跡・合成速度場の分解・FGW 補間は VectorField で計算したデータを表示します。",
  },

  en: {
    brandSub: "Topological Data Analysis & Visualization of 2D Flows via Area Measure & Optimal Transport",
    heroTitle: "Measured Persistent COT (MPCOT) Interactive Demo",
    heroLead:
      "By equipping the Reeb graph of a 2D flow with the pushforward area measure ν = q*μ alongside height and connectivity, MPCOT delivers all five pillars of Persistent Homology—representation, distance, stability, vectorization, and visualization—while preserving vortex topology.",
    pillFluxTitle: "Height Span Δh = Flux",
    pillFluxDesc: "Flow transport between streamlines; vertical height of each ribbon.",
    pillAreaTitle: "Pushforward Measure ν = q*μ (Area & Period)",
    pillAreaDesc: "Area collapsed onto each Reeb point; density dν/dh = orbital period T(h).",
    pillStabTitle: "Perturbations and distances",
    pillStabDesc: "Compare structural distances with and without a bound on the kernel after perturbing one grid point.",

    tab1: "1. Interactive Playground",
    tab2: "2. 5-Well Counterexample",
    tab3: "3. Stability & Spike Lab",
    tab4: "4. 2D NS Vortex Merger",
    tab5: "5. Synthetic flows & FGW interpolation",

    // Lab 1
    lab1Title: "Live 2D Flow × Reeb Graph × Flow-Area Barcode Explorer",
    lab1Desc:
      "Drag vortices directly on the 2D flow, add new CCW/CW eddies or 1-pixel spikes, or sweep the height slice h across the Flow-Area Barcode. Every ribbon links bidirectionally to its exact physical preimage region q⁻¹(e) in 2D space.",
    presetLabel: "Flow Preset",
    preset_mixed_spikes: "Mixed-Sign Multi-Vortex + 2 Spikes",
    preset_shallow_deep: "Shallow Broad vs Deep Narrow vs Spike",
    preset_duffing: "Duffing Double-Well (Homoclinic Saddle)",
    preset_quadrupole: "Symmetric Quadrupole (4 Vortices)",
    preset_torus: "Periodic Torus T² (Reeb Cycle β₁ = 1)",
    toolLabel: "Click Tool",
    tool_move: "Move / Inspect",
    tool_add_ccw: "+ CCW Eddy (Blue Min)",
    tool_add_cw: "+ CW Eddy (Red Max)",
    tool_add_spike_neg: "+ 1-px Spike (−)",
    tool_add_spike_pos: "+ 1-px Spike (+)",
    btnReset: "Reset Preset",
    btnClearSpikes: "Clear Spikes",
    lblPrune: "Excess-Volume Pruning V_min",
    lblBounded: "Bounded Kernel τ tanh(·/τ)",
    lblTau: "Cap Scale τ",
    lblSlice: "Height Slice h (Contour ψ = h)",
    lblParticles: "Animated Flow Particles",
    lblAdj: "Triangulation",
    panelFlowTitle: "2D Flow Field ψ(x, y) & Streamlines",
    panelFlowHint: "Drag vortex handles · Hover to highlight its orbit band",
    panelBarcodeTitle: "Flow-Area Barcode",
    panelBarcodeHint: "Width ∝ √(dν/dh) (orbital period density) · Hover ribbon to see preimage q⁻¹(e) · Drag vertically to slice h",
    panelDiagTitle: "Height (Δh) × Core Area (A_eff) PCOT Diagram",
    panelDiagHint: "Dashed hyperbolas: constant excess volume V = Δh·A_eff. Hollow = pruned; spikes sink to bottom-right.",
    viewMode_diagram: "Δh × A_eff",
    viewMode_barrier: "Barrier",
    viewMode_cdf: "CDF",
    statBands: "Orbit Bands",
    statBetti: "Cycles β₁",
    statMass: "Total Mass",
    statErrBound: "Certified Error ≤",
    statReebTime: "Reeb Time",
    legendCCW: "Min / CCW Eddy (σ₋)",
    legendCW: "Max / CW Eddy (σ₊)",
    legendShared: "Shared Band (Saddle–Saddle)",
    legendSaddle: "Saddle Merge/Split",
    legendSpike: "1-px Spike",
    regimeLarge: "Coherent Eddy",
    regimeShallow: "Shallow Broad Eddy",
    regimeNarrow: "Deep Narrow Vortex",
    regimeSpike: "1-px Spike Zone",
    sliceOff: "OFF",

    // Lab 2
    lab2Title: "Why Ordinary PH Falls Short — 5-Well Same-PD Same-COT Counterexample",
    lab2Desc:
      "In H(q,p) = V(q) + p² with 5 wells at heights (0, 2, 3, 1, 4), swapping just the middle two saddles (7 ↔ 9) leaves the ordinary H₀ Persistence Diagram and boundary-cut COT word 100% identical—yet at energy E = 7.5 the enclosed well partitions differ: (1, 2, 2) vs (1, 1, 3).",
    lblEnergySlice: "Energy Slice E (Red Contour)",
    btnE65: "E = 6.5",
    btnE75: "E = 7.5 (Key Difference!)",
    btnE85: "E = 8.5",
    lblFlowBSaddles: "Flow B Saddle Heights (Drag to Compare Live)",
    btnSwapSaddles: "Swap s₂ ↔ s₃ (Counterexample)",
    btnMatchA: "Match Flow A",
    metricPhBn: "Extended PH (d_B)",
    metricCotWord: "Five-well model boundary-cut COT word",
    metricCw1: "MPCOT Co-Orbit W₁",
    metricTlb2: "MPCOT Convex TLB₂",
    metricBiL2: "2D Barrier Diff L²",
    cotIdentical: "Identical",
    cotTies: "Undetermined (tied saddles)",
    cotDifferent: "Changed",
    flowATitle: "Flow A: saddles (8, 7, 9, 6)",
    flowBTitle: "Flow B: saddles",
    wellsGrouped: "Well Partition below E",
    pdOverlayTitle: "Overlaid Ordinary H₀ Persistence Diagrams (A vs B)",
    pdOverlaySub: "Every point coincides on the counterexample → PH distance = 0.000",
    cdfCompareTitle: "Co-Orbit Area CDF C_f(τ)",
    barrierDiffTitle: "2D Barrier Image Difference (B − A)",

    // Lab 3
    lab3Title: "Distances under small perturbations and single-pixel spikes",
    lab3Desc: "Compare two fields on the same grid. TLB here uses the structural term alone (α = 0). Vary τ to see how bounding the kernel affects the measured distance.",
    expATitle: "Experiment A: 1-Pixel Spike Amplitude Sweep (25×25 Duffing, spike area η = 0.16%)",
    lblSpikeAmp: "Spike amplitude |ΔH|",
    lblCapScale: "Bounded Kernel Cap τ",
    lblSpikeSign: "Sign",
    signNeg: "Negative Spike (−)",
    signPos: "Positive Spike (+)",
    spikeCurveTitle: "Spike Amplitude vs Distance to Clean Field (Log Scale)",
    expBTitle: "Experiment B: Perturbing a short branch and a flat plateau",
    lblEps: "Input Perturbation ε",
    twigExplain: "Change the last height in (0, 1, 2, 1) to 1 − ε. The input distance modulo additive constants is ε/2. Compare the endpoint bottleneck and MPCOT structural distances in this example.",
    stabCurveTitle: "Input perturbation and computed structural distances",
    robustRatioLabel: "Distance ratio (Extended PH / bounded TLB₁)",

    // Lab 4
    lab4Title: "2D Incompressible Navier–Stokes Vortex Merger on Torus T² & FGW Tracking",
    lab4Desc: "Explore 17 frames of a periodic 2D Navier–Stokes simulation computed with a pseudo-spectral solver and RK4. Compare vortex correspondences estimated from FGW couplings of vorticity and stream function.",
    btnPlay: "Play",
    btnPause: "Pause",
    lblFieldVar: "Tracked Scalar Field",
    varOmega: "Vorticity ω (resolves individual core merger)",
    varPsi: "Stream Function ψ (global circulation & flux)",
    lblTime: "Time t",
    btnJumpMerger: "Jump to Merger (t ≈ 2.0)",
    panelTorusTitle: "Periodic Torus T² Flow (ω Colormap + ψ Contours + Advected Particles)",
    panelNsBarcodeTitle: "Flow-Area Barcode at Time t (Reeb graph β₁ = 1)",
    panelTrackTitle: "FGW Vortex Core Tracking (Width ∝ Area · ▼ Merge / ▲ Split)",
    panelPeakTitle: "Frame-to-frame distances and enstrophy Z(t)",
    mergerPeakNote: "Each distance compares two consecutive frames. Switch the scalar field to inspect how vorticity and stream function change around the merger.",

    // Lab 5
    lab5Title: "Synthetic velocity fields, FGW interpolation and barycenters",
    lab5Desc: "Compare Natural HHD and least-squares reconstructions on two analytic flows. Both methods use uniform resampling for the nonuniform vortex sample. Below, a numerical FGW coupling interpolates a dipole and a quadrupole.",
    fieldDatasetLabel: "Synthetic velocity field",
    fieldWake: "Wake vortex pair (uniform grid)",
    fieldVortex: "Vortex in a uniform current (nonuniform grid)",
    fieldModeLabel: "Stream Function ψ Extraction",
    fieldHHD: "Natural HHD (Harmonic Background Wind Removed)",
    fieldLSQ: "Least-Squares (Total Streamlines Including Mean Wind)",
    fieldEnergyNote: "Percentages give each component’s energy relative to the input. Natural HHD components can overlap in energy, so bar widths are normalized by their sum.",
    fieldHam: "Hamiltonian",
    fieldHarm: "Harmonic (Mean Wind)",
    fieldGrad: "Gradient (Div)",
    fieldRes: "Residual",
    geoSectionTitle: "FGW interpolation from a dipole to a quadrupole",
    lblLambda: "Interpolation weight λ",
    geoDistTitle: "Estimated FGW₂ distances to each endpoint",
    barySectionTitle: "FGW barycenter of noisy dipoles",
    baryCdfTitle: "Co-orbit CDFs of ten samples and their estimated mean",
    mathGuide: "Measured PCOT guide and stability proof",
    footerNote: "Grid topology and TLB are computed numerically in the browser. Tracking, synthetic field decomposition, and FGW interpolation use data generated with VectorField.",
  },
};

let currentLang = "en";
const listeners = new Set();

export function getLang() {
  return currentLang;
}

export function setLang(lang) {
  if (lang !== "ja" && lang !== "en") return;
  currentLang = lang;
  document.documentElement.lang = lang;
  applyStaticI18n();
  for (const fn of listeners) fn(lang);
}

export function onLangChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function t(key) {
  return I18N[currentLang][key] ?? I18N.en[key] ?? key;
}

export function applyStaticI18n() {
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  });
}
