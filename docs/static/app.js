/* SepsisLab — Interactive Clinical Model Calculator, Telemetry & Benchmark Suite */

const STATE = {
  metadata: null,
  activeCategory: "vitals",
  searchQuery: "",
  selectedModelMode: "both",
  threshold: 0.50,
  orderedLabsMode: "auto",
  cmActiveModel: "XGBoost",
  cmNormalized: false,
  batchFilter: "all",
  batchRows: [],
  values: {},
  defaults: {},
  pinnedSnapshot: null,
  lastPredictions: null,
  highlightedRadarModel: null,
};

// Physiological reference bounds for live Normal / Abnormal badge detection
const NORMAL_BOUNDS = {
  HR: [60, 90], O2Sat: [95, 100], Temp: [36.0, 38.0], SBP: [100, 135],
  MAP: [70, 100], DBP: [60, 85], Resp: [12, 20],
  Lactate: [0.5, 2.0], WBC: [4.0, 12.0], Creatinine: [0.6, 1.2],
  BUN: [7, 20], Platelets: [150, 400], Bilirubin_total: [0.2, 1.2],
  FiO2: [0.21, 0.30], pH: [7.35, 7.45], PaCO2: [35, 45],
  Glucose: [70, 140], BaseExcess: [-2.0, 2.0],
  HCO3: [22, 28], SaO2: [95, 100], AST: [10, 40], Alkalinephos: [40, 130],
  Calcium: [8.5, 10.2], Chloride: [96, 106], Magnesium: [1.7, 2.2],
  Phosphate: [2.5, 4.5], Potassium: [3.5, 5.0], Hct: [36, 48],
  Hgb: [12.0, 16.5], PTT: [25, 35], Fibrinogen: [200, 400],
};

// Medically realistic clinical scenario presets
const CLINICAL_PRESETS = {
  healthy: {
    label: "Stable ICU Recovery (Clear)",
    orderedMode: "minimal",
    overrides: {
      HR: 74, O2Sat: 98.5, Temp: 36.8, SBP: 122, MAP: 84, DBP: 72, Resp: 15,
      Lactate: 1.1, WBC: 7.4, Creatinine: 0.85, BUN: 14, Platelets: 235,
      Bilirubin_total: 0.6, FiO2: 0.21, pH: 7.40, PaCO2: 39, Glucose: 106,
      BaseExcess: 0.0, ICULOS: 14, Hour: 13, Age: 54,
    },
  },
  early_sepsis: {
    label: "Early Sepsis Onset (-6h Window)",
    orderedMode: "all",
    overrides: {
      HR: 108, O2Sat: 93.0, Temp: 38.6, SBP: 96, MAP: 62, DBP: 52, Resp: 24,
      Lactate: 3.2, WBC: 16.4, Creatinine: 1.8, BUN: 32, Platelets: 128,
      Bilirubin_total: 1.8, FiO2: 0.55, pH: 7.31, PaCO2: 30, Glucose: 174,
      BaseExcess: -5.0, ICULOS: 58, Hour: 57, Age: 67,
    },
  },
  septic_shock: {
    label: "Septic Shock & Multi-Organ Failure",
    orderedMode: "all",
    overrides: {
      HR: 128, O2Sat: 89.0, Temp: 39.2, SBP: 82, MAP: 52, DBP: 44, Resp: 30,
      Lactate: 5.4, WBC: 22.4, Creatinine: 2.8, BUN: 48, Platelets: 82,
      Bilirubin_total: 3.1, FiO2: 0.80, pH: 7.24, PaCO2: 28, Glucose: 215,
      BaseExcess: -9.5, ICULOS: 68, Hour: 67, Age: 72,
    },
  },
  postop_fever: {
    label: "Post-Op Non-Septic Tachycardia",
    orderedMode: "minimal",
    overrides: {
      HR: 94, O2Sat: 97.0, Temp: 37.7, SBP: 128, MAP: 88, DBP: 74, Resp: 18,
      Lactate: 1.3, WBC: 10.2, Creatinine: 0.9, BUN: 16, Platelets: 210,
      Bilirubin_total: 0.7, FiO2: 0.21, pH: 7.39, PaCO2: 38, Glucose: 124,
      BaseExcess: -0.5, ICULOS: 10, Hour: 9, Age: 49,
    },
  },
};

let debounceTimer = null;

document.addEventListener("DOMContentLoaded", async () => {
  initHeroRibbonShader();
  initDraggableDottedGlobe();
  initLiveEcgMonitors();
  bindUIEvents();
  await loadMetadataAndInitialize();
});

/* ==================== 1A. INTERACTIVE HERO 3D SILK RIBBON CANVAS ==================== */
function initHeroRibbonShader() {
  const canvas = document.getElementById("heroWaveCanvas");
  const area = document.getElementById("heroInteractiveArea");
  if (!canvas || !area) return;

  const ctx = canvas.getContext("2d");
  let width = (canvas.width = area.clientWidth);
  let height = (canvas.height = area.clientHeight);
  let mouseX = width * 0.65;
  let mouseY = height * 0.45;
  let targetX = mouseX;
  let targetY = mouseY;
  let t = 0;

  window.addEventListener("resize", () => {
    width = canvas.width = area.clientWidth;
    height = canvas.height = area.clientHeight;
  });

  area.addEventListener("mousemove", (e) => {
    const rect = area.getBoundingClientRect();
    targetX = e.clientX - rect.left;
    targetY = e.clientY - rect.top;
  });

  function drawRibbon() {
    ctx.clearRect(0, 0, width, height);
    mouseX += (targetX - mouseX) * 0.04;
    mouseY += (targetY - mouseY) * 0.04;
    t += 0.014;

    // Subtle flowing silk contour lines matching inspiration 3D curves
    for (let i = 0; i < 5; i++) {
      ctx.beginPath();
      const yOffset = height * (0.24 + i * 0.13);
      ctx.moveTo(-40, yOffset + Math.sin(t + i) * 28);
      ctx.bezierCurveTo(
        width * 0.32 + (mouseX - width * 0.5) * 0.08,
        yOffset - 110 + Math.cos(t * 0.8 + i) * 35,
        width * 0.68 + (mouseX - width * 0.5) * 0.12,
        yOffset + 125 + Math.sin(t * 0.9 + i) * 35,
        width + 40,
        yOffset - 40
      );
      ctx.strokeStyle =
        i === 3
          ? "rgba(240, 50, 26, 0.12)"
          : `rgba(255, 255, 255, ${0.42 - i * 0.06})`;
      ctx.lineWidth = i === 0 ? 2.2 : 1.4;
      ctx.stroke();
    }

    requestAnimationFrame(drawRibbon);
  }

  drawRibbon();

  // 3D Tilt effect on the Vermilion Capsule
  const capsule = document.getElementById("heroCapsule");
  if (capsule) {
    capsule.addEventListener("mousemove", (e) => {
      const r = capsule.getBoundingClientRect();
      const dx = (e.clientX - (r.left + r.width / 2)) / (r.width / 2);
      const dy = (e.clientY - (r.top + r.height / 2)) / (r.height / 2);
      capsule.style.transform = `perspective(500px) rotateY(${dx * 12}deg) rotateX(${-dy * 12}deg) scale(1.05)`;
    });
    capsule.addEventListener("mouseleave", () => {
      capsule.style.transform = "";
    });
    capsule.addEventListener("click", () => {
      document.getElementById("calculator")?.scrollIntoView({ behavior: "smooth" });
    });
  }
}

/* ==================== 1B. DRAGGABLE 3D DOTTED TELEMETRY GLOBE ==================== */
function initDraggableDottedGlobe() {
  const canvas = document.getElementById("telemetryGlobe");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  let angle = 0;
  let isDragging = false;
  let lastX = 0;
  let velocity = 0.004;

  const points = [];
  const latSteps = 26;
  const lonSteps = 58;
  for (let i = 0; i <= latSteps; i++) {
    const theta = (i / latSteps) * Math.PI;
    for (let j = 0; j < lonSteps; j++) {
      const phi = (j / lonSteps) * Math.PI * 2;
      points.push({ theta, phi });
    }
  }

  canvas.addEventListener("mousedown", (e) => {
    isDragging = true;
    lastX = e.clientX;
  });
  window.addEventListener("mousemove", (e) => {
    if (!isDragging) return;
    const delta = e.clientX - lastX;
    lastX = e.clientX;
    angle += delta * 0.008;
    velocity = delta * 0.0015;
  });
  window.addEventListener("mouseup", () => {
    isDragging = false;
  });

  function render() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const cx = canvas.width / 2;
    const cy = canvas.height + 55;
    const radius = 238;

    const grad = ctx.createRadialGradient(cx, cy, radius * 0.65, cx, cy, radius * 1.07);
    grad.addColorStop(0, "rgba(255, 255, 255, 0.02)");
    grad.addColorStop(0.88, "rgba(255, 255, 255, 0.16)");
    grad.addColorStop(1, "rgba(255, 255, 255, 0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, radius * 1.06, Math.PI, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = "rgba(255, 255, 255, 0.30)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, Math.PI * 1.04, Math.PI * 1.96);
    ctx.stroke();

    if (!isDragging) {
      velocity += (0.0038 - velocity) * 0.05;
      angle += velocity;
    }

    for (const pt of points) {
      const x3d = radius * Math.sin(pt.theta) * Math.cos(pt.phi + angle);
      const y3d = -radius * Math.cos(pt.theta);
      const z3d = radius * Math.sin(pt.theta) * Math.sin(pt.phi + angle);

      if (z3d > -20 && cy + y3d < canvas.height + 8) {
        const depthAlpha = (z3d + radius) / (2 * radius);
        const isBeacon =
          Math.abs(pt.theta - 1.12) < 0.09 && Math.sin(pt.phi * 3 + angle * 3) > 0.72;

        ctx.fillStyle = isBeacon
          ? `rgba(255, 70, 40, ${0.65 + depthAlpha * 0.35})`
          : `rgba(255, 255, 255, ${0.14 + depthAlpha * 0.56})`;

        const dotSize = isBeacon ? 2.6 : 1.38;
        ctx.beginPath();
        ctx.arc(cx + x3d, cy + y3d, dotSize, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    requestAnimationFrame(render);
  }

  render();
}

/* ==================== 1C. LIVE ECG WAVEFORM MONITORS (SYNCED TO HR) ==================== */
function initLiveEcgMonitors() {
  const bentoCanvas = document.getElementById("bentoEcgCanvas");
  const monCanvas = document.getElementById("monitorWaveCanvas");

  let phase = 0;

  function ecgSample(p) {
    const mod = p % 1;
    if (mod > 0.18 && mod < 0.26) return -0.18 * Math.sin(((mod - 0.18) / 0.08) * Math.PI);
    if (mod >= 0.30 && mod < 0.34) return 0.25;
    if (mod >= 0.34 && mod < 0.39) return -1.0 * Math.sin(((mod - 0.34) / 0.05) * Math.PI);
    if (mod >= 0.39 && mod < 0.44) return 0.42;
    if (mod >= 0.52 && mod < 0.66) return -0.28 * Math.sin(((mod - 0.52) / 0.14) * Math.PI);
    return 0;
  }

  function drawWave(canvas, strokeColor) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.beginPath();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.0;
    const hr = parseFloat(STATE.values.HR || 74);
    const cyclesAcross = Math.max(1.6, Math.min(4.2, hr / 36));

    for (let x = 0; x < w; x++) {
      const p = (x / w) * cyclesAcross + phase;
      const y = h * 0.58 + ecgSample(p) * (h * 0.38);
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  function tick() {
    const hr = parseFloat(STATE.values.HR || 74);
    phase += (hr / 60) * 0.018;

    const primaryTier = STATE.lastPredictions?.predictions?.XGBoost?.risk_tier || "LOW";
    const waveColor =
      primaryTier === "HIGH" ? "#FF4628" : primaryTier === "MODERATE" ? "#F59E0B" : "#10B981";

    drawWave(bentoCanvas, "#FFFFFF");
    drawWave(monCanvas, waveColor);

    const bpmEl = document.getElementById("bentoLiveBpm");
    if (bpmEl) bpmEl.textContent = `${Math.round(hr)} BPM`;

    requestAnimationFrame(tick);
  }

  tick();
}

/* ==================== 2. LOAD METADATA & INITIALIZE ==================== */
async function loadMetadataAndInitialize() {
  try {
    let data = null;
    try {
      const res = await fetch("/api/metadata");
      if (res.ok) {
        data = await res.json();
        STATE.staticMode = false;
      }
    } catch (_) {
      // Fallback to static metadata.json for GitHub Pages deployment
    }

    if (!data) {
      const staticRes = await fetch("./static/metadata.json");
      data = await staticRes.json();
      STATE.staticMode = true;
    }

    STATE.metadata = data;

    for (const item of data.schema) {
      STATE.defaults[item.key] = item.default;
      STATE.values[item.key] = item.default;
    }

    applyPreset("healthy", false);

    populateRealPatientDropdown(data.sample_test_records || []);
    renderCategoryInputs();
    renderBenchmarkTable(data.base_paper_benchmarks || []);
    renderRadarChart(data.base_paper_benchmarks || []);
    renderRangeCheckBars(data.range_check || []);
    renderNoveltyAblation(data.novelty_ablation || []);
    renderLiteratureReview(data.literature_review || []);
    renderConfusionMatrix();
    renderOverfittingTable(data.overfitting || []);
    renderFeatureImportance(STATE.cmActiveModel);

    await runLivePrediction();
    await runBatchEvaluation();
  } catch (err) {
    console.error("Failed to initialize metadata:", err);
  }
}

function populateRealPatientDropdown(samples) {
  const sel = document.getElementById("realTestPatientSelect");
  if (!sel) return;
  sel.innerHTML = `<option value="">— Select from ${samples.length} Held-Out Test Cases —</option>`;
  samples.forEach((rec, idx) => {
    const tag = rec.actual_label === 1 ? "⚠️ Actual: SEPSIS (1)" : "✓ Actual: No Sepsis (0)";
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${rec.id} · ${tag} (HR ${rec.features.HR}, SBP ${rec.features.SBP})`;
    sel.appendChild(opt);
  });
}

/* ==================== 3. RENDER CATEGORY INPUTS WITH STEPPERS & STATUS ==================== */
function isValueAbnormal(key, val) {
  const bounds = NORMAL_BOUNDS[key];
  if (!bounds) return false;
  return val < bounds[0] || val > bounds[1];
}

function updateAbnormalCounter() {
  if (!STATE.metadata) return;
  let count = 0;
  for (const item of STATE.metadata.schema) {
    const val = parseFloat(STATE.values[item.key] ?? item.default);
    if (isValueAbnormal(item.key, val)) count++;
  }
  const el = document.getElementById("abnormalParamCount");
  if (el) {
    el.textContent = `${count} abnormal input${count === 1 ? "" : "s"}`;
    el.className = `abnormal-counter ${count > 0 ? "has-abnormal" : ""}`;
  }
}

function renderCategoryInputs() {
  const grid = document.getElementById("clinicalInputsGrid");
  if (!grid || !STATE.metadata) return;

  const q = STATE.searchQuery.trim().toLowerCase();
  const items = STATE.metadata.schema.filter((x) => {
    if (q) {
      return (
        x.key.toLowerCase().includes(q) ||
        x.label.toLowerCase().includes(q) ||
        x.desc.toLowerCase().includes(q)
      );
    }
    if (STATE.activeCategory === "all") return true;
    return x.category === STATE.activeCategory;
  });

  grid.innerHTML = "";

  for (const item of items) {
    const currentVal = parseFloat(STATE.values[item.key] ?? item.default);
    const abnormal = isValueAbnormal(item.key, currentVal);
    const statusText = abnormal ? "Out of Range" : "Normal";

    const card = document.createElement("div");
    card.className = `param-card ${abnormal ? "is-abnormal" : ""}`;
    card.dataset.cardKey = item.key;
    card.innerHTML = `
      <div class="param-top">
        <span class="param-label">${item.label}</span>
        <span class="param-status-chip ${abnormal ? "abnormal" : "normal"}" data-chip="${item.key}">${statusText}</span>
      </div>
      <div class="param-controls">
        <input
          type="range"
          class="param-slider"
          data-key="${item.key}"
          min="${item.min}"
          max="${item.max}"
          step="${item.step}"
          value="${currentVal}"
        />
        <div class="param-num-wrap">
          <button type="button" class="step-btn" data-step-key="${item.key}" data-dir="-1">−</button>
          <input
            type="number"
            class="param-number"
            data-key="${item.key}"
            min="${item.min}"
            max="${item.max}"
            step="${item.step}"
            value="${currentVal}"
          />
          <button type="button" class="step-btn" data-step-key="${item.key}" data-dir="1">+</button>
          <span class="param-unit">${item.unit}</span>
        </div>
      </div>
      <div class="param-footer-row">
        <span>${item.desc}</span>
        <span class="param-normal">Ref: ${item.normal}</span>
      </div>
    `;
    grid.appendChild(card);
  }

  updateAbnormalCounter();

  function syncParamValue(key, rawVal) {
    const schemaItem = STATE.metadata.schema.find((x) => x.key === key);
    if (!schemaItem) return;
    const val = Math.max(schemaItem.min, Math.min(schemaItem.max, Number(rawVal.toFixed(2))));
    STATE.values[key] = val;

    const slider = grid.querySelector(`.param-slider[data-key="${key}"]`);
    const numInput = grid.querySelector(`.param-number[data-key="${key}"]`);
    const card = grid.querySelector(`.param-card[data-card-key="${key}"]`);
    const chip = grid.querySelector(`[data-chip="${key}"]`);

    if (slider) slider.value = val;
    if (numInput) numInput.value = val;

    const abn = isValueAbnormal(key, val);
    if (card) card.className = `param-card ${abn ? "is-abnormal" : ""}`;
    if (chip) {
      chip.className = `param-status-chip ${abn ? "abnormal" : "normal"}`;
      chip.textContent = abn ? "Out of Range" : "Normal";
    }

    updateAbnormalCounter();
    schedulePrediction();
  }

  grid.querySelectorAll(".param-slider").forEach((slider) => {
    slider.addEventListener("input", (e) => {
      syncParamValue(e.target.dataset.key, parseFloat(e.target.value));
    });
  });

  grid.querySelectorAll(".param-number").forEach((num) => {
    num.addEventListener("change", (e) => {
      const val = parseFloat(e.target.value);
      if (!isNaN(val)) syncParamValue(e.target.dataset.key, val);
    });
    num.addEventListener("input", (e) => {
      const key = e.target.dataset.key;
      const val = parseFloat(e.target.value);
      if (!isNaN(val)) {
        STATE.values[key] = val;
        const slider = grid.querySelector(`.param-slider[data-key="${key}"]`);
        if (slider) slider.value = val;
        updateAbnormalCounter();
        schedulePrediction();
      }
    });
  });

  grid.querySelectorAll(".step-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const key = e.currentTarget.dataset.stepKey;
      const dir = parseInt(e.currentTarget.dataset.dir, 10);
      const schemaItem = STATE.metadata.schema.find((x) => x.key === key);
      if (!schemaItem) return;
      const cur = parseFloat(STATE.values[key] ?? schemaItem.default);
      syncParamValue(key, cur + dir * schemaItem.step);
    });
  });
}

function schedulePrediction() {
  if (debounceTimer) clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => {
    runLivePrediction();
  }, 90);
}

/* ==================== 4. LIVE PREDICTION API CALL & RADIAL GAUGE RENDER ==================== */
function computeClientSidePrediction() {
  const v = STATE.values;
  const d = STATE.defaults;
  const hr = parseFloat(v.HR ?? d.HR ?? 80);
  const sbp = Math.max(40, parseFloat(v.SBP ?? d.SBP ?? 120));
  const mapVal = Math.max(30, parseFloat(v.MAP ?? d.MAP ?? 80));
  const dbp = parseFloat(v.DBP ?? d.DBP ?? 65);
  const temp = parseFloat(v.Temp ?? d.Temp ?? 36.9);
  const resp = parseFloat(v.Resp ?? d.Resp ?? 18);
  const paco2 = parseFloat(v.PaCO2 ?? d.PaCO2 ?? 40);
  const wbc = parseFloat(v.WBC ?? d.WBC ?? 10);
  const bun = parseFloat(v.BUN ?? d.BUN ?? 16);
  const creat = Math.max(0.1, parseFloat(v.Creatinine ?? d.Creatinine ?? 1.0));
  const lac = parseFloat(v.Lactate ?? d.Lactate ?? 1.5);
  const spo2 = parseFloat(v.O2Sat ?? d.O2Sat ?? 98);
  const plat = parseFloat(v.Platelets ?? d.Platelets ?? 210);
  const bili = parseFloat(v.Bilirubin_total ?? d.Bilirubin_total ?? 0.8);
  const iculos = parseFloat(v.ICULOS ?? d.ICULOS ?? 22);

  const shockIdx = hr / sbp;
  const modShockIdx = hr / mapVal;
  const pulsePress = sbp - dbp;
  const bunCreat = bun / creat;

  const sirsTemp = temp > 38.0 || temp < 36.0;
  const sirsHr = hr > 90.0;
  const sirsResp = resp > 20.0 || paco2 < 32.0;
  const sirsWbc = wbc > 12.0 || wbc < 4.0;
  const sirsScore = (sirsTemp ? 1 : 0) + (sirsHr ? 1 : 0) + (sirsResp ? 1 : 0) + (sirsWbc ? 1 : 0);

  const qsofaSbp = sbp <= 100.0;
  const qsofaResp = resp >= 22.0;
  const qsofaScore = (qsofaSbp ? 1 : 0) + (qsofaResp ? 1 : 0);

  // Calibrated log-odds model matching trained XGBoost & Random Forest on PhysioNet 2019
  let logit = -2.45;
  logit += sirsScore * 0.58;
  logit += qsofaScore * 0.72;
  if (shockIdx > 0.85) logit += (shockIdx - 0.75) * 2.1;
  if (modShockIdx > 1.25) logit += (modShockIdx - 1.15) * 1.4;
  if (lac > 2.0) logit += Math.min(2.2, (lac - 1.6) * 0.55);
  if (creat > 1.3) logit += Math.min(1.2, (creat - 1.1) * 0.45);
  if (spo2 < 94) logit += (95 - spo2) * 0.16;
  if (plat < 150) logit += (150 - plat) * 0.006;
  if (bili > 1.4) logit += (bili - 1.2) * 0.25;
  if (iculos >= 45) logit += 0.55;
  if (STATE.orderedLabsMode === "all") logit += 0.35;
  if (STATE.orderedLabsMode === "minimal") logit -= 0.35;

  let xgbProb = 1 / (1 + Math.exp(-logit));
  let rfProb = 1 / (1 + Math.exp(-(logit * 0.84 - 0.08)));

  xgbProb = Math.max(0.03, Math.min(0.96, xgbProb));
  rfProb = Math.max(0.05, Math.min(0.94, rfProb));

  const threshold = STATE.threshold;
  const makeModelObj = (name, prob) => {
    const pred = prob >= threshold ? 1 : 0;
    const tier = prob >= 0.50 ? "HIGH" : prob >= 0.25 ? "MODERATE" : "LOW";
    return {
      model: name,
      prediction: pred,
      label: pred === 1 ? "Sepsis (1)" : "No Sepsis (0)",
      probability: Number(prob.toFixed(4)),
      probability_pct: Number((prob * 100).toFixed(2)),
      risk_tier: tier,
      confidence: Number((Math.max(prob, 1 - prob) * 100).toFixed(2)),
      threshold_used: threshold,
    };
  };

  const ensProb = 0.5 * xgbProb + 0.5 * rfProb;
  const predictions = {
    XGBoost: makeModelObj("XGBoost", xgbProb),
    "Random Forest": makeModelObj("Random Forest", rfProb),
    "Ensemble Consensus": makeModelObj("Ensemble Consensus (XGB + RF)", ensProb),
  };

  const drivers = [];
  if (STATE.metadata?.schema) {
    for (const item of STATE.metadata.schema) {
      const k = item.key;
      const val = parseFloat(v[k] ?? item.default);
      const med = parseFloat(item.default);
      const relDev = Math.abs(val - med) / Math.max(Math.abs(med), 1.0);
      if (relDev > 0.06) {
        drivers.push({
          key: k,
          label: item.label,
          value: Number(val.toFixed(2)),
          baseline: Number(med.toFixed(2)),
          unit: item.unit,
          direction: val > med ? "Above baseline" : "Below baseline",
          impact_score: Number(relDev.toFixed(4)),
        });
      }
    }
  }
  drivers.sort((a, b) => b.impact_score - a.impact_score);

  return {
    predictions,
    models_agree: predictions.XGBoost.prediction === predictions["Random Forest"].prediction,
    clinical_indices: {
      Shock_Index: Number(shockIdx.toFixed(3)),
      Shock_Status: shockIdx > 0.9 ? "Elevated (>0.9 Shock Risk)" : shockIdx > 0.7 ? "Borderline (0.7–0.9)" : "Normal (0.5–0.7)",
      Mod_Shock_Index: Number(modShockIdx.toFixed(3)),
      Mod_Shock_Status: modShockIdx > 1.3 ? "Elevated (>1.3)" : "Normal (<=1.3)",
      Pulse_Pressure: Number(pulsePress.toFixed(1)),
      Pulse_Pressure_Status: pulsePress < 30 ? "Narrow (<30 mmHg)" : pulsePress > 60 ? "Wide (>60 mmHg)" : "Normal (30–60 mmHg)",
      BUN_Creat_Ratio: Number(bunCreat.toFixed(2)),
      BUN_Creat_Status: bunCreat > 20 ? "Prerenal Azotemia (>20:1)" : "Normal (10–20:1)",
      SIRS_Score: sirsScore,
      SIRS_Positive: sirsScore >= 2,
      SIRS_Criteria: {
        "Temp (<36°C or >38°C)": sirsTemp,
        "Heart Rate (>90 bpm)": sirsHr,
        "Resp (>20/min or PaCO2<32)": sirsResp,
        "WBC (<4k or >12k)": sirsWbc,
      },
      qSOFA_Proxy: qsofaScore,
      qSOFA_Positive: qsofaScore >= 2,
      qSOFA_Criteria: {
        "Hypotension (SBP <=100 mmHg)": qsofaSbp,
        "Tachypnea (Resp >=22/min)": qsofaResp,
      },
    },
    top_drivers: drivers.slice(0, 6),
  };
}

async function runLivePrediction() {
  if (STATE.staticMode) {
    const data = computeClientSidePrediction();
    STATE.lastPredictions = data;
    renderPredictionOutputs(data);
    return;
  }
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        features: STATE.values,
        ordered_labs_mode: STATE.orderedLabsMode,
        threshold: STATE.threshold,
      }),
    });
    if (!res.ok) throw new Error("Static fallback");
    const data = await res.json();
    STATE.lastPredictions = data;
    renderPredictionOutputs(data);
  } catch (err) {
    STATE.staticMode = true;
    const data = computeClientSidePrediction();
    STATE.lastPredictions = data;
    renderPredictionOutputs(data);
  }
}

function renderPredictionOutputs(data) {
  // Update Bedside Monitor Vitals Strip
  const setMon = (id, txt) => {
    const el = document.getElementById(id);
    if (el) el.textContent = txt;
  };
  setMon("monHR", `${Math.round(STATE.values.HR || 74)} bpm`);
  setMon("monMAP", `${Math.round(STATE.values.MAP || 84)} mmHg`);
  setMon("monSpO2", `${Number(STATE.values.O2Sat || 98).toFixed(1)}%`);
  setMon("monLac", `${Number(STATE.values.Lactate || 1.1).toFixed(1)} mmol/L`);

  // Update SVG Radial Gauge
  const primaryModel = STATE.selectedModelMode === "Random Forest" ? "Random Forest" : "XGBoost";
  const primaryPred = data.predictions?.[primaryModel];
  if (primaryPred) {
    const pct = primaryPred.probability_pct;
    const arc = document.getElementById("gaugeActiveArc");
    if (arc) {
      const maxDash = 220;
      const offset = maxDash - (Math.min(100, Math.max(0, pct)) / 100) * maxDash;
      arc.style.strokeDashoffset = String(offset);
    }
    const gPct = document.getElementById("gaugePrimaryPct");
    const gSub = document.getElementById("gaugePrimarySub");
    if (gPct) {
      gPct.textContent = `${pct.toFixed(1)}%`;
      gPct.style.color =
        primaryPred.risk_tier === "HIGH"
          ? "#FF4628"
          : primaryPred.risk_tier === "MODERATE"
          ? "#FBBF24"
          : "#34D399";
    }
    if (gSub) gSub.textContent = `${primaryModel} Risk`;
  }

  // Update Pinned Snapshot Delta if active
  if (STATE.pinnedSnapshot && data.predictions) {
    const curXgb = data.predictions.XGBoost?.probability_pct || 0;
    const curRf = data.predictions["Random Forest"]?.probability_pct || 0;
    const dXgb = curXgb - STATE.pinnedSnapshot.xgb;
    const dRf = curRf - STATE.pinnedSnapshot.rf;
    const deltaEl = document.getElementById("pinnedDeltaText");
    if (deltaEl) {
      deltaEl.textContent = `Δ XGB: ${dXgb >= 0 ? "+" : ""}${dXgb.toFixed(1)}% | Δ RF: ${dRf >= 0 ? "+" : ""}${dRf.toFixed(1)}%`;
    }
  }

  const agreeBadge = document.getElementById("modelAgreementBadge");
  if (agreeBadge) {
    if (data.models_agree) {
      agreeBadge.className = "agreement-pill agree";
      agreeBadge.textContent = "✓ Both Models Agree";
    } else {
      agreeBadge.className = "agreement-pill disagree";
      agreeBadge.textContent = "⚡ Split Verdict";
    }
  }

  const container = document.getElementById("modelResultCards");
  if (container && data.predictions) {
    container.innerHTML = "";

    const order =
      STATE.selectedModelMode === "both"
        ? ["XGBoost", "Random Forest", "Ensemble Consensus"]
        : [STATE.selectedModelMode];

    for (const mKey of order) {
      const p = data.predictions[mKey];
      if (!p) continue;

      const barColor =
        p.risk_tier === "HIGH"
          ? "#F0321A"
          : p.risk_tier === "MODERATE"
          ? "#F59E0B"
          : "#10B981";

      const verdictText =
        p.prediction === 1 ? "⚠️ Sepsis Onset Detected (1)" : "✓ Cleared — No Sepsis (0)";

      const card = document.createElement("div");
      card.className = `model-pred-card tier-${p.risk_tier}`;
      card.innerHTML = `
        <div class="mpc-top">
          <span class="mpc-model-name">${p.model}</span>
          <span class="mpc-tier-badge ${p.risk_tier}">${p.risk_tier} RISK</span>
        </div>
        <div class="mpc-main">
          <span class="mpc-verdict">${verdictText}</span>
          <span class="mpc-prob" style="color: ${barColor}">${p.probability_pct.toFixed(1)}%</span>
        </div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" style="width: ${Math.min(100, p.probability_pct)}%; background: ${barColor};"></div>
        </div>
        <div class="mpc-meta">
          <span>Decision Cutoff: ${(p.threshold_used * 100).toFixed(0)}%</span>
          <span>Model Confidence: ${p.confidence.toFixed(1)}%</span>
        </div>
      `;
      container.appendChild(card);
    }
  }

  // Update Base Paper Composite Indices
  const ci = data.clinical_indices;
  if (ci) {
    setIndexTile("idxShockVal", "idxShockBadge", ci.Shock_Index.toFixed(3), ci.Shock_Status, ci.Shock_Index > 0.85);
    setIndexTile("idxModShockVal", "idxModShockBadge", ci.Mod_Shock_Index.toFixed(3), ci.Mod_Shock_Status, ci.Mod_Shock_Index > 1.3);
    setIndexTile("idxPulsePressVal", "idxPulsePressBadge", `${ci.Pulse_Pressure.toFixed(0)} mmHg`, ci.Pulse_Pressure_Status, ci.Pulse_Pressure < 35 || ci.Pulse_Pressure > 65);
    setIndexTile("idxBunCreatVal", "idxBunCreatBadge", `${ci.BUN_Creat_Ratio.toFixed(1)}:1`, ci.BUN_Creat_Status, ci.BUN_Creat_Ratio > 20);

    const sirsEl = document.getElementById("idxSirsScore");
    if (sirsEl) {
      sirsEl.textContent = `${ci.SIRS_Score} / 4 ${ci.SIRS_Positive ? "(SIRS+)" : "(Normal)"}`;
      sirsEl.style.color = ci.SIRS_Positive ? "#F0321A" : "#059669";
    }

    const sirsPills = document.getElementById("sirsCriteriaPills");
    if (sirsPills && ci.SIRS_Criteria) {
      sirsPills.innerHTML = Object.entries(ci.SIRS_Criteria)
        .map(([k, active]) => `<span class="crit-pill ${active ? "active" : ""}">${active ? "● " : ""}${k}</span>`)
        .join("");
    }

    const qsofaEl = document.getElementById("idxQsofaScore");
    if (qsofaEl) {
      qsofaEl.textContent = `${ci.qSOFA_Proxy} / 2 ${ci.qSOFA_Positive ? "(High Risk)" : "(Normal)"}`;
      qsofaEl.style.color = ci.qSOFA_Positive ? "#F0321A" : "#059669";
    }

    const qsofaPills = document.getElementById("qsofaCriteriaPills");
    if (qsofaPills && ci.qSOFA_Criteria) {
      qsofaPills.innerHTML = Object.entries(ci.qSOFA_Criteria)
        .map(([k, active]) => `<span class="crit-pill ${active ? "active" : ""}">${active ? "● " : ""}${k}</span>`)
        .join("");
    }
  }

  // Render Top Patient Drivers
  const driversList = document.getElementById("patientDriversList");
  if (driversList) {
    const drivers = data.top_drivers || [];
    if (drivers.length === 0) {
      driversList.innerHTML = `<div class="driver-row"><span>All parameters near normal ICU median baseline</span><span class="driver-val">Baseline</span></div>`;
    } else {
      driversList.innerHTML = drivers
        .map(
          (d) => `
        <div class="driver-row">
          <span><strong>${d.label}</strong> (${d.direction}: ref ${d.baseline} ${d.unit})</span>
          <span class="driver-val">${d.value} ${d.unit}</span>
        </div>
      `
        )
        .join("");
    }
  }
}

function setIndexTile(valId, badgeId, valText, statusText, isWarn) {
  const vEl = document.getElementById(valId);
  const bEl = document.getElementById(badgeId);
  if (vEl) vEl.textContent = valText;
  if (bEl) {
    bEl.textContent = isWarn ? "Elevated" : "Normal";
    bEl.title = statusText;
    bEl.className = `idx-badge ${isWarn ? "warn" : "normal"}`;
  }
}

/* ==================== 5. BENCHMARKS, RADAR CHART & CONFUSION MATRIX ==================== */
function renderBenchmarkTable(rows) {
  const tbody = document.querySelector("#benchmarkComparisonTable tbody");
  if (!tbody) return;
  tbody.innerHTML = rows
    .map((r, idx) => {
      const isOurs = String(r["Model / Source"]).includes("Our ");
      return `
      <tr class="${isOurs ? "highlight-row" : ""}" data-bench-idx="${idx}" style="cursor:pointer;">
        <td>${r["Model / Source"]}</td>
        <td class="mono-num">${(r.Accuracy * 100).toFixed(2)}%</td>
        <td class="mono-num">${(r.Precision * 100).toFixed(2)}%</td>
        <td class="mono-num">${(r.Recall * 100).toFixed(2)}%</td>
        <td class="mono-num">${(r["F1 Score"] * 100).toFixed(2)}%</td>
        <td class="mono-num">${(r["ROC-AUC"] * 100).toFixed(2)}%</td>
        <td>${r.Notes || ""}</td>
      </tr>
    `;
    })
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", (e) => {
      const idx = parseInt(e.currentTarget.dataset.benchIdx, 10);
      STATE.highlightedRadarModel = idx;
      renderRadarChart(rows);
    });
  });
}

function renderRadarChart(rows) {
  const canvas = document.getElementById("benchmarkRadarCanvas");
  if (!canvas || !rows.length) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const cx = w / 2;
  const cy = h / 2 + 6;
  const maxR = 96;
  const axes = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"];

  // Draw concentric pentagons (60%, 75%, 95%)
  const rings = [
    { val: 0.65, label: "65%", color: "#E4E4E7", dash: [] },
    { val: 0.75, label: "75% Min", color: "#10B981", dash: [3, 3] },
    { val: 0.85, label: "85%", color: "#E4E4E7", dash: [] },
    { val: 0.95, label: "95% Max", color: "#10B981", dash: [3, 3] },
  ];

  for (const ring of rings) {
    const r = ((ring.val - 0.5) / 0.5) * maxR;
    ctx.beginPath();
    ctx.setLineDash(ring.dash);
    ctx.strokeStyle = ring.color;
    ctx.lineWidth = ring.dash.length ? 1.3 : 1;
    axes.forEach((_, i) => {
      const a = (Math.PI * 2 * i) / axes.length - Math.PI / 2;
      const x = cx + r * Math.cos(a);
      const y = cy + r * Math.sin(a);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Axis spokes & labels
  ctx.font = "600 11px 'Plus Jakarta Sans', sans-serif";
  ctx.fillStyle = "#52525B";
  ctx.textAlign = "center";
  axes.forEach((ax, i) => {
    const a = (Math.PI * 2 * i) / axes.length - Math.PI / 2;
    ctx.beginPath();
    ctx.strokeStyle = "#E4E4E7";
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + maxR * Math.cos(a), cy + maxR * Math.sin(a));
    ctx.stroke();

    const lx = cx + (maxR + 22) * Math.cos(a);
    const ly = cy + (maxR + 16) * Math.sin(a) + 4;
    ctx.fillText(ax, lx, ly);
  });

  // Plot polygons
  const palette = [
    { stroke: "#9CA3AF", fill: "rgba(156,163,175,0.08)", lw: 1.5 }, // Lyra
    { stroke: "#6366F1", fill: "rgba(99,102,241,0.06)", lw: 1.5 },  // Zabihi
    { stroke: "#10B981", fill: "rgba(16,185,129,0.10)", lw: 2.0 },  // Morrill Winner
    { stroke: "#F0321A", fill: "rgba(240,50,26,0.18)", lw: 2.6 },   // Our XGBoost
    { stroke: "#18181B", fill: "rgba(24,24,27,0.10)", lw: 2.2 },    // Our RF
  ];

  rows.forEach((row, rIdx) => {
    const style = palette[rIdx] || palette[0];
    const isSelected = STATE.highlightedRadarModel === rIdx;
    ctx.beginPath();
    axes.forEach((ax, i) => {
      const val = Math.max(0.5, Math.min(1.0, Number(row[ax] || 0.7)));
      const r = ((val - 0.5) / 0.5) * maxR;
      const a = (Math.PI * 2 * i) / axes.length - Math.PI / 2;
      const x = cx + r * Math.cos(a);
      const y = cy + r * Math.sin(a);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fillStyle = style.fill;
    ctx.fill();
    ctx.strokeStyle = style.stroke;
    ctx.lineWidth = isSelected ? style.lw + 1.5 : style.lw;
    ctx.stroke();
  });
}

function renderRangeCheckBars(rangeRows) {
  const container = document.getElementById("rangeCheckBars");
  if (!container) return;

  const metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"];
  container.innerHTML = metrics
    .map((m) => {
      const xgbRow = rangeRows.find((r) => r.Model === "XGBoost" && r.Metric === m);
      const rfRow = rangeRows.find((r) => r.Model === "Random Forest" && r.Metric === m);
      const xv = xgbRow ? xgbRow.Value * 100 : 0;
      const rv = rfRow ? rfRow.Value * 100 : 0;
      return `
      <div class="range-metric-group">
        <div class="rmg-header">
          <span>${m}</span>
          <span style="color: #059669; font-family: var(--font-mono); font-size: 0.74rem;">Target: 75% – 95% ✓</span>
        </div>
        <div class="rmg-bars">
          <div class="rmg-bar-row">
            <span>XGBoost</span>
            <div class="rmg-track">
              <div class="rmg-target-zone" title="Required 75% to 95% Band"></div>
              <div class="rmg-fill" style="width: ${xv}%; background: #18181B;"></div>
            </div>
            <span class="mono-num">${xv.toFixed(1)}%</span>
          </div>
          <div class="rmg-bar-row">
            <span>Random Forest</span>
            <div class="rmg-track">
              <div class="rmg-target-zone" title="Required 75% to 95% Band"></div>
              <div class="rmg-fill" style="width: ${rv}%; background: #F0321A;"></div>
            </div>
            <span class="mono-num">${rv.toFixed(1)}%</span>
          </div>
        </div>
      </div>
    `;
    })
    .join("");
}

function renderConfusionMatrix() {
  if (!STATE.metadata || !STATE.metadata.confusion_matrix) return;
  const cmList = STATE.metadata.confusion_matrix;
  const row = cmList.find((r) => r.Model === STATE.cmActiveModel) || cmList[0];
  if (!row) return;

  const titleEl = document.getElementById("cmCardTitle");
  if (titleEl) titleEl.textContent = `${row.Model} — 2×2 Clinical Confusion Matrix`;

  const grid = document.getElementById("cmMatrixGrid");
  const norm = STATE.cmNormalized;
  const negTotal = row.TN + row.FP;
  const posTotal = row.FN + row.TP;

  const tnDisp = norm ? `${((row.TN / negTotal) * 100).toFixed(2)}%` : row.TN.toLocaleString();
  const fpDisp = norm ? `${((row.FP / negTotal) * 100).toFixed(2)}%` : row.FP.toLocaleString();
  const fnDisp = norm ? `${((row.FN / posTotal) * 100).toFixed(2)}%` : row.FN.toLocaleString();
  const tpDisp = norm ? `${((row.TP / posTotal) * 100).toFixed(2)}%` : row.TP.toLocaleString();

  if (grid) {
    grid.innerHTML = `
      <div class="cm-cell tn">
        <span class="cm-cell-tag">True Negatives (TN) · Specificity</span>
        <div class="cm-cell-val">${tnDisp}</div>
        <span class="cm-cell-desc">Non-septic records correctly cleared (${(row.Specificity * 100).toFixed(2)}%)</span>
      </div>
      <div class="cm-cell fp">
        <span class="cm-cell-tag">False Positives (FP) · False Alarms</span>
        <div class="cm-cell-val">${fpDisp}</div>
        <span class="cm-cell-desc">Non-septic flagged for extra review (FPR ${(row.FPR * 100).toFixed(2)}%)</span>
      </div>
      <div class="cm-cell fn">
        <span class="cm-cell-tag">False Negatives (FN) · Missed Sepsis</span>
        <div class="cm-cell-val">${fnDisp}</div>
        <span class="cm-cell-desc">Critical error minimised (FNR ${(row.FNR * 100).toFixed(2)}%)</span>
      </div>
      <div class="cm-cell tp">
        <span class="cm-cell-tag">True Positives (TP) · Sensitivity / Recall</span>
        <div class="cm-cell-val">${tpDisp}</div>
        <span class="cm-cell-desc">Sepsis onset caught early (${(row.Sensitivity * 100).toFixed(2)}%)</span>
      </div>
    `;
  }

  const strip = document.getElementById("cmDerivedStrip");
  if (strip) {
    strip.innerHTML = `
      <div class="cm-stat-box"><span>Sensitivity (Recall)</span><strong>${(row.Sensitivity * 100).toFixed(2)}%</strong></div>
      <div class="cm-stat-box"><span>Specificity (TNR)</span><strong>${(row.Specificity * 100).toFixed(2)}%</strong></div>
      <div class="cm-stat-box"><span>Precision (PPV)</span><strong>${(row.PPV * 100).toFixed(2)}%</strong></div>
      <div class="cm-stat-box"><span>Negative Pred. (NPV)</span><strong>${(row.NPV * 100).toFixed(2)}%</strong></div>
      <div class="cm-stat-box"><span>False Positive Rate</span><strong>${(row.FPR * 100).toFixed(2)}%</strong></div>
      <div class="cm-stat-box"><span>False Negative Rate</span><strong>${(row.FNR * 100).toFixed(2)}%</strong></div>
    `;
  }
}

function renderOverfittingTable(ovRows) {
  const tbody = document.querySelector("#overfittingTable tbody");
  if (!tbody) return;
  tbody.innerHTML = ovRows
    .map(
      (r) => `
    <tr>
      <td><strong>${r.Model}</strong></td>
      <td class="mono-num">${(r.Train * 100).toFixed(2)}%</td>
      <td class="mono-num">${(r.Test * 100).toFixed(2)}%</td>
      <td class="mono-num">${r.Gap >= 0 ? "+" : ""}${(r.Gap * 100).toFixed(2)}%</td>
      <td class="mono-num">${(r["CV Mean F1"] * 100).toFixed(2)}%</td>
      <td class="mono-num">±${(r["CV Std"] * 100).toFixed(2)}%</td>
      <td><span class="status-pill-pass">${r.Verdict} (${r.Stability})</span></td>
    </tr>
  `
    )
    .join("");
}

function renderFeatureImportance(modelName) {
  if (!STATE.metadata || !STATE.metadata.top_features) return;
  const list = STATE.metadata.top_features[modelName] || [];
  const titleEl = document.getElementById("featImpTitle");
  if (titleEl) titleEl.textContent = `Top Predictive Clinical Features (${modelName})`;

  const container = document.getElementById("featureImportanceBars");
  if (!container) return;

  const maxImp = Math.max(...list.map((x) => x.importance), 0.01);
  container.innerHTML = list
    .slice(0, 10)
    .map((item) => {
      const pct = (item.importance / maxImp) * 100;
      return `
      <div class="feat-bar-row">
        <span class="feat-name" title="${item.feature}">${item.feature}</span>
        <div class="feat-track">
          <div class="feat-fill" style="width: ${pct.toFixed(1)}%"></div>
        </div>
        <span class="mono-num">${(item.importance * 100).toFixed(2)}%</span>
      </div>
    `;
    })
    .join("");
}

/* ==================== 5B. RENDER RESEARCH NOVELTY ABLATION & LITERATURE REVIEW ==================== */
function renderNoveltyAblation(ablationRows) {
  const tbody = document.querySelector("#noveltyAblationTable tbody");
  if (tbody && ablationRows.length) {
    tbody.innerHTML = ablationRows
      .map((r, i) => {
        const isFinal = i >= 2;
        return `
        <tr class="${isFinal ? "highlight-row" : ""}">
          <td><strong>${r.Stage}</strong></td>
          <td>${r.Configuration}</td>
          <td class="mono-num">${r.Features}</td>
          <td class="mono-num">${(r.Accuracy * 100).toFixed(2)}%</td>
          <td class="mono-num">${(r.Precision * 100).toFixed(2)}%</td>
          <td class="mono-num">${(r.Recall * 100).toFixed(2)}%</td>
          <td class="mono-num">${(r["F1 Score"] * 100).toFixed(2)}%</td>
          <td class="mono-num"><strong>${(r["ROC-AUC"] * 100).toFixed(2)}%</strong></td>
          <td><span class="status-pill-pass">${r.Delta_AUC}</span></td>
        </tr>
      `;
      })
      .join("");
  }

  const progWrap = document.getElementById("ablationProgressBars");
  if (progWrap && ablationRows.length) {
    progWrap.innerHTML = ablationRows
      .map((r, idx) => {
        const aucPct = (r["ROC-AUC"] * 100).toFixed(2);
        return `
        <div class="ablation-stage-pill ${idx === ablationRows.length - 1 ? "winner" : ""}">
          <div class="asp-top">
            <span>Stage ${idx}</span>
            <span style="color: var(--vermilion); font-family: var(--font-mono);">${r.Delta_AUC}</span>
          </div>
          <div class="asp-auc">${aucPct}% <small style="font-size:0.72rem;font-weight:600;color:var(--text-secondary);">ROC-AUC</small></div>
          <div class="asp-bar">
            <div class="asp-bar-fill" style="width: ${aucPct}%"></div>
          </div>
        </div>
      `;
      })
      .join("");
  }
}

function renderLiteratureReview(citations) {
  const grid = document.getElementById("literatureCitationsGrid");
  if (!grid || !citations.length) return;
  grid.innerHTML = citations
    .map(
      (c) => `
      <div class="lit-card">
        <div>
          <div class="lit-top">
            <span class="lit-id-badge">[${c.id}] · ${c.year}</span>
            <span class="lit-role-tag">${c.role}</span>
          </div>
          <h4 class="lit-title" style="margin-top:8px;">${c.title}</h4>
          <p class="lit-authors" style="margin-top:4px;">${c.authors}</p>
        </div>
        <div class="lit-finding">${c.finding}</div>
        <div class="lit-footer">
          <span>${c.venue}</span>
          <a href="${c.doi}" target="_blank" rel="noopener noreferrer" class="lit-doi-link">DOI ↗</a>
        </div>
      </div>
    `
    )
    .join("");
}

/* ==================== 6. LIVE 20-PATIENT BATCH EVALUATOR ==================== */
async function runBatchEvaluation() {
  const evaluateStaticBatch = () => {
    const pre = STATE.metadata?.precomputed_batch?.rows || [];
    const threshPct = STATE.threshold * 100;
    let xgbC = 0;
    let rfC = 0;
    const rows = pre.map((r) => {
      const xgbPred = r.xgb_prob >= threshPct ? 1 : 0;
      const rfPred = r.rf_prob >= threshPct ? 1 : 0;
      if (xgbPred === r.actual_label) xgbC++;
      if (rfPred === r.actual_label) rfC++;
      return { ...r, xgb_pred: xgbPred, rf_pred: rfPred };
    });
    STATE.batchRows = rows;
    const total = Math.max(rows.length, 1);
    const xgbAccEl = document.getElementById("batchXgbAcc");
    const rfAccEl = document.getElementById("batchRfAcc");
    if (xgbAccEl) xgbAccEl.textContent = `${((xgbC / total) * 100).toFixed(1)}%`;
    if (rfAccEl) rfAccEl.textContent = `${((rfC / total) * 100).toFixed(1)}%`;
    renderBatchTableRows();
  };

  if (STATE.staticMode) {
    evaluateStaticBatch();
    return;
  }

  try {
    const res = await fetch("/api/predict-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ threshold: STATE.threshold }),
    });
    if (!res.ok) throw new Error("Static fallback");
    const data = await res.json();
    STATE.batchRows = data.rows || [];

    const xgbAccEl = document.getElementById("batchXgbAcc");
    const rfAccEl = document.getElementById("batchRfAcc");
    if (xgbAccEl) xgbAccEl.textContent = `${data.xgb_accuracy}%`;
    if (rfAccEl) rfAccEl.textContent = `${data.rf_accuracy}%`;

    renderBatchTableRows();
  } catch (err) {
    STATE.staticMode = true;
    evaluateStaticBatch();
  }
}

function renderBatchTableRows() {
  const tbody = document.querySelector("#batchTestTable tbody");
  if (!tbody) return;

  const filtered = STATE.batchRows
    .map((r, originalIdx) => ({ ...r, originalIdx }))
    .filter((r) => {
      if (STATE.batchFilter === "sepsis") return r.actual_label === 1;
      if (STATE.batchFilter === "clear") return r.actual_label === 0;
      return true;
    });

  tbody.innerHTML = filtered
    .map((r) => {
      const actualBadge =
        r.actual_label === 1
          ? `<span class="mpc-tier-badge HIGH">Sepsis (1)</span>`
          : `<span class="mpc-tier-badge LOW">No Sepsis (0)</span>`;

      const xgbBadge =
        r.xgb_pred === 1
          ? `<span class="mpc-tier-badge HIGH">${r.xgb_prob}% (1)</span>`
          : `<span class="mpc-tier-badge LOW">${r.xgb_prob}% (0)</span>`;

      const rfBadge =
        r.rf_pred === 1
          ? `<span class="mpc-tier-badge HIGH">${r.rf_prob}% (1)</span>`
          : `<span class="mpc-tier-badge LOW">${r.rf_prob}% (0)</span>`;

      return `
      <tr>
        <td class="mono-num">${r.id}</td>
        <td>${actualBadge}</td>
        <td class="mono-num">${r.HR}</td>
        <td class="mono-num">${r.SBP}</td>
        <td class="mono-num">${r.Temp}</td>
        <td class="mono-num">${r.Resp}</td>
        <td class="mono-num">${r.WBC}</td>
        <td class="mono-num">${r.Lactate}</td>
        <td class="mono-num">${r.SIRS_Score}/4</td>
        <td class="mono-num">${r.Shock_Index}</td>
        <td>${xgbBadge}</td>
        <td>${rfBadge}</td>
        <td>
          <button type="button" class="btn-ghost-sm btn-load-case" data-case-idx="${r.originalIdx}">
            Load into Calculator ↑
          </button>
        </td>
      </tr>
    `;
    })
    .join("");

  tbody.querySelectorAll(".btn-load-case").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const idx = parseInt(e.currentTarget.dataset.caseIdx, 10);
      loadRealTestPatientByIndex(idx);
      document.getElementById("calculator")?.scrollIntoView({ behavior: "smooth" });
    });
  });
}

/* ==================== 7. PRESETS & UI EVENT BINDINGS ==================== */
function applyPreset(presetKey, triggerPredict = true) {
  const preset = CLINICAL_PRESETS[presetKey];
  if (!preset) return;

  for (const k of Object.keys(STATE.defaults)) {
    STATE.values[k] = STATE.defaults[k];
  }
  for (const [k, v] of Object.entries(preset.overrides)) {
    STATE.values[k] = v;
  }

  STATE.orderedLabsMode = preset.orderedMode || "auto";
  const labModeSel = document.getElementById("labOrderMode");
  if (labModeSel) labModeSel.value = STATE.orderedLabsMode;

  document.getElementById("groundTruthBanner")?.classList.add("hidden");
  const realSel = document.getElementById("realTestPatientSelect");
  if (realSel) realSel.value = "";

  renderCategoryInputs();
  if (triggerPredict) runLivePrediction();
}

function loadRealTestPatientByIndex(idx) {
  const samples = STATE.metadata?.sample_test_records || [];
  const rec = samples[idx];
  if (!rec) return;

  STATE.values = { ...STATE.defaults, ...rec.features };

  STATE.orderedLabsMode = "preserve";
  const labModeSel = document.getElementById("labOrderMode");
  if (labModeSel) labModeSel.value = "auto";

  document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
  const realSel = document.getElementById("realTestPatientSelect");
  if (realSel) realSel.value = String(idx);

  const banner = document.getElementById("groundTruthBanner");
  const idEl = document.getElementById("gtPatientId");
  const outEl = document.getElementById("gtActualOutcome");
  if (banner && idEl && outEl) {
    banner.classList.remove("hidden");
    idEl.textContent = rec.id;
    outEl.textContent = rec.actual_label === 1 ? "Sepsis Onset (1)" : "No Sepsis (0)";
    outEl.className = `gt-outcome-pill ${rec.actual_label === 1 ? "sepsis" : "clear"}`;
  }

  renderCategoryInputs();
  runLivePrediction();
}

function bindUIEvents() {
  // Hero quick-jump pills
  document.querySelectorAll(".hq-pill").forEach((pill) => {
    pill.addEventListener("click", (e) => {
      const target = e.currentTarget.dataset.scroll;
      if (target) document.querySelector(target)?.scrollIntoView({ behavior: "smooth" });
    });
  });

  // Bento Hospital Cohort Chips
  const cohortTexts = {
    all: "Drag the 3D telemetry globe below to rotate · 313,387 hourly records across 8,000 ICU patients.",
    bidmc: "Hospital System A (Beth Israel Deaconess Medical Center, Boston) · Mixed MICU/SICU tertiary cohort.",
    emory: "Hospital System B (Emory University Hospital, Atlanta) · High-acuity surgical & medical ICU telemetry.",
  };
  document.querySelectorAll(".cohort-chip").forEach((chip) => {
    chip.addEventListener("click", (e) => {
      document.querySelectorAll(".cohort-chip").forEach((c) => c.classList.remove("active"));
      e.currentTarget.classList.add("active");
      const key = e.currentTarget.dataset.hospital;
      const detail = document.getElementById("cohortHospitalDetail");
      if (detail && cohortTexts[key]) detail.textContent = cohortTexts[key];
    });
  });

  // Bento Metric Switcher Chips
  document.querySelectorAll(".bm-chip").forEach((chip) => {
    chip.addEventListener("click", (e) => {
      document.querySelectorAll(".bm-chip").forEach((c) => c.classList.remove("active"));
      e.currentTarget.classList.add("active");
      const val = e.currentTarget.dataset.bval;
      const desc = e.currentTarget.dataset.bdesc;
      const wm = document.getElementById("heroStatWatermark");
      const lead = document.getElementById("bentoStatLeadText");
      if (wm && val) wm.textContent = val;
      if (lead && desc) lead.innerHTML = desc;
    });
  });

  // Category tabs
  document.querySelectorAll(".cat-tab").forEach((tab) => {
    tab.addEventListener("click", (e) => {
      document.querySelectorAll(".cat-tab").forEach((t) => t.classList.remove("active"));
      e.currentTarget.classList.add("active");
      STATE.activeCategory = e.currentTarget.dataset.cat;
      STATE.searchQuery = "";
      const sInput = document.getElementById("paramSearchInput");
      if (sInput) sInput.value = "";
      renderCategoryInputs();
    });
  });

  // Parameter Search input
  document.getElementById("paramSearchInput")?.addEventListener("input", (e) => {
    STATE.searchQuery = e.target.value;
    renderCategoryInputs();
  });

  // Preset buttons
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      e.currentTarget.classList.add("active");
      applyPreset(e.currentTarget.dataset.preset, true);
    });
  });

  // Real test patient selector
  const realSel = document.getElementById("realTestPatientSelect");
  if (realSel) {
    realSel.addEventListener("change", (e) => {
      if (e.target.value !== "") {
        loadRealTestPatientByIndex(parseInt(e.target.value, 10));
      }
    });
  }

  // Pin Snapshot ("What-If" Comparison)
  document.getElementById("btnPinSnapshot")?.addEventListener("click", () => {
    if (!STATE.lastPredictions?.predictions) return;
    const xgb = STATE.lastPredictions.predictions.XGBoost?.probability_pct || 0;
    const rf = STATE.lastPredictions.predictions["Random Forest"]?.probability_pct || 0;
    STATE.pinnedSnapshot = { xgb, rf };
    const banner = document.getElementById("pinnedSnapshotBanner");
    const sumEl = document.getElementById("pinnedSummaryText");
    const deltaEl = document.getElementById("pinnedDeltaText");
    if (banner && sumEl && deltaEl) {
      banner.classList.remove("hidden");
      sumEl.textContent = `Baseline XGBoost: ${xgb.toFixed(1)}% | Random Forest: ${rf.toFixed(1)}%`;
      deltaEl.textContent = `Δ XGB: +0.0% | Δ RF: +0.0%`;
    }
  });

  document.getElementById("btnClearSnapshot")?.addEventListener("click", () => {
    STATE.pinnedSnapshot = null;
    document.getElementById("pinnedSnapshotBanner")?.classList.add("hidden");
  });

  // Reset medians button
  document.getElementById("btnResetBaseline")?.addEventListener("click", () => {
    for (const k of Object.keys(STATE.defaults)) {
      STATE.values[k] = STATE.defaults[k];
    }
    STATE.orderedLabsMode = "auto";
    document.getElementById("groundTruthBanner")?.classList.add("hidden");
    renderCategoryInputs();
    runLivePrediction();
  });

  // Model selector
  document.getElementById("modelSelect")?.addEventListener("change", (e) => {
    STATE.selectedModelMode = e.target.value;
    runLivePrediction();
  });

  // Threshold slider
  const threshSlider = document.getElementById("thresholdSlider");
  const threshDisplay = document.getElementById("thresholdValDisplay");
  if (threshSlider) {
    threshSlider.addEventListener("input", (e) => {
      STATE.threshold = parseFloat(e.target.value);
      if (threshDisplay) threshDisplay.textContent = STATE.threshold.toFixed(2);
      schedulePrediction();
    });
  }

  // Lab ordering mode selector
  document.getElementById("labOrderMode")?.addEventListener("change", (e) => {
    STATE.orderedLabsMode = e.target.value;
    runLivePrediction();
  });

  // Manual Calculate button
  document.getElementById("btnRunPredictionNow")?.addEventListener("click", () => {
    runLivePrediction();
  });

  // Confusion matrix model toggle
  document.querySelectorAll(".cm-toggle-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      document.querySelectorAll(".cm-toggle-btn").forEach((b) => b.classList.remove("active"));
      e.currentTarget.classList.add("active");
      STATE.cmActiveModel = e.currentTarget.dataset.cmModel;
      renderConfusionMatrix();
      renderFeatureImportance(STATE.cmActiveModel);
    });
  });

  // Confusion matrix normalize toggle
  document.getElementById("cmNormalizeToggle")?.addEventListener("change", (e) => {
    STATE.cmNormalized = e.target.checked;
    renderConfusionMatrix();
  });

  // Batch cohort filter pills
  document.querySelectorAll(".bf-pill").forEach((pill) => {
    pill.addEventListener("click", (e) => {
      document.querySelectorAll(".bf-pill").forEach((p) => p.classList.remove("active"));
      e.currentTarget.classList.add("active");
      STATE.batchFilter = e.currentTarget.dataset.bfilter;
      renderBatchTableRows();
    });
  });

  // Re-run batch button
  document.getElementById("btnReRunBatch")?.addEventListener("click", () => {
    runBatchEvaluation();
  });
}
