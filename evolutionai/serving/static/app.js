// EvolutionAI training monitor. Chart.js (vendored) + /api REST backfill +
// /ws live follow. UI text is English; the data layer is unchanged.
"use strict";

const DEFAULT_RUN_ID = "base/main";
const REST_FALLBACK_MS = 2000;
const STATUS_POLL_MS = 3000;
const EVAL_POLL_MS = 30000;
const GPU_TOTAL_GB = 16;

const EVAL_DATASETS = [
  { key: "grammar_tr", label: "Dilbilgisi", color: "#3fb950" },
  { key: "turblimp", label: "TurBLiMP", color: "#58a6ff" },
  { key: "blimp", label: "BLiMP", color: "#d29922" },
  { key: "makulluk_tr", label: "Anlam", color: "#bc8cff" },
  { key: "dunya_bilgisi_tr", label: "Bilgi", color: "#f778ba" },
  { key: "tutarlilik_tr", label: "Tutarlılık", color: "#39c5cf" },
  { key: "winograd_tr", label: "Zamir", color: "#ffa657" },
];
// All the above are good>bad minimal-pair accuracy; chance = 0.5.
const EVAL_CHANCE = 0.5;

const state = {
  runId: null, nextLine: 0, ws: null, pollTimer: null, statusTimer: null, evalTimer: null,
  trainPts: [], valPts: [], tpsPts: [], vramPts: [], xzPts: [], gradPts: [], gradHeat: [],
  evalEvents: [],
  totalSteps: null, targetTokens: null, tokensPerStep: null,
  lastStep: null, lastLoss: null, lastVal: null, prevVal: null,
  bestVal: null, bestTrain: null,
  stepsPerSec: null, vram: null, gradMean: null, evalEvery: null,
  elapsedS: null, consumedTokens: null, saturation: null, satNote: "",
  checkpoints: [], timeline: [], done: null, dynamicExit: null,
  historicalDelta: null,
};

const ctrl = { scale: "lin", zoom: "all" };
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- formatters
const fmtInt = (n) => (n == null ? "—" : Number(n).toLocaleString("en-US"));
function fmtTokens(n) {
  if (n == null) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return fmtInt(n);
}
function fmtTps(n) {
  if (n == null) return "—";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(Math.round(n));
}
function fmtGrad(n) {
  if (n == null) return "—";
  if (n === 0) return "0";
  if (Math.abs(n) >= 0.1) return n.toFixed(3);
  return n.toFixed(11).replace(/0+$/, "").replace(/\.$/, "");
}
function fmtDur(s) {
  if (s == null || !isFinite(s)) return "—";
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  if (d > 0) return `${d}d ${h}h`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}
function fmtLoss(x) { return x == null ? "—" : Number(x).toFixed(4); }
function fmtLr(x) {
  // LR spans the warmup ramp (~5e-5) up to the flat committed eta (1e-2).
  if (x == null) return "—";
  if (x === 0) return "0";
  return Math.abs(x) >= 1e-3 ? Number(x).toFixed(4) : Number(x).toExponential(1);
}
function lrAtStep(step) {
  // eta_t = lr * min(1, step/warmup) -- the exact ramp the optimizer applies,
  // recomputable from the broadcast spec (no dependency on optimizer telemetry).
  if (state.specLr == null || step == null) return null;
  const w = state.specWarmup;
  return w && w > 0 ? state.specLr * Math.min(1, step / w) : state.specLr;
}
function fmtPpl(loss) {
  if (loss == null) return "—";
  const p = Math.exp(Math.min(Number(loss), 30));
  if (p >= 1e5) return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(p);
  if (p >= 1000) return String(Math.round(p));
  return p.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------------------------------------------------------------- event intake
function pushTimeline(kind, step, text) {
  state.timeline.push({ kind, step, text });
  if (state.timeline.length > 60) state.timeline.shift();
}
function ingest(ev) {
  const k = ev.event;
  if (k === "start") {
    state.totalSteps = ev.total_steps ?? state.totalSteps;
    state.tokensPerStep = ev.tokens_per_step ?? state.tokensPerStep;
    if (ev.spec?.target_tokens) state.targetTokens = ev.spec.target_tokens;
    if (ev.spec?.eval_every_steps) state.evalEvery = ev.spec.eval_every_steps;
    // LR is a deterministic function of step (eta_t = lr*min(1,step/warmup)),
    // so we can derive it from these two spec constants even when the running
    // optimizer predates the current_lr telemetry field.
    if (ev.spec?.lr != null) state.specLr = Number(ev.spec.lr);
    if (ev.spec?.warmup_steps != null) state.specWarmup = Number(ev.spec.warmup_steps);
    state.done = null;
    pushTimeline("start", 0, "run started");
  } else if (k === "resumed") {
    pushTimeline("start", ev.step, `resumed at step ${fmtInt(ev.step)}`);
  } else if (k === "step") {
    state.lastStep = ev.step; state.lastLoss = ev.loss;
    if (ev.steps_per_sec != null) state.stepsPerSec = ev.steps_per_sec;
    if (ev.vram_reserved_gb != null) state.vram = ev.vram_reserved_gb;
    if (ev.consumed_tokens != null) state.consumedTokens = ev.consumed_tokens;
    if (ev.elapsed_s != null) state.elapsedS = ev.elapsed_s;
    state.trainPts.push({ x: ev.step, y: ev.loss });
    if (!state.bestTrain || ev.loss < state.bestTrain.loss) state.bestTrain = { loss: ev.loss, step: ev.step };
    if (ev.steps_per_sec != null && state.tokensPerStep) state.tpsPts.push({ x: ev.step, y: ev.steps_per_sec * state.tokensPerStep });
    if (ev.vram_reserved_gb != null) state.vramPts.push({ x: ev.step, y: ev.vram_reserved_gb });
  } else if (k === "val") {
    state.prevVal = state.lastVal; state.lastVal = ev.val_loss;
    state.valPts.push({ x: ev.step, y: ev.val_loss });
    if (!state.bestVal || ev.val_loss < state.bestVal.loss) state.bestVal = { loss: ev.val_loss, step: ev.step };
    state.saturation = ev;
    if (ev.historical_minus_coadaptive != null) {
      state.historicalDelta = Number(ev.historical_minus_coadaptive);
    }
    const d = state.prevVal != null ? ev.val_loss - state.prevVal : null;
    const arrow = d == null ? "" : `${d <= 0 ? "▼" : "▲"}${Math.abs(d).toFixed(4)} `;
    pushTimeline("val", ev.step, `val ${ev.val_loss.toFixed(4)} ${arrow}@ step ${fmtInt(ev.step)}`);
  } else if (k === "dynamic_exit") {
    state.dynamicExit = ev;
  } else if (k === "grad_rms_per_block") {
    const rms = (ev.block_grad_rms || []).map((v) => (v == null ? null : Number(v)));
    const vals = rms.filter((v) => v != null);
    // The applied LR (eta_t) is global per step, so it labels the column, not
    // a per-block value. Prefer the optimizer's reported value; fall back to
    // the spec-derived ramp when the running process predates that field.
    const lrReported = ev.optimizer?.current_lr;
    const lrv = lrReported != null ? Number(lrReported) : lrAtStep(ev.step);
    if (vals.length) {
      state.gradMean = vals.reduce((a, b) => a + b, 0) / vals.length;
      state.gradPts.push({ x: ev.step, y: state.gradMean });
      state.gradHeat.push({ step: ev.step, rms, lr: lrv });
      if (state.gradHeat.length > 120) state.gradHeat.shift();
    }
    if (lrv != null) state.currentLr = lrv;
    const xz = ev.optimizer?.xz_rel_dist;
    if (xz != null) state.xzPts.push({ x: ev.step, y: Number(xz) });
  } else if (k === "checkpoint") {
    state.checkpoints.push(ev);
    if (state.checkpoints.length > 8) state.checkpoints.shift();
    pushTimeline("ckpt", ev.step, `${esc((ev.path || "").split("/").pop())} @ step ${fmtInt(ev.step)}`);
  } else if (k === "saturation_stop") {
    state.satNote = "Saturation rule fired — run stopped safely; the freeze call is yours.";
    pushTimeline("warn", ev.step, "saturation stop");
  } else if (k === "stop_requested") {
    state.satNote = "Stop requested — a checkpoint is taken at the step boundary, then exit.";
    pushTimeline("warn", state.lastStep, "stop requested");
  } else if (k === "done") {
    state.done = ev; pushTimeline("start", state.lastStep, "run finished");
  }
}

// ---------------------------------------------------------------- charts
Chart.defaults.color = "#8b949e";
Chart.defaults.borderColor = "rgba(139,148,158,0.12)";
Chart.defaults.font.family = "system-ui, -apple-system, sans-serif";
Chart.defaults.font.size = 11;
Chart.defaults.animation = false;
Chart.defaults.maintainAspectRatio = false;
Chart.defaults.elements.point.radius = 0;
Chart.defaults.plugins.legend.display = false;

// Per-dataset nearest-x hover. The built-in "index" mode aligns datasets by
// array index; train has ~thousands of points and val only a few, so val
// never matches and only train shows. This picks, for EACH dataset, the point
// nearest the cursor x -> train and val both land in the tooltip.
Chart.Interaction.modes.xEach = function (chart, e) {
  const pos = Chart.helpers.getRelativePosition(e, chart);
  const items = [];
  chart.data.datasets.forEach((ds, di) => {
    const meta = chart.getDatasetMeta(di);
    if (meta.hidden || !meta.data || !meta.data.length) return;
    let bi = -1, bd = Infinity;
    meta.data.forEach((el, i) => { if (el.skip) return; const d = Math.abs(el.x - pos.x); if (d < bd) { bd = d; bi = i; } });
    if (bi >= 0) items.push({ element: meta.data[bi], datasetIndex: di, index: bi });
  });
  return items;
};

const charts = {};
function lineChart(id, datasets, opts = {}) {
  const c = $(id);
  if (!c) return null;
  return new Chart(c.getContext("2d"), {
    type: "line",
    data: { datasets },
    options: {
      responsive: true, spanGaps: true,
      interaction: { mode: "xEach", intersect: false },
      scales: {
        x: { type: "linear", ticks: { maxTicksLimit: 6, callback: (v) => fmtInt(Math.round(v)) }, grid: { display: false } },
        y: Object.assign({ ticks: { maxTicksLimit: 5 } }, opts.y || {}),
      },
      plugins: { tooltip: {
        enabled: true,
        filter: opts.tooltipFilter || ((i) => !/^best/i.test(i.dataset.label || "")),
        callbacks: opts.tooltip || {},
      } },
    },
  });
}
const line = (color, w = 2, extra = {}) => Object.assign({ data: [], borderColor: color, borderWidth: w, tension: 0.25, fill: false }, extra);

function buildCharts() {
  charts.loss = lineChart("loss-chart", [
    line("#58a6ff", 1.8, { label: "train", tension: 0 }),
    line("#d29922", 1.8, { label: "val", pointRadius: 3, pointBackgroundColor: "#d29922" }),
    line("#3fb950", 1, { label: "best val", borderDash: [4, 4] }),
  ], { y: { ticks: { callback: (v) => Number(v).toFixed(2) } },
       tooltip: { label: (c) => `${c.dataset.label}: ${Number(c.parsed.y).toFixed(4)}` },
       tooltipFilter: (i) => i.dataset.label !== "best val" });

  charts.eval = lineChart("eval-chart",
    [
      ...EVAL_DATASETS.map((d) => line(d.color, 2, { label: d.label, pointRadius: 2.5, pointBackgroundColor: d.color })),
      // Chance line (0.5): anything at this level is "test not resolving yet",
      // NOT "model failing" -- the ladder's core reading rule.
      line("#8b949e", 1, { label: "şans", borderDash: [5, 4] }),
    ],
    { y: { min: 0.3, max: 1, ticks: { callback: (v) => Math.round(v * 100) + "%" } },
      tooltip: { label: (c) => `${c.dataset.label}: ${(c.parsed.y * 100).toFixed(1)}%` },
      tooltipFilter: (i) => i.dataset.label !== "şans" });
  charts.eval.options.scales.x.ticks.callback = (v) => fmtTokens(v);

  charts.tps = lineChart("tps-chart", [line("#3fb950", 1.6, { fill: true, backgroundColor: "rgba(63,185,80,0.08)" })],
    { y: { ticks: { callback: (v) => fmtTps(v) } } });
  charts.vram = lineChart("vram-chart", [line("#d29922", 1.6, { fill: true, backgroundColor: "rgba(210,153,34,0.08)" })],
    { y: { suggestedMax: GPU_TOTAL_GB, ticks: { callback: (v) => Number(v).toFixed(1) } } });
  charts.xz = lineChart("xz-chart", [line("#58a6ff", 1.6, { fill: true, backgroundColor: "rgba(88,166,255,0.08)" })],
    { y: { ticks: { callback: (v) => Number(v).toFixed(3) } } });
}

function updateCharts() {
  const tail = ctrl.zoom === "tail" && state.lastStep != null;
  const cut = tail ? state.lastStep - 3000 : -Infinity;
  const tf = (arr) => (tail ? arr.filter((p) => p.x >= cut) : arr);
  const vtrain = tf(state.trainPts);
  charts.loss.data.datasets[0].data = vtrain;             // train (matches the KPI box)
  charts.loss.data.datasets[1].data = tf(state.valPts);   // val
  charts.loss.data.datasets[2].data = state.bestVal && vtrain.length
    ? [{ x: vtrain[0].x, y: state.bestVal.loss }, { x: vtrain[vtrain.length - 1].x, y: state.bestVal.loss }]
    : [];
  charts.loss.options.scales.y.type = ctrl.scale === "log" ? "logarithmic" : "linear";
  charts.loss.update();

  EVAL_DATASETS.forEach((d, i) => { charts.eval.data.datasets[i].data = evalOverall(d.key).map((e) => ({ x: e.consumed_tokens, y: e.score })); });
  paintChanceLine();
  charts.eval.update();
  charts.tps.data.datasets[0].data = state.tpsPts; charts.tps.update();
  charts.vram.data.datasets[0].data = state.vramPts; charts.vram.update();
  charts.xz.data.datasets[0].data = state.xzPts; charts.xz.update();
}

// ---------------------------------------------------------------- capability eval
async function loadEval() {
  if (!state.runId) return;
  try {
    const r = await fetch(`/api/runs/${state.runId}/eval`);
    if (!r.ok) return;
    state.evalEvents = (await r.json()).events || [];
    paintEval();
  } catch (_e) { /* retried */ }
}
function evalOverall(k) {
  return state.evalEvents
    .filter((e) => e.dataset === k && e.category === "OVERALL" && e.metric === "minimal_pairs_acc")
    .slice().sort((a, b) => a.consumed_tokens - b.consumed_tokens);
}
function paintChanceLine() {
  // Flat 0.5 line spanning the eval x-range (drawn as the last eval dataset).
  if (!charts.eval) return;
  const idx = EVAL_DATASETS.length, ds = charts.eval.data.datasets;
  if (!ds[idx]) return;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < idx; i++) for (const p of ds[i].data) { if (p.x < lo) lo = p.x; if (p.x > hi) hi = p.x; }
  ds[idx].data = isFinite(lo) ? [{ x: lo, y: EVAL_CHANCE }, { x: hi, y: EVAL_CHANCE }] : [];
}
function paintEval() {
  if (charts.eval) { EVAL_DATASETS.forEach((d, i) => { charts.eval.data.datasets[i].data = evalOverall(d.key).map((e) => ({ x: e.consumed_tokens, y: e.score })); }); paintChanceLine(); charts.eval.update(); }
  const tb = $("eval-table").querySelector("tbody");
  tb.innerHTML = "";
  EVAL_DATASETS.forEach((d) => {
    const pts = evalOverall(d.key);
    const tr = document.createElement("tr");
    const dot = `<i class="dot" style="background:${d.color}"></i>${d.label}`;
    if (!pts.length) { tr.innerHTML = `<td>${dot}</td><td class="num">—</td><td></td>`; tb.appendChild(tr); return; }
    const last = pts[pts.length - 1], prev = pts.length > 1 ? pts[pts.length - 2] : null;
    const delta = prev ? last.score - prev.score : null;
    const dtxt = delta == null ? "" : (delta >= 0 ? "▲" : "▼") + (Math.abs(delta) * 100).toFixed(1);
    const dcls = delta == null ? "delta" : "delta " + (delta >= 0 ? "good" : "bad");
    tr.innerHTML = `<td>${dot}</td><td class="num">${(last.score * 100).toFixed(1)}%</td><td class="${dcls}">${dtxt}</td>`;
    tb.appendChild(tr);
  });
}

// ---------------------------------------------------------------- heatmap
function buildHeat() {
  const el = $("grad-heat"); el.innerHTML = "";
  const cols = state.gradHeat.slice(-48);
  if (!cols.length) { $("heat-range").textContent = ""; el.style.gridTemplateColumns = "1fr";
    const d = document.createElement("div"); d.className = "empty"; d.textContent = "First grad measurement lands around step 100."; el.appendChild(d); return; }
  const blocks = Math.max(...cols.map((c) => c.rms.length));
  let vmax = 0, vmin = Infinity;
  cols.forEach((c) => c.rms.forEach((v) => { if (v != null && v > 0) { if (v > vmax) vmax = v; if (v < vmin) vmin = v; } }));
  vmax = vmax || 1; if (!isFinite(vmin)) vmin = vmax;
  const lmax = Math.log(vmax), lmin = Math.log(vmin);
  const norm = (v) => (v == null || v <= 0 ? 0 : (lmax > lmin ? (Math.log(v) - lmin) / (lmax - lmin) : 1));
  el.style.gridTemplateColumns = `34px repeat(${cols.length}, 1fr)`;

  // LR row (applied eta_t per step): global, so ONE value per column. During
  // warmup it ramps then flats -- shown as a green fill ∝ lr/lrmax, exact
  // value in each cell's tooltip. Same slice + grid as the blocks below, so
  // columns stay aligned. Pre-change replay columns lack lr -> greyed.
  const lrs = cols.map((c) => (c.lr == null ? null : c.lr));
  const lrmax = Math.max(1e-12, ...lrs.map((v) => (v == null ? 0 : v)));
  const lrlbl = document.createElement("div");
  lrlbl.className = "lbl"; lrlbl.textContent = "LR"; el.appendChild(lrlbl);
  cols.forEach((col) => {
    const v = col.lr, cell = document.createElement("div");
    cell.className = "cell";
    cell.style.background = v == null
      ? "rgba(139,148,158,0.06)"
      : `rgba(63,185,80,${(0.12 + 0.78 * (v / lrmax)).toFixed(3)})`;
    cell.title = v == null
      ? `LR · step ${fmtInt(col.step)} · —`
      : `LR · step ${fmtInt(col.step)} · ${fmtLr(v)}`;
    el.appendChild(cell);
  });

  for (let b = blocks - 1; b >= 0; b--) {
    const lbl = document.createElement("div"); lbl.className = "lbl"; lbl.textContent = "B" + b; el.appendChild(lbl);
    cols.forEach((col) => {
      const v = col.rms[b], cell = document.createElement("div");
      cell.className = "cell";
      cell.style.background = v == null ? "rgba(139,148,158,0.06)" : heatColor(norm(v));
      const lrtxt = col.lr == null ? "—" : fmtLr(col.lr);
      cell.title = v == null
        ? `B${b} · step ${fmtInt(col.step)} · — · lr ${lrtxt}`
        : `B${b} · step ${fmtInt(col.step)} · rms ${fmtGrad(v)} · lr ${lrtxt}`;
      el.appendChild(cell);
    });
  }
  const lrNow = cols[cols.length - 1].lr;
  const lrFoot = lrNow == null ? "" : ` · lr ${fmtLr(lrNow)}`;
  $("heat-range").textContent = `${cols.length}×${blocks} · ${fmtGrad(vmin)}–${fmtGrad(vmax)} (log)${lrFoot}`;
}
function heatColor(t) {
  const s = [[22, 27, 34], [31, 61, 97], [88, 166, 255], [210, 153, 34], [248, 81, 73]];
  const f = t * (s.length - 1), i = Math.min(Math.floor(f), s.length - 2), k = f - i;
  const c = s[i].map((a, j) => Math.round(a + (s[i + 1][j] - a) * k));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// ---------------------------------------------------------------- paint (KPIs + lists)
function paint() {
  updateCharts(); buildHeat();
  $("k-train").textContent = fmtLoss(state.lastLoss);
  $("k-train-ppl").textContent = fmtPpl(state.lastLoss);
  $("k-train-best").textContent = state.bestTrain ? fmtLoss(state.bestTrain.loss) : "—";
  $("k-train-best-ppl").textContent = state.bestTrain ? fmtPpl(state.bestTrain.loss) : "—";
  $("k-train-best-step").textContent = state.bestTrain ? fmtInt(state.bestTrain.step) : "—";
  $("k-val").textContent = fmtLoss(state.lastVal);
  $("k-val-ppl").textContent = fmtPpl(state.lastVal);
  $("k-val-best").textContent = state.bestVal ? fmtLoss(state.bestVal.loss) : "—";
  $("k-val-best-ppl").textContent = state.bestVal ? fmtPpl(state.bestVal.loss) : "—";
  $("k-val-best-step").textContent = state.bestVal ? fmtInt(state.bestVal.step) : "—";

  const tps = state.stepsPerSec != null && state.tokensPerStep ? state.stepsPerSec * state.tokensPerStep : null;
  $("k-tps").textContent = tps == null ? "—" : fmtTps(tps) + " tok/s";
  $("k-sps").textContent = state.stepsPerSec == null ? "—" : state.stepsPerSec.toFixed(2);
  $("s-tps").textContent = tps == null ? "—" : fmtTps(tps) + " tok/s";
  $("k-vram").textContent = state.vram == null ? "—" : state.vram.toFixed(2) + " GB";
  $("k-vram-pct").textContent = state.vram == null ? "—" : ((state.vram / GPU_TOTAL_GB) * 100).toFixed(0) + "%";
  $("s-vram").textContent = state.vram == null ? "—" : state.vram.toFixed(2) + " GB";
  $("k-grad").textContent = fmtGrad(state.gradMean);
  $("k-lr").textContent = fmtLr(state.currentLr != null ? state.currentLr : lrAtStep(state.lastStep));

  let pct = null;
  if (state.consumedTokens != null && state.targetTokens) pct = Math.min(100, (state.consumedTokens / state.targetTokens) * 100);
  else if (state.lastStep != null && state.totalSteps) pct = Math.min(100, (state.lastStep / state.totalSteps) * 100);
  $("k-progress").textContent = pct == null ? "—" : pct.toFixed(1) + "%";
  $("progress-fill").style.width = pct == null ? "0%" : pct + "%";
  $("k-step").textContent = state.totalSteps ? `${fmtInt(state.lastStep)}/${fmtInt(state.totalSteps)}` : fmtInt(state.lastStep);
  $("k-tokens").textContent = state.targetTokens ? `${fmtTokens(state.consumedTokens)}/${fmtTokens(state.targetTokens)}` : fmtTokens(state.consumedTokens);
  let eta = null;
  if (state.stepsPerSec && state.totalSteps && state.lastStep != null) eta = (state.totalSteps - state.lastStep) / state.stepsPerSec;
  $("k-eta").textContent = state.done ? "done" : fmtDur(eta);
  $("k-elapsed").textContent = fmtDur(state.elapsedS);

  const dynamicExit = state.dynamicExit;
  const stageA = dynamicExit?.stages?.stage_a;
  const stageB = dynamicExit?.stages?.stage_b;
  const percent = (value) => value == null ? "—" : (100 * Number(value)).toFixed(1) + "%";
  $("exit-gate-a").textContent = percent(stageA?.gate_mean);
  $("exit-gate-b").textContent = percent(stageB?.gate_mean);
  $("exit-control-delta").textContent = state.historicalDelta == null
    ? "—"
    : `${state.historicalDelta >= 0 ? "+" : ""}${state.historicalDelta.toFixed(4)}`;
  const expectedExtra = [stageA?.expected_extra_passes, stageB?.expected_extra_passes]
    .filter((value) => value != null)
    .reduce((total, value) => total + Number(value), 0);
  $("exit-extra").textContent = dynamicExit == null ? "—" : expectedExtra.toFixed(3);
  $("exit-exploration").textContent = percent(dynamicExit?.exploration_floor);
  $("exit-penalty").textContent = dynamicExit?.ponder_lambda == null
    ? "—"
    : Number(dynamicExit.ponder_lambda).toExponential(2);

  const sat = state.saturation;
  const setLight = (id, on) => { const el = $(id).querySelector(".light"); el.classList.remove("on", "off"); if (on != null) el.classList.add(on ? "on" : "off"); };
  setLight("sat-val", sat ? !!sat.cond_val_flat : null);
  setLight("sat-tokens", sat ? !!sat.cond_min_tokens : null);
  setLight("sat-grad", sat ? !!sat.cond_grad_balanced : null);
  $("sat-val-v").textContent = sat && sat.sma_improvement != null ? (sat.sma_improvement * 100).toFixed(1) + "%" : "—";
  $("sat-tokens-v").textContent = state.consumedTokens != null ? fmtTokens(state.consumedTokens) : "—";
  $("sat-grad-v").textContent = sat && sat.grad_std_over_mean != null ? sat.grad_std_over_mean.toFixed(2) : "—";
  $("sat-xz-v").textContent = sat && sat.xz_rel_dist != null ? Number(sat.xz_rel_dist).toFixed(4) : "—";
  const fired = sat ? [sat.cond_val_flat, sat.cond_min_tokens, sat.cond_grad_balanced].filter(Boolean).length : 0;
  $("sat-note").textContent = state.satNote || (sat ? `Rule ${fired}/3 — ${fired === 3 ? "saturated" : "not near a stop"}.` : "");

  const log = $("event-log"); log.innerHTML = "";
  if (!state.timeline.length) { const li = document.createElement("li"); li.innerHTML = `<span class="k">—</span><span>No events yet.</span>`; log.appendChild(li); }
  [...state.timeline].reverse().slice(0, 40).forEach((e) => { const li = document.createElement("li"); li.innerHTML = `<span class="k k-${e.kind}">${e.kind}</span><span>${e.text}</span>`; log.appendChild(li); });

  const list = $("checkpoints"); list.innerHTML = "";
  if (!state.checkpoints.length) { const li = document.createElement("li"); li.textContent = "No checkpoints yet — first one within ~30 min."; list.appendChild(li); }
  [...state.checkpoints].reverse().forEach((c) => { const li = document.createElement("li"); const n = document.createElement("span"); n.textContent = (c.path || "").split("/").pop(); const m = document.createElement("span"); m.textContent = c.step != null ? `step ${fmtInt(c.step)}` : (c.kind || ""); li.append(n, m); list.appendChild(li); });
}

// ---------------------------------------------------------------- data plumbing
async function backfill() {
  for (;;) {
    // Note: the REST backfill stays line-only. It cannot safely pass after_byte
    // because the WS follower advances nextLine per message without a matching byte
    // offset, so a WS->REST handoff would mismatch line/byte and mis-seek. The
    // repeated live-follow re-scan is closed on the WS path instead (the server
    // accumulates next_byte there); REST here is a bounded initial/backfill catch-up.
    const r = await fetch(`/api/runs/${state.runId}/telemetry?after_line=${state.nextLine}`);
    if (!r.ok) return;
    const page = await r.json();
    page.events.forEach(ingest);
    state.nextLine = page.next_line;
    if (page.eof) break;
  }
  paint();
}
function follow() {
  stopFollowing();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  try {
    const ws = new WebSocket(`${proto}://${location.host}/ws/runs/${state.runId}?after_line=${state.nextLine}`);
    state.ws = ws; let batch = 0;
    ws.onmessage = (m) => { ingest(JSON.parse(m.data)); state.nextLine += 1; if (++batch % 20 === 0) paint(); else { clearTimeout(follow._t); follow._t = setTimeout(paint, 200); } };
    ws.onclose = () => { if (state.ws === ws) startPolling(); };
    ws.onerror = () => ws.close();
  } catch (_e) { startPolling(); }
}
function startPolling() {
  stopFollowing();
  state.pollTimer = setInterval(async () => { const b = state.nextLine; await backfill(); if (state.nextLine !== b) paint(); }, REST_FALLBACK_MS);
}
function stopFollowing() {
  if (state.ws) { const ws = state.ws; state.ws = null; try { ws.close(); } catch (_e) {} }
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
}
function resetSeries() {
  Object.assign(state, {
    nextLine: 0, trainPts: [], valPts: [], tpsPts: [], vramPts: [], xzPts: [], gradPts: [], gradHeat: [], evalEvents: [],
    totalSteps: null, targetTokens: null, tokensPerStep: null, lastStep: null, lastLoss: null, lastVal: null, prevVal: null,
    bestVal: null, bestTrain: null, stepsPerSec: null, vram: null, gradMean: null, evalEvery: null, elapsedS: null,
    consumedTokens: null, saturation: null, satNote: "", checkpoints: [], timeline: [], done: null,
    dynamicExit: null,
    historicalDelta: null,
  });
}
async function selectRun(runId) {
  state.runId = runId; resetSeries(); paint();
  await backfill(); follow(); await refreshStatus(); loadEval();
}
async function loadRuns() {
  const data = await (await fetch("/api/runs")).json();
  const picker = $("run-picker"); picker.innerHTML = "";
  const ids = data.runs.map((r) => r.run_id);
  if (!ids.includes(DEFAULT_RUN_ID)) ids.unshift(DEFAULT_RUN_ID);
  ids.forEach((id) => { const o = document.createElement("option"); o.value = id; o.textContent = id; picker.appendChild(o); });
  picker.value = state.runId || DEFAULT_RUN_ID;
}
async function refreshStatus() {
  if (!state.runId) return;
  const r = await fetch(`/api/runs/${state.runId}/status`); if (!r.ok) return;
  const s = await r.json(); const badge = $("status-badge");
  badge.classList.remove("alive", "stopped", "stopping");
  if (s.alive && s.stop_requested) { badge.textContent = "stopping"; badge.classList.add("stopping"); }
  else if (s.alive) { badge.textContent = "running"; badge.classList.add("alive"); }
  else { badge.textContent = "stopped"; badge.classList.add("stopped"); }
  $("btn-start").disabled = s.alive; $("btn-resume").disabled = s.alive; $("btn-stop").disabled = !s.alive || s.stop_requested;
}
async function command(action) {
  const r = await fetch(`/api/runs/${state.runId}/${action}`, { method: "POST" });
  if (!r.ok) { const b = await r.json().catch(() => ({})); alert(b.error || `${action} failed (${r.status})`); }
  await refreshStatus();
  if (action !== "stop") setTimeout(() => backfill().then(paint), 1000);
}

// ---------------------------------------------------------------- wiring
window.addEventListener("resize", () => { Object.values(charts).forEach((c) => c && c.resize()); });
$("btn-start").addEventListener("click", () => command("start"));
$("btn-resume").addEventListener("click", () => command("resume"));
$("btn-stop").addEventListener("click", () => command("stop"));
$("run-picker").addEventListener("change", (e) => selectRun(e.target.value));
document.querySelectorAll(".chips").forEach((g) => g.addEventListener("click", (e) => {
  const b = e.target.closest(".chip"); if (!b) return;
  g.querySelectorAll(".chip").forEach((c) => c.classList.remove("on")); b.classList.add("on");
  ctrl[g.dataset.group] = b.dataset.v; updateCharts();
}));

(async function init() {
  buildCharts();
  await loadRuns();
  state.statusTimer = setInterval(refreshStatus, STATUS_POLL_MS);
  state.evalTimer = setInterval(loadEval, EVAL_POLL_MS);
  await selectRun($("run-picker").value);
})();
