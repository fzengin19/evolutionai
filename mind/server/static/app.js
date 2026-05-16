// EvolutionAI Web UI — generic panel runner shared across Fazlar.

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}

function renderChecks(targetEl, checks) {
  targetEl.innerHTML = '';
  for (const c of checks) {
    const div = document.createElement('div');
    div.className = 'check ' + (c.ok ? 'ok' : 'bad');
    div.innerHTML = `
      <div class="mark">${c.ok ? '✓' : '✗'}</div>
      <div>
        <div class="name">${c.name}</div>
        <div class="detail">${escapeHtml(c.detail)}</div>
      </div>
      <div class="time">${c.elapsed_ms.toFixed(1)} ms</div>
    `;
    targetEl.appendChild(div);
  }
}

function setStatus(el, text, kind) {
  if (!el) return;
  el.textContent = text;
  el.className = 'status' + (kind ? ' ' + kind : '');
}

async function runPanel({ btnId, statusId, summaryId, checksId, extraId, extraPreId,
                          endpoint, runningHint, doneLabel, extraFilter }) {
  const btn = btnId ? document.getElementById(btnId) : null;
  const statusEl = statusId ? document.getElementById(statusId) : null;
  const summaryEl = summaryId ? document.getElementById(summaryId) : null;
  const checksEl = checksId ? document.getElementById(checksId) : null;
  const extraEl = extraId ? document.getElementById(extraId) : null;
  const extraPre = extraPreId ? document.getElementById(extraPreId) : null;

  if (btn) btn.disabled = true;
  if (statusEl) setStatus(statusEl, runningHint || 'Running...', 'running');
  if (summaryEl) summaryEl.classList.add('hidden');
  if (extraEl) extraEl.classList.add('hidden');
  if (checksEl) checksEl.innerHTML = '';

  try {
    const res = await fetch(endpoint, { method: 'POST' });
    if (!res.ok) {
      throw new Error('HTTP ' + res.status + ' — ' + (await res.text()).slice(0, 200));
    }
    const data = await res.json();

    if (summaryEl) {
      summaryEl.textContent = data.summary + (data.all_ok ? ` — ✓ ${doneLabel}` : ' — ✗ Error occurred');
      summaryEl.className = 'summary ' + (data.all_ok ? 'ok' : 'bad');
      summaryEl.classList.remove('hidden');
    }

    if (checksEl) renderChecks(checksEl, data.checks);

    if (extraPre && extraEl) {
      const payload = extraFilter ? extraFilter(data) : data;
      extraPre.textContent = JSON.stringify(payload, null, 2);
      extraEl.classList.remove('hidden');
    }

    if (statusEl) {
      setStatus(statusEl, data.all_ok ? 'OK' : 'Some checks failed', data.all_ok ? 'ok' : 'bad');
    }
    if (btn) {
      if (data.all_ok) btn.textContent = 'OK';
      else btn.textContent = 'Hata';
    }
  } catch (err) {
    if (statusEl) setStatus(statusEl, 'Error: ' + err.message, 'bad');
    if (btn) btn.textContent = 'Hata';
  } finally {
    if (btn) btn.disabled = false;
  }
}

// ---------- Faz 0 ----------
const btnF0 = document.getElementById('btn-faz0-rocm');
if (btnF0) btnF0.addEventListener('click', () => runPanel({
  btnId: 'btn-verify-rocm',
  statusId: 'verify-status',
  summaryId: 'verify-summary',
  checksId: 'verify-checks',
  extraId: 'verify-env',
  extraPreId: 'verify-env-pre',
  endpoint: '/api/verify/rocm',
  runningHint: 'Running... (SDPA JIT warm-up might be slow on first call)',
  doneLabel: 'Phase 0 ready',
  extraFilter: d => ({
    env: d.env, rocminfo: d.rocminfo, rocm_smi: d.rocm_smi,
    torch_version: d.torch_version, torch_hip: d.torch_hip,
  }),
}));

// ---------- Faz 1 ----------
const btnF1 = document.getElementById('btn-faz1-smoke');
if (btnF1) btnF1.addEventListener('click', () => runPanel({
  btnId: 'btn-v0-smoke',
  statusId: 'v0-status',
  summaryId: 'v0-summary',
  checksId: 'v0-checks',
  extraId: 'v0-extra',
  extraPreId: 'v0-extra-pre',
  endpoint: '/api/v0/smoke',
  runningHint: 'Installing V0 + 5 step train... (~1-2 sec)',
  doneLabel: 'Phase 1 ready',
  extraFilter: d => d.checks.reduce((acc, c) => {
    if (c.extra) acc[c.name] = c.extra;
    return acc;
  }, {}),
}));

// ---------- Faz 2a ----------
const btnF2 = document.getElementById('btn-faz2-tok');
if (btnF2) btnF2.addEventListener('click', () => runPanel({
  btnId: 'btn-tokenizer-smoke',
  statusId: 'tok-status',
  summaryId: 'tok-summary',
  checksId: 'tok-checks',
  extraId: 'tok-extra',
  extraPreId: 'tok-extra-pre',
  endpoint: '/api/tokenizer/smoke',
  runningHint: 'Loading Tokenizer + round-trip...',
  doneLabel: 'Phase 2a ready',
  extraFilter: d => d.checks.reduce((acc, c) => {
    if (c.extra) acc[c.name] = c.extra;
    return acc;
  }, {}),
}));

// ---------- Faz 2b — long-running corpus prep with polling ----------

const dataBtn = document.getElementById('btn-faz2-v0');
const dataV1Btn = document.getElementById('btn-faz2-v1');
const dataRefreshBtn = document.getElementById('btn-data-refresh');
const dataStatus = document.getElementById('data-status');
const dataBucketsEl = document.getElementById('data-buckets');
const dataDiskEl = document.getElementById('data-disk');
const dataDiskPre = document.getElementById('data-disk-pre');

let dataPollTimer = null;

function fmtInt(n) { return Number(n).toLocaleString('tr-TR'); }
function fmtPct(p) { return (p ?? 0).toFixed(1) + '%'; }
function fmtRate(n) { return n >= 1000 ? (n / 1000).toFixed(1) + 'K tok/s' : n.toFixed(0) + ' tok/s'; }
function fmtEta(s) {
  if (!s || s <= 0) return '—';
  s = Math.round(s);
  if (s < 60) return s + 's';
  if (s < 3600) return Math.floor(s / 60) + 'dk ' + (s % 60) + 's';
  return Math.floor(s / 3600) + 'sa ' + Math.floor((s % 3600) / 60) + 'dk';
}

function renderBuckets(state) {
  const buckets = state.buckets || [];
  if (dataBucketsEl) dataBucketsEl.innerHTML = '';
  for (const b of buckets) {
    const errored = b.error && b.error.length > 0;
    const coldStart = !errored && b.tokens_written === 0 && !b.finished;
    const div = document.createElement('div');
    div.className = 'bucket';
    const note = coldStart
      ? `<div class="bucket-preview">⏳ Downloading first HuggingFace shard (typically 30-60s)...</div>`
      : (b.last_text_preview ? `<div class="bucket-preview">"${escapeHtml(b.last_text_preview)}"</div>` : '');

    const reasons = b.filter_reasons || {};
    const reasonChips = Object.entries(reasons)
      .filter(([, c]) => c > 0)
      .sort((a, b) => b[1] - a[1])
      .map(([r, c]) => `<span class="fr">${escapeHtml(r)} ${fmtInt(c)}</span>`)
      .join('');
    const keepPct = ((b.keep_rate ?? 0) * 100).toFixed(1);
    const filtersHtml = (b.docs_seen ?? 0) > 0 ? `
      <div class="bucket-filters">
        <span class="fr fr-keep">kept ${fmtInt(b.docs_kept ?? 0)} (${keepPct}%)</span>
        ${reasonChips}
        ${(b.tokenize_errors ?? 0) > 0 ? `<span class="fr">tokenize_err ${fmtInt(b.tokenize_errors)}</span>` : ''}
      </div>` : '';

    div.innerHTML = `
      <div class="bucket-header">
        <span><span class="bucket-name">${escapeHtml(b.bucket)}</span>
          <span class="bucket-source">${escapeHtml(b.source)} → ${escapeHtml(b.output_path)}</span></span>
        <span>${fmtInt(b.tokens_written)} / ${fmtInt(b.target_tokens)} (${fmtPct(b.pct)})</span>
      </div>
      <div class="progress-bar"><div class="progress-bar-fill ${errored ? 'error' : ''}" style="width: ${Math.min(100, b.pct ?? 0)}%"></div></div>
      <div class="bucket-stats">
        <span>docs=${fmtInt(b.docs_seen)}</span>
        <span>text=${b.mb_text} MB</span>
        <span>output=${b.mb_written} MB</span>
        <span>speed=${fmtRate(b.tokens_per_sec)}</span>
        <span>ETA=${fmtEta(b.eta_s)}</span>
        <span>elapsed=${fmtEta(b.elapsed_s)}</span>
        ${errored ? `<span style="color:var(--bad)">${escapeHtml(b.error)}</span>` : ''}
      </div>
      ${filtersHtml}
      ${note}
    `;
    if (dataBucketsEl) dataBucketsEl.appendChild(div);
  }
}

async function pollWarmup() {
  try {
    const res = await fetch('/api/warmup');
    if (!res.ok) return;
    const w = await res.json();
    const banner = document.getElementById('warmup-banner');
    if (!banner) return;
    if (w.phase === 'idle' || w.phase === 'done') {
      banner.classList.add('hidden');
      return;
    }
    banner.classList.remove('hidden');
    banner.className = 'warmup-banner ' + w.phase;
    const dsList = Object.entries(w.datasets || {})
      .map(([k, v]) => `${k}=${v.phase}`)
      .join(' · ');
    if (w.phase === 'warming') {
      banner.textContent = `🔥 Datasets warming up (${dsList || 'starting'}) — ${w.elapsed_s}s`;
    } else if (w.phase === 'error') {
      banner.textContent = `⚠️ Warmup error: ${dsList}. First 'Prepare Data' might still start slowly.`;
    }
  } catch {}
}
// Poll warmup every 2s for the first minute after page load.
let warmupTicks = 0;
const warmupTimer = setInterval(() => {
  pollWarmup();
  warmupTicks += 1;
  if (warmupTicks > 30) clearInterval(warmupTimer);
}, 2000);
pollWarmup();

async function pollDataStatus(taskId) {
  try {
    const res = await fetch('/api/data/prepare/status?task_id=' + encodeURIComponent(taskId));
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const state = await res.json();
    renderBuckets(state);

    if (state.phase === 'done') {
      setStatus(dataStatus, 'Completed (' + fmtEta(state.elapsed_s) + ')', 'ok');
      stopDataPoll();
      dataBtn.disabled = false;
      refreshDataDisk();
    } else if (state.phase === 'error') {
      setStatus(dataStatus, 'Error: ' + state.error, 'bad');
      stopDataPoll();
      dataBtn.disabled = false;
    } else {
      setStatus(dataStatus, 'Running... (' + state.phase + ', ' + fmtEta(state.elapsed_s) + ')', 'running');
    }
  } catch (err) {
    setStatus(dataStatus, 'Polling error: ' + err.message, 'bad');
  }
}

function startDataPoll(taskId) {
  stopDataPoll();
  pollDataStatus(taskId);
  dataPollTimer = setInterval(() => pollDataStatus(taskId), 1500);
}

function stopDataPoll() {
  if (dataPollTimer) {
    clearInterval(dataPollTimer);
    dataPollTimer = null;
  }
}

async function refreshDataDisk() {
  try {
    const res = await fetch('/api/data/corpora');
    const data = await res.json();
    if (dataDiskPre) dataDiskPre.textContent = JSON.stringify(data, null, 2);
    if (dataDiskEl) dataDiskEl.classList.remove('hidden');
  } catch (err) {
    if (dataDiskPre) dataDiskPre.textContent = 'Error: ' + err.message;
    if (dataDiskEl) dataDiskEl.classList.remove('hidden');
  }
}

if (dataBtn) dataBtn.addEventListener('click', async () => {
  dataBtn.disabled = true;
  setStatus(dataStatus, 'Başlatılıyor…', 'running');
  try {
    const res = await fetch('/api/data/prepare/start', { method: 'POST' });
    if (!res.ok) {
      throw new Error('HTTP ' + res.status + ' — ' + (await res.text()).slice(0, 200));
    }
    const data = await res.json();
    if (data.reused) {
      setStatus(dataStatus, 'Connected to existing running task', 'running');
    }
    startDataPoll(data.task_id);
  } catch (err) {
    setStatus(dataStatus, 'Error: ' + err.message, 'bad');
    dataBtn.disabled = false;
  }
});

if (dataRefreshBtn) dataRefreshBtn.addEventListener('click', refreshDataDisk);

// On page load, check if there's an already-running task and resume polling.
(async () => {
  try {
    const res = await fetch('/api/data/prepare/active');
    const data = await res.json();
    if (data.active_task_id) {
      dataBtn.disabled = true;
      setStatus(dataStatus, 'Ongoing task found, tracking...', 'running');
      startDataPoll(data.active_task_id);
    }
  } catch {}
})();

// ---------- Faz 3 — training with live chart + polling ----------

// ============================================================================
// Faz 3 — Train control buttons (slim; dashboard handles the metrics view)
// ============================================================================
const tSmokeBtn = document.getElementById('btn-train-smoke');
const tFullBtn = document.getElementById('btn-train-full');
const tStopBtn = document.getElementById('btn-train-stop');
const tStatus = document.getElementById('train-status');
const tCkpt = document.getElementById('train-ckpt');

let tActiveTask = null;

function isNum(x) { return x !== null && x !== undefined && !Number.isNaN(x) && Number.isFinite(x); }
function fmtNum(x, d=3) { return isNum(x) ? Number(x).toFixed(d) : '—'; }
function fmtSci(x) { return isNum(x) ? Number(x).toExponential(2) : '—'; }

async function launchTrain(preset) {
  tSmokeBtn.disabled = true;
  tFullBtn.disabled = true;
  tStopBtn.disabled = false;
  tCleanBtn.disabled = true;
  tResetBtn.disabled = true;
  setStatus(tStatus, 'Başlatılıyor…', 'running');
  try {
    const res = await fetch('/api/train/start', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ preset }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status + ' — ' + (await res.text()).slice(0, 300));
    const data = await res.json();
    tActiveTask = data.task_id;
    setStatus(tStatus, data.reused ? 'Connected to ongoing training' : 'Started', 'running');
  } catch (err) {
    setStatus(tStatus, 'Error: ' + err.message, 'bad');
    tSmokeBtn.disabled = false;
    tFullBtn.disabled = false;
    tStopBtn.disabled = true;
    tCleanBtn.disabled = false;
    tResetBtn.disabled = false;
  }
}

if (tSmokeBtn) tSmokeBtn.addEventListener('click', () => launchTrain('smoke'));
if (tFullBtn) tFullBtn.addEventListener('click', () => launchTrain('full'));
if (tStopBtn) tStopBtn.addEventListener('click', async () => {
  if (!tActiveTask) return;
  tStopBtn.disabled = true;
  await fetch('/api/train/stop?task_id=' + encodeURIComponent(tActiveTask), {method: 'POST'});
  setStatus(tStatus, 'Durdurma talebi gönderildi…', 'running');
});

const tCleanBtn = document.getElementById('btn-train-clean');
const tResetBtn = document.getElementById('btn-train-reset');
const tManageStatus = document.getElementById('manage-status');

async function manageCheckpoints(action) {
  if (tActiveTask) {
    alert("Please stop training first!");
    return;
  }
  
  if (action === 'reset') {
    if (!confirm("All training history (including arena logs) and latest weights will be DELETED! A new evolution will start from scratch. Are you sure?")) {
      return;
    }
  } else if (action === 'clean') {
    if (!confirm("Old checkpoints will be deleted (latest state will be kept). Are you sure?")) {
      return;
    }
  }
  
  tCleanBtn.disabled = true;
  tResetBtn.disabled = true;
  setStatus(tManageStatus, 'Processing...', 'running');
  
  try {
    const res = await fetch('/api/train/checkpoints/manage', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ run_name: 'v0_genesis', action }),
    });
    
    if (!res.ok) {
        const txt = await res.text();
        throw new Error(txt.slice(0, 300));
    }
    const data = await res.json();
    if (action === 'reset') {
        setStatus(tManageStatus, `Reset successful! ${data.freed_mb} MB freed.`, 'good');
    } else {
        setStatus(tManageStatus, `Cleanup completed! ${data.deleted} old files deleted (${data.freed_mb} MB).`, 'good');
    }
  } catch (err) {
    setStatus(tManageStatus, 'Error: ' + err.message, 'bad');
  } finally {
    if (!tActiveTask) {
      tCleanBtn.disabled = false;
      tResetBtn.disabled = false;
    }
  }
}

if (tCleanBtn) tCleanBtn.addEventListener('click', () => manageCheckpoints('clean'));
if (tResetBtn) tResetBtn.addEventListener('click', () => manageCheckpoints('reset'));

// Master control bar (top — always visible).
const mainStartBtn = document.getElementById('btn-main-start');
const mainStopBtn  = document.getElementById('btn-main-stop');
const mainStatus   = document.getElementById('main-train-status');

function setMainStatus(text, kind = '') {
  if (!mainStatus) return;
  mainStatus.textContent = text;
  mainStatus.classList.remove('ok', 'bad', 'running');
  if (kind) mainStatus.classList.add(kind);
}

function reflectMainButtons(active) {
  if (mainStartBtn) mainStartBtn.disabled = !!active;
  if (mainStopBtn) mainStopBtn.disabled = !active;
}

if (mainStartBtn) mainStartBtn.addEventListener('click', () => {
  setMainStatus('starting…', 'running');
  launchTrain('full');
});
if (mainStopBtn) mainStopBtn.addEventListener('click', async () => {
  if (!tActiveTask) return;
  mainStopBtn.disabled = true;
  setMainStatus('stop request sent...', 'running');
  await fetch('/api/train/stop?task_id=' + encodeURIComponent(tActiveTask), {method: 'POST'});
});

// On page load: pick up any active task so the dashboard reflects it.
(async () => {
  try {
    const res = await fetch('/api/train/active');
    const data = await res.json();
    if (data.active_task_id) {
      tActiveTask = data.active_task_id;
      tSmokeBtn.disabled = true; tFullBtn.disabled = true; tStopBtn.disabled = false;
      tCleanBtn.disabled = true; tResetBtn.disabled = true;
      setStatus(tStatus, 'Tracking ongoing training', 'running');
    }
  } catch {}
})();


// ============================================================================
// Live dashboard — status strip, header chips, 4 Chart.js charts
// ============================================================================
const hdrRunname = document.getElementById('hdr-runname');
const hdrPhase = document.getElementById('hdr-phase');
const hdrTournaments = document.getElementById('hdr-tournaments');
const treeTournamentIdx = document.getElementById('tree-tournament-idx');
const sStep = document.getElementById('s-step');
const sPct = document.getElementById('s-pct');
const sEta = document.getElementById('s-eta');
const sElapsed = document.getElementById('s-elapsed');
const sLoss = document.getElementById('s-loss');
const sLossBest = document.getElementById('s-loss-best');
const sVloss = document.getElementById('s-vloss');
const sVlossBest = document.getElementById('s-vloss-best');
const sTps = document.getElementById('s-tps');
const sTpsBest = document.getElementById('s-tps-best');
const sPlato = document.getElementById('s-plato');
const sWinner = document.getElementById('s-last-winner');
const sParams = document.getElementById('s-params');
const sParamsDelta = document.getElementById('s-params-delta');

// Track last-seen step per chart so we only push NEW points (advisor pattern).
let lastStepLoss = -1;
let lastStepGrad = -1;
let lastStepTput = -1;
let lastStepStab = -1;

const bestTrack = {
  loss: { val: Infinity, step: 0 },
  vloss: { val: Infinity, step: 0 },
  tps: { val: -Infinity, step: 0 },
  underflow: { val: Infinity, step: 0 }
};

function makeChart(canvasId, datasets, yScaleOpts = {}) {
  const ctx = document.getElementById(canvasId).getContext('2d');
  return new Chart(ctx, {
    type: 'line',
    data: { datasets: datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      parsing: false,
      normalized: true,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: true, labels: { color: '#8b949e', boxWidth: 12, font: {size: 10} } },
        tooltip: { 
          mode: 'index', 
          intersect: false,
          callbacks: {
            label: function(context) {
              let label = context.dataset.label || '';
              if (label) label += ': ';
              if (context.parsed.y !== null) {
                let y = context.parsed.y;
                let valStr = Number(y).toPrecision(4);
                let diffStr = '';
                
                if (label.includes('train') && !label.includes('ppl') && bestTrack.loss.val < Infinity) {
                    let diff = y - bestTrack.loss.val;
                    if (diff > 0) diffStr = ` (+${Number(diff).toPrecision(3)} from best)`;
                    else if (diff <= 0) diffStr = ` (🏆 BEST)`;
                } else if (label.includes('val') && !label.includes('ppl') && bestTrack.vloss.val < Infinity) {
                    let diff = y - bestTrack.vloss.val;
                    if (diff > 0) diffStr = ` (+${Number(diff).toPrecision(3)} from best)`;
                    else if (diff <= 0) diffStr = ` (🏆 BEST)`;
                } else if (label.includes('tokens/s') && bestTrack.tps.val > -Infinity) {
                    let diff = bestTrack.tps.val - y;
                    if (diff > 0) diffStr = ` (-${Number(diff).toPrecision(3)} from best)`;
                    else if (diff <= 0) diffStr = ` (🏆 BEST)`;
                }
                
                label += valStr + diffStr;
              }
              return label;
            }
          }
        },
      },
      scales: {
        x: { type: 'linear', ticks: { color: '#8b949e', font: {size: 10} },
             grid: { color: '#30363d' }, title: { display: false } },
        y: Object.assign({
          ticks: { color: '#8b949e', font: {size: 10} },
          grid: { color: '#30363d' },
        }, yScaleOpts),
      },
    },
  });
}

const chartLoss = makeChart('chart-loss', [
  { label: 'train', borderColor: '#58a6ff', backgroundColor: '#58a6ff',
    borderWidth: 1.5, pointRadius: 0, data: [] },
  { label: 'val',   borderColor: '#3fb950', backgroundColor: '#3fb950',
    borderWidth: 1.5, pointRadius: 2, borderDash: [4,3], data: [] },
]);
// PPL = exp(loss). Early-phase PPL is in the thousands → log y-axis or the
// early steps flatten the late-phase plateau. Same colors as loss for visual
// pairing, same train(solid)/val(dashed) convention.
const chartPPL = makeChart('chart-ppl', [
  { label: 'train ppl', borderColor: '#58a6ff', backgroundColor: '#58a6ff',
    borderWidth: 1.5, pointRadius: 0, data: [] },
  { label: 'val ppl',   borderColor: '#3fb950', backgroundColor: '#3fb950',
    borderWidth: 1.5, pointRadius: 2, borderDash: [4,3], data: [] },
], { type: 'logarithmic' });
const chartGrad = makeChart('chart-grad', [
  { label: 'grad_norm',  borderColor: '#d29922', backgroundColor: '#d29922',
    borderWidth: 1.2, pointRadius: 0, data: [], yAxisID: 'y' },
  { label: 'grad_scale', borderColor: '#bc8cff', backgroundColor: '#bc8cff',
    borderWidth: 1.2, pointRadius: 0, data: [], yAxisID: 'y' },
], { type: 'logarithmic' });
const chartTput = makeChart('chart-tput', [
  { label: 'tokens/s', borderColor: '#79c0ff', backgroundColor: '#79c0ff',
    borderWidth: 1.5, pointRadius: 0, data: [] },
  { label: 'lr ×1e4',  borderColor: '#f0883e', backgroundColor: '#f0883e',
    borderWidth: 1.2, pointRadius: 0, data: [], borderDash: [3,3] },
]);
const chartStab = makeChart('chart-stab', [
  { label: 'underflow skipped (cum.)', borderColor: '#f85149', backgroundColor: '#f85149',
    borderWidth: 1.5, pointRadius: 0, stepped: true, data: [] },
]);

function pushIfNew(chart, datasetIdx, step, value, lastStepRef) {
  if (step <= lastStepRef.v || !isNum(value)) return;
  chart.data.datasets[datasetIdx].data.push({ x: step, y: value });
  // Cap to last 400 points so we don't grow unbounded.
  const arr = chart.data.datasets[datasetIdx].data;
  if (arr.length > 400) arr.splice(0, arr.length - 400);
}

function applyHistoryToCharts(history) {
  if (!history) return;
  const ref = { v: lastStepLoss };
  for (const h of history) {
    if (h.step <= lastStepLoss) continue;
    if (isNum(h.loss)) {
      chartLoss.data.datasets[0].data.push({ x: h.step, y: h.loss });
      chartPPL.data.datasets[0].data.push({ x: h.step, y: Math.exp(h.loss) });
    }
    if (isNum(h.val_loss)) {
      chartLoss.data.datasets[1].data.push({ x: h.step, y: h.val_loss });
      chartPPL.data.datasets[1].data.push({ x: h.step, y: Math.exp(h.val_loss) });
    }
    if (isNum(h.lr)) chartTput.data.datasets[1].data.push({ x: h.step, y: h.lr * 1e4 });
    lastStepLoss = h.step;
  }
  for (const ds of chartLoss.data.datasets) {
    if (ds.data.length > 400) ds.data.splice(0, ds.data.length - 400);
  }
  for (const ds of chartPPL.data.datasets) {
    if (ds.data.length > 400) ds.data.splice(0, ds.data.length - 400);
  }
  chartLoss.update('none');
  chartPPL.update('none');
  chartTput.update('none');
}

function pushLiveCharts(s) {
  // grad / scale / tps / underflow are reported per status (no history array)
  const step = s.step;
  if (!isNum(step) || step === lastStepGrad) {
    // even if step didn't advance, still need to keep gradient chart fresh on first tick
  }
  if (isNum(s.grad_norm) && step > lastStepGrad) {
    chartGrad.data.datasets[0].data.push({ x: step, y: Math.max(s.grad_norm, 1e-6) });
  }
  if (isNum(s.grad_scale) && step > lastStepGrad) {
    chartGrad.data.datasets[1].data.push({ x: step, y: Math.max(s.grad_scale, 1) });
  }
  if (isNum(s.tokens_per_sec) && step > lastStepTput) {
    chartTput.data.datasets[0].data.push({ x: step, y: s.tokens_per_sec });
  }
  if (isNum(s.underflow_skipped) && step > lastStepStab) {
    chartStab.data.datasets[0].data.push({ x: step, y: s.underflow_skipped });
  }
  for (const c of [chartGrad, chartTput, chartStab]) {
    for (const ds of c.data.datasets) {
      if (ds.data.length > 400) ds.data.splice(0, ds.data.length - 400);
    }
  }
  if (step > lastStepGrad) lastStepGrad = step;
  if (step > lastStepTput) lastStepTput = step;
  if (step > lastStepStab) lastStepStab = step;
  chartGrad.update('none');
  chartTput.update('none');
  chartStab.update('none');
}

function renderStatusStrip(s) {
  const sm = s.sm || {};
  if (s.cfg && s.cfg.run_name) if (hdrRunname) hdrRunname.textContent = s.cfg.run_name;
  const phase = (sm.phase || s.phase || 'starting').toLowerCase();
  if (hdrPhase) hdrPhase.textContent = (sm.phase || s.phase || '—').toUpperCase();
  if (hdrPhase) hdrPhase.className = 'chip phase-' + phase;
  if (hdrTournaments) hdrTournaments.textContent = 'turnuva ' + (sm.tournament_index ?? 0);

  if (sStep) sStep.textContent = `${s.step ?? 0} / ${s.total_steps ?? 0}`;
  if (sPct) sPct.textContent = `${(s.pct ?? 0).toFixed(1)}%`;
  if (sEta) sEta.textContent = fmtEta(s.eta_s);
  if (sElapsed) sElapsed.textContent = 'elapsed ' + fmtEta(s.elapsed_s);
  if (sLoss) sLoss.textContent = fmtNum(s.train_loss, 4);
  if (isNum(s.train_loss) && s.train_loss < bestTrack.loss.val) {
    bestTrack.loss.val = s.train_loss;
    bestTrack.loss.step = s.step;
  }
  if (sLossBest) sLossBest.textContent = bestTrack.loss.val < Infinity ? `best: ${fmtNum(bestTrack.loss.val, 4)} @ ${bestTrack.loss.step}` : 'best: —';

  if (sVloss) sVloss.textContent = fmtNum(s.val_loss, 4);
  if (isNum(s.val_loss) && s.val_loss < bestTrack.vloss.val) {
    bestTrack.vloss.val = s.val_loss;
    bestTrack.vloss.step = s.step;
  }
  if (sVlossBest) sVlossBest.textContent = bestTrack.vloss.val < Infinity ? `best: ${fmtNum(bestTrack.vloss.val, 4)} @ ${bestTrack.vloss.step}` : 'best: —';

  if (sTps) sTps.textContent = isNum(s.tokens_per_sec)
    ? (s.tokens_per_sec >= 1000 ? (s.tokens_per_sec/1000).toFixed(1)+'K' : s.tokens_per_sec.toFixed(0))
    : '—';
  if (isNum(s.tokens_per_sec) && s.tokens_per_sec > bestTrack.tps.val) {
    bestTrack.tps.val = s.tokens_per_sec;
    bestTrack.tps.step = s.step;
  }
  if (sTpsBest) sTpsBest.textContent = bestTrack.tps.val > -Infinity ? `best: ${bestTrack.tps.val >= 1000 ? (bestTrack.tps.val/1000).toFixed(1)+'K' : bestTrack.tps.val.toFixed(0)} @ ${bestTrack.tps.step}` : 'best: —';

  if (sPlato) sPlato.textContent = sm.last_plato_reason || '—';

  // Live param count: commits (depth_add, width grow, etc) change it as the
  // model evolves. Show absolute count + delta from initial so the user can
  // watch "how much has the architecture grown".
  const initParams = s.cfg && isNum(s.cfg.model_params) ? s.cfg.model_params : 0;
  const curParams = isNum(s.current_model_params) ? s.current_model_params : initParams;
  if (sParams) {
    sParams.textContent = curParams >= 1e6
      ? (curParams / 1e6).toFixed(3) + 'M'
      : (curParams / 1e3).toFixed(1) + 'K';
  }
  if (sParamsDelta) {
    const delta = curParams - initParams;
    if (delta === 0) {
      sParamsDelta.textContent = 'init ' + (initParams >= 1e6 ? (initParams/1e6).toFixed(2)+'M' : initParams);
    } else {
      const sign = delta > 0 ? '+' : '';
      sParamsDelta.textContent = sign + (Math.abs(delta) >= 1000 ? (delta/1000).toFixed(1)+'K' : delta) + ' since start';
    }
  }

  if (tCkpt && s.ckpt_path) tCkpt.textContent = 'Latest checkpoint: ' + s.ckpt_path;
  if (treeTournamentIdx) treeTournamentIdx.textContent = sm.tournament_index ?? 0;
}

async function pollTrainStatus() {
  if (!tActiveTask) {
    // No task — keep the dashboard in idle state. Try /active once in a while.
    return;
  }
  try {
    const res = await fetch('/api/train/status?task_id=' + encodeURIComponent(tActiveTask));
    if (!res.ok) {
      if (res.status === 404) { tActiveTask = null; return; }
      throw new Error('HTTP ' + res.status);
    }
    const s = await res.json();
    renderStatusStrip(s);
    applyHistoryToCharts(s.history || []);
    pushLiveCharts(s);

    const terminal = ['done', 'error', 'stopped'].includes(s.phase);
    if (terminal) {
      tSmokeBtn.disabled = false;
      tFullBtn.disabled = false;
      tStopBtn.disabled = true;
      tCleanBtn.disabled = false;
      tResetBtn.disabled = false;
      reflectMainButtons(false);
      const msg = s.phase === 'done' ? 'Completed (' + fmtEta(s.elapsed_s) + ')'
               : s.phase === 'stopped' ? 'Stopped (' + fmtEta(s.elapsed_s) + ')'
               : 'Error: ' + (s.error || 'unknown');
      setStatus(tStatus, msg, s.phase === 'done' ? 'ok' : s.phase === 'stopped' ? 'running' : 'bad');
      setMainStatus(msg, s.phase === 'done' ? 'ok' : s.phase === 'stopped' ? 'running' : 'bad');
      tActiveTask = null;
    } else {
      reflectMainButtons(true);
      const liveMsg = `${(s.sm && s.sm.phase) || s.phase} · step ${s.step}/${s.total_steps}`;
      setStatus(tStatus, liveMsg, 'running');
      setMainStatus(liveMsg, 'running');
    }
  } catch (err) {
    setStatus(tStatus, 'Polling error: ' + err.message, 'bad');
  }
}

// Periodic auto-discovery if a task starts from another browser tab.
async function pollActiveIfIdle() {
  if (tActiveTask) return;
  try {
    const res = await fetch('/api/train/active');
    const data = await res.json();
    if (data.active_task_id) tActiveTask = data.active_task_id;
  } catch {}
}

setInterval(pollTrainStatus, 1000);
setInterval(pollActiveIfIdle, 5000);


// ============================================================================
// Evolution tree — pure-function reducer + SVG draw + tooltip
// ============================================================================
const treeSvg = document.getElementById('tree-svg');
const treeStatus = document.getElementById('tree-status');
const treeTooltip = document.getElementById('tree-tooltip');

// Layout constants (also live in CSS comments for reference).
const TREE_W = 1200;
const TREE_TRUNK_X = 600;
const TREE_GEN_HEIGHT = 180;        // taller rows so rotated labels don't overlap the next generation
const TREE_VERTEX_R = 10;
const TREE_BRANCH_R = 6;
const TREE_BRANCH_SPREAD = 600;     // wider fan so 5 candidates have ~120px between dots
const TREE_TOP = 60;
const TREE_LABEL_ROT_DEG = 30;      // clockwise tilt; labels hang down-left from each dot

function fanX(trunk_x, n, idx) {
  // Horizontal spread for branch idx in a fan of n candidates centered at trunk_x.
  if (n <= 1) return trunk_x;
  const t = idx / (n - 1);
  return trunk_x + (t - 0.5) * TREE_BRANCH_SPREAD;
}

function buildTreeModel(records, liveSnap) {
  // Layout: each tournament occupies ONE row. Trunk starts at V0 (TREE_TRUNK_X)
  // and jogs horizontally to the winner-branch x on each COMMIT (= new vertex).
  // STEADY tournaments leave the trunk where it is; their losing branches fan
  // out at this row's fan-origin and end at this row's fan-end y.
  //
  // Why row = tournament_index (not vertex.gen): previously all STEADY rows
  // collapsed onto the parent's y → 20 tournaments stacked on one spot. With
  // row=tid every tournament gets a distinct vertical slot.
  //
  // Output:
  //   vertices: [{id, x, y, label, committed_tid, action}]
  //   tournaments: [{id, row, fan_origin_x, fan_origin_y, fan_end_y,
  //                  parent_vertex_id, candidates: [{idx, x, y, action, ...}],
  //                  winner_idx, is_live}]

  const byTid = {};
  for (const r of (records || [])) {
    if (!byTid[r.tournament_id]) byTid[r.tournament_id] = [];
    byTid[r.tournament_id].push(r);
  }
  const tids = Object.keys(byTid).map(Number).sort((a, b) => a - b);

  const vertices = [{ id: 'V0', x: TREE_TRUNK_X, y: TREE_TOP, label: 'V0',
                      committed_tid: null, action: null }];
  const tournaments = [];
  let trunkX = TREE_TRUNK_X;
  let lastVertexId = 'V0';
  let row = 0;       // visual row index (advances per tournament including STEADY)
  let nextVid = 1;

  function processTournament(tid, cands, isLive) {
    const fanOriginY = TREE_TOP + row * TREE_GEN_HEIGHT;
    const fanEndY    = TREE_TOP + (row + 1) * TREE_GEN_HEIGHT;
    const n = cands.length || 1;
    const winnerIdx = cands.findIndex(c => c.is_winner);

    const candidateRecords = cands.map((c, i) => ({
      idx: c.candidate_idx ?? i,
      slot_role: c.slot_role || 'unknown',
      action: c.action,
      composite: c.composite_score ?? null,
      veto: c.veto_reason,
      is_winner: !!c.is_winner,
      bucket_val_loss: c.bucket_val_loss || {},
      metric_z_scores: c.metric_z_scores || {},
      probe_wall_clock_sec: c.probe_wall_clock_sec,
      probe_state: c.probe_state || 'done',
      x: fanX(trunkX, n, i),
      y: fanEndY,
    }));

    const tour = {
      id: tid,
      row,
      fan_origin_x: trunkX,
      fan_origin_y: fanOriginY,
      fan_end_y: fanEndY,
      parent_vertex_id: lastVertexId,
      winner_idx: winnerIdx >= 0 ? winnerIdx : null,
      winner_action: winnerIdx >= 0 ? cands[winnerIdx].action : null,
      candidates: candidateRecords,
      is_live: !!isLive,
    };
    tournaments.push(tour);

    if (winnerIdx >= 0 && !isLive) {
      // Trunk jogs to winner branch's x. New vertex at the end of the winning branch.
      const winnerX = candidateRecords[winnerIdx].x;
      const newId = 'V' + nextVid;
      vertices.push({
        id: newId, x: winnerX, y: fanEndY, label: newId,
        committed_tid: tid, action: cands[winnerIdx].action,
      });
      trunkX = winnerX;
      lastVertexId = newId;
      nextVid += 1;
    }
    row += 1;
  }

  for (const tid of tids) {
    const cands = byTid[tid].slice().sort((a, b) => a.candidate_idx - b.candidate_idx);
    processTournament(tid, cands, false);
  }

  // In-flight tournament (not yet in arena_log): append at next row.
  if (liveSnap && liveSnap.in_flight) {
    const liveTid = liveSnap.tournament_id;
    if (!tids.includes(liveTid)) {
      const liveCands = (liveSnap.candidates || []).map(c => ({
        candidate_idx: c.candidate_idx,
        slot_role: c.slot_role,
        action: c.action,
        composite_score: null,
        veto_reason: c.veto_reason,
        is_winner: false,
        probe_state: c.probe_state || 'queued',
        probe_wall_clock_sec: c.probe_wall_clock_sec,
        bucket_val_loss: {},
        metric_z_scores: {},
      }));
      processTournament(liveTid, liveCands, true);
    }
  }

  return { vertices, tournaments };
}

function escapeForAttr(s) {
  return String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// Faz 13.C — mirror server-side `_family_of(action)` so the tree colours
// each branch by mutation family. Bare action strings (no prefix) are V0
// atom-swaps; the no_op slot has action=null.
function familyOf(action) {
  if (action === null || action === undefined) return 'no_op';
  const s = String(action);
  if (s.includes(':')) return s.split(':', 1)[0];
  return 'atom_swap';
}

function renderTreeSVG(model) {
  const { vertices, tournaments } = model;
  // Height covers final fan_end_y + bottom margin for rotated labels.
  let maxY = TREE_TOP;
  for (const t of tournaments) maxY = Math.max(maxY, t.fan_end_y);
  for (const v of vertices) maxY = Math.max(maxY, v.y);
  const H = maxY + 100;
  treeSvg.setAttribute('viewBox', `0 0 ${TREE_W} ${H}`);
  treeSvg.setAttribute('width', TREE_W);
  treeSvg.setAttribute('height', H);

  // Vertex lookup by id for trunk-segment drawing.
  const vById = {};
  for (const v of vertices) vById[v.id] = v;

  const out = [];

  // ---- Trunk: one segment per tournament row -----------------------------
  // STEADY: vertical from (fan_origin_x, fan_origin_y) to (fan_origin_x, fan_end_y).
  // WINNER: diagonal from (fan_origin_x, fan_origin_y) to (winner_branch.x, fan_end_y)
  //         — this IS the winner-branch line, drawn in trunk style. We skip
  //         redrawing the winner branch in the candidate loop below.
  for (const t of tournaments) {
    if (t.is_live) continue;  // live tournament's "result" not yet known
    if (t.winner_idx === null) {
      // STEADY — trunk drops straight through this row.
      out.push(
        `<line class="tnode-trunk" x1="${t.fan_origin_x}" y1="${t.fan_origin_y}" ` +
        `x2="${t.fan_origin_x}" y2="${t.fan_end_y}"/>`
      );
    } else {
      // WINNER — trunk jogs to winner branch's x.
      const wb = t.candidates[t.winner_idx];
      out.push(
        `<line class="tnode-trunk winner" x1="${t.fan_origin_x}" y1="${t.fan_origin_y}" ` +
        `x2="${wb.x}" y2="${wb.y}"/>`
      );
    }
  }

  // ---- Tournament fans: losing branches (winner branch is the trunk seg) --
  for (const t of tournaments) {
    t.candidates.forEach((c, i) => {
      const isLive = !!t.is_live;
      const isWin = c.is_winner;
      const isVet = !!c.veto;
      const fam = familyOf(c.action);

      // Style buckets.
      let lineCls = 'tnode-branch-line';
      let nodeCls = 'tnode-branch-stub';
      if (isWin) {
        lineCls += ' winner';
        nodeCls = 'tnode-branch-winner';
      } else if (isVet) {
        nodeCls = 'tnode-branch-vetoed';
      }
      if (isLive && (c.probe_state === 'probing' || c.probe_state === 'queued')) {
        lineCls += ' pending';
        nodeCls = 'tnode-branch-pending';
      }

      // Draw the branch line UNLESS this is a non-live winner — that case is
      // already covered by the trunk segment above (drawing twice creates a
      // double-line). For live tournaments we still draw the winner branch
      // because trunk is suppressed (no result yet).
      const skipBranchLine = isWin && !isLive;
      if (!skipBranchLine) {
        out.push(
          `<line class="${lineCls}" x1="${t.fan_origin_x}" y1="${t.fan_origin_y}" ` +
          `x2="${c.x}" y2="${c.y}"/>`
        );
      }

      const payload = JSON.stringify({
        tid: t.id, idx: c.idx, slot: c.slot_role, action: c.action,
        family: fam,
        composite: c.composite, veto: c.veto, is_winner: c.is_winner,
        bucket: c.bucket_val_loss, mz: c.metric_z_scores,
        wc: c.probe_wall_clock_sec, probe_state: c.probe_state,
      });
      out.push(
        `<circle class="${nodeCls} fam-${fam}" cx="${c.x}" cy="${c.y}" r="${TREE_BRANCH_R}" ` +
        `data-payload="${escapeForAttr(payload)}"/>`
      );

      const shortLabel = c.action ? c.action.split('.').slice(1).join('.') : 'no_op';
      const lx = c.x;
      const ly = c.y + TREE_BRANCH_R + 11;
      out.push(
        `<text class="tnode-label" x="${lx}" y="${ly}" text-anchor="end" ` +
        `transform="rotate(${TREE_LABEL_ROT_DEG} ${lx} ${ly})">${escapeForAttr(shortLabel)}</text>`
      );
    });
  }

  // ---- Vertex dots on top of everything -----------------------------------
  for (const v of vertices) {
    const cls = v.id === 'V0' ? 'tnode-vertex tnode-vertex-root' : 'tnode-vertex';
    out.push(`<circle class="${cls}" cx="${v.x}" cy="${v.y}" r="${TREE_VERTEX_R}"/>`);
    out.push(
      `<text class="tnode-label" x="${v.x + TREE_VERTEX_R + 6}" y="${v.y + 4}" ` +
      `style="font-size: 10px; fill: var(--fg);">${v.label}</text>`
    );
  }

  treeSvg.innerHTML = out.join('');
}

// --- SVG zoom + pan -------------------------------------------------------
// We manipulate viewBox directly — cheaper than transforming a <g> on every
// tick because Chart.js doesn't co-trigger SVG re-layouts.

const treeHost = document.getElementById('tree-host');
const zoomReadout = document.getElementById('tree-zoom-readout');

// Baseline viewBox set on each render (full tree content). View = what the
// user is currently looking at (zoomed/panned subset).
let baselineVB = { x: 0, y: 0, w: TREE_W, h: 1 };
let viewVB     = { x: 0, y: 0, w: TREE_W, h: 1 };
let userPanned = false;     // once user interacts, don't auto-reset on rerender

function applyViewBox() {
  treeSvg.setAttribute('viewBox', `${viewVB.x} ${viewVB.y} ${viewVB.w} ${viewVB.h}`);
  const zoom = baselineVB.w / Math.max(1e-6, viewVB.w);
  zoomReadout.textContent = Math.round(zoom * 100) + '%';
}

function setBaselineFromSvg() {
  // Read what renderTreeSVG just wrote as viewBox.
  const vb = (treeSvg.getAttribute('viewBox') || '').split(/\s+/).map(Number);
  if (vb.length === 4 && vb.every(n => Number.isFinite(n))) {
    baselineVB = { x: vb[0], y: vb[1], w: vb[2], h: vb[3] };
    if (!userPanned) {
      viewVB = { ...baselineVB };
    }
    applyViewBox();
  }
}

function zoomAround(svgX, svgY, factor) {
  // factor < 1 zooms in (smaller window); factor > 1 zooms out.
  const minW = baselineVB.w * 0.25;     // 4× max zoom-in
  const maxW = baselineVB.w * 3.0;      // 1/3 max zoom-out
  let newW = viewVB.w * factor;
  newW = Math.max(minW, Math.min(maxW, newW));
  if (newW === viewVB.w) return;
  const newH = viewVB.h * (newW / viewVB.w);
  // Keep (svgX, svgY) under the cursor while we resize.
  const fx = (svgX - viewVB.x) / viewVB.w;     // 0..1
  const fy = (svgY - viewVB.y) / viewVB.h;
  viewVB.x = svgX - fx * newW;
  viewVB.y = svgY - fy * newH;
  viewVB.w = newW;
  viewVB.h = newH;
  userPanned = true;
  applyViewBox();
}

function clientToSvg(clientX, clientY) {
  const rect = treeSvg.getBoundingClientRect();
  const sx = viewVB.x + (clientX - rect.left) * (viewVB.w / rect.width);
  const sy = viewVB.y + (clientY - rect.top)  * (viewVB.h / rect.height);
  return [sx, sy];
}

if (treeHost) treeHost.addEventListener('wheel', (e) => {
  e.preventDefault();
  const [sx, sy] = clientToSvg(e.clientX, e.clientY);
  // Negative deltaY → wheel up → zoom in (smaller window).
  const factor = e.deltaY < 0 ? 0.85 : 1.18;
  zoomAround(sx, sy, factor);
}, { passive: false });

// Drag-to-pan.
let panState = null;
if (treeHost) treeHost.addEventListener('mousedown', (e) => {
  if (e.button !== 0) return;
  panState = { startClientX: e.clientX, startClientY: e.clientY,
               startVBX: viewVB.x, startVBY: viewVB.y };
  treeHost.classList.add('panning');
});
window.addEventListener('mousemove', (e) => {
  if (!panState) return;
  const rect = treeSvg.getBoundingClientRect();
  const dx = (e.clientX - panState.startClientX) * (viewVB.w / rect.width);
  const dy = (e.clientY - panState.startClientY) * (viewVB.h / rect.height);
  viewVB.x = panState.startVBX - dx;
  viewVB.y = panState.startVBY - dy;
  userPanned = true;
  applyViewBox();
});
window.addEventListener('mouseup', () => {
  if (!panState) return;
  panState = null;
  treeHost.classList.remove('panning');
});

if (treeHost) treeHost.addEventListener('dblclick', () => {
  userPanned = false;
  viewVB = { ...baselineVB };
  applyViewBox();
});

const btnTZI = document.getElementById('tree-zoom-in');
if (btnTZI) btnTZI.addEventListener('click', () => {
  const cx = viewVB.x + viewVB.w / 2;
  const cy = viewVB.y + viewVB.h / 2;
  zoomAround(cx, cy, 0.75);
});
const btnTZO = document.getElementById('tree-zoom-out');
if (btnTZO) btnTZO.addEventListener('click', () => {
  const cx = viewVB.x + viewVB.w / 2;
  const cy = viewVB.y + viewVB.h / 2;
  zoomAround(cx, cy, 1.33);
});
const btnTR = document.getElementById('tree-reset');
if (btnTR) btnTR.addEventListener('click', () => {
  userPanned = false;
  viewVB = { ...baselineVB };
  applyViewBox();
});
const btnTF = document.getElementById('tree-fit');
if (btnTF) btnTF.addEventListener('click', () => {
  // Fit current SVG content into the host viewport — equivalent to reset.
  userPanned = false;
  viewVB = { ...baselineVB };
  applyViewBox();
});
const btnTFS = document.getElementById('tree-fullscreen');
function isTreeFullscreen() {
  const sec = document.getElementById('tree');
  return !!(sec && sec.classList.contains('fullscreen-tree'));
}
function setTreeFullscreen(on) {
  const sec = document.getElementById('tree');
  const host = document.getElementById('tree-host');
  if (!sec || !host) return;
  sec.classList.toggle('fullscreen-tree', on);
  document.body.style.overflow = on ? 'hidden' : '';
  if (btnTFS) {
    btnTFS.textContent = on ? 'fullscreen_exit' : 'fullscreen';
    btnTFS.title = on ? 'Çıkış (Esc)' : 'Tam ekran';
  }
  requestAnimationFrame(() => {
    baselineVB.w = host.clientWidth;
    baselineVB.h = host.clientHeight;
    if (!userPanned) {
      viewVB.w = baselineVB.w;
      viewVB.h = baselineVB.h;
      applyViewBox();
    }
  });
}
if (btnTFS) btnTFS.addEventListener('click', () => setTreeFullscreen(!isTreeFullscreen()));
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && isTreeFullscreen()) setTreeFullscreen(false);
});


function attachTreeTooltip() {
  if (treeSvg) treeSvg.addEventListener('mousemove', (e) => {
    const el = e.target.closest('[data-payload]');
    if (!el) { treeTooltip.classList.add('hidden'); return; }
    let data;
    try { data = JSON.parse(el.getAttribute('data-payload')); } catch { return; }
    const composite = isNum(data.composite) ? data.composite.toFixed(3) : '—';
    const bucket = Object.entries(data.bucket || {})
      .map(([k, v]) => `<div class="tt-row"><span class="k">${k}</span><span>${(+v).toFixed(3)}</span></div>`).join('');
    const mz = Object.entries(data.mz || {})
      .map(([k, v]) => `<div class="tt-row"><span class="k">${k}</span><span>${(+v).toFixed(2)}</span></div>`).join('');
    treeTooltip.innerHTML = `
      <div class="tt-row"><span class="k">Turnuva</span><span>#${data.tid} • slot ${data.idx} • ${data.slot}</span></div>
      <div class="tt-row"><span class="k">Aksiyon</span><code>${data.action ?? '∅ no_op'}</code></div>
      <div class="tt-row"><span class="k">Family</span><span class="fam-pill fam-${data.family ?? 'no_op'}">${data.family ?? 'no_op'}</span></div>
      <div class="tt-row"><span class="k">Durum</span><span>${data.probe_state}${data.veto ? ' / VETO:' + data.veto : ''}${data.is_winner ? ' / KAZANAN' : ''}</span></div>
      <div class="tt-row"><span class="k">Composite</span><span>${composite}</span></div>
      ${bucket ? '<hr style="border-color:#222; margin:0.4em 0"/>' + bucket : ''}
      ${mz ? '<hr style="border-color:#222; margin:0.4em 0"/>' + '<div class="tt-row"><span class="k">Z-scores</span><span></span></div>' + mz : ''}
      ${isNum(data.wc) ? '<div class="tt-row"><span class="k">probe wall-clock</span><span>' + data.wc.toFixed(1) + ' s</span></div>' : ''}
    `;
    treeTooltip.style.left = Math.min(e.clientX + 12, window.innerWidth - 340) + 'px';
    treeTooltip.style.top  = Math.min(e.clientY + 12, window.innerHeight - 200) + 'px';
    treeTooltip.classList.remove('hidden');
  });
  if (treeSvg) treeSvg.addEventListener('mouseleave', () => treeTooltip.classList.add('hidden'));
}
attachTreeTooltip();

async function pollArena() {
  try {
    const [recRes, curRes] = await Promise.all([
      fetch('/api/arena/recent?n=50'),
      fetch('/api/arena/current'),
    ]);
    const recent = recRes.ok ? await recRes.json() : { tournaments: [] };
    const current = curRes.ok ? await curRes.json() : { in_flight: false };

    const flatRecords = [];
    for (const t of (recent.tournaments || [])) {
      for (const c of (t.candidates || [])) flatRecords.push(c);
    }
    const model = buildTreeModel(flatRecords, current);
    renderTreeSVG(model);
    setBaselineFromSvg();

    if (model.tournaments.length === 0) {
      treeStatus.textContent = 'arena log boş — plato algılanınca turnuva başlar';
    } else {
      const live = current.in_flight ? ' • CANLI #' + current.tournament_id : '';
      const winners = model.vertices.length - 1;
      treeStatus.textContent = `${model.tournaments.length} turnuva, ${winners} commit${live}`;
    }
  } catch (err) {
    treeStatus.textContent = 'arena hata: ' + err.message;
  }
}

pollArena();


// ============================================================================
// Faz 13.C — per-layer signal panel
// ============================================================================
const signalsTableEl = document.getElementById('signals-table');

function fmtSig(v) {
  if (v === null || v === undefined) return '—';
  if (Number.isNaN(v) || !Number.isFinite(v)) return '—';
  return Number(v).toFixed(3);
}

function renderSignals(snap) {
  if (!snap || snap.step === null || !snap.layers || snap.layers.length === 0) {
    signalsTableEl.innerHTML = '<div class="muted">eğitim başlamadı (sinyaller plato modunda doluyor)</div>';
    return;
  }
  // Find max grad_norm for relative bar width.
  const maxGrad = snap.layers.reduce(
    (m, l) => (Number.isFinite(l.grad_norm) ? Math.max(m, l.grad_norm) : m), 1e-9,
  );
  const rows = snap.layers.map((l) => {
    const barW = Number.isFinite(l.grad_norm)
      ? Math.max(2, Math.min(60, (l.grad_norm / maxGrad) * 60))
      : 0;
    return `<tr>
      <td>L${l.layer_idx}</td>
      <td>${fmtSig(l.attn_entropy)}</td>
      <td>
        <span class="signals-bar" style="width:${barW}px"></span>${fmtSig(l.grad_norm)}
      </td>
      <td>${fmtSig(l.saturation)}</td>
    </tr>`;
  }).join('');
  signalsTableEl.innerHTML = `
    <table>
      <thead><tr><th>layer</th><th>entropy</th><th>grad_norm</th><th>sat</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <div class="muted" style="margin-top:0.3rem">snapshot @ step ${snap.step}</div>
  `;
}

async function pollSignals() {
  try {
    const r = await fetch('/api/signals/latest');
    if (r.ok) renderSignals(await r.json());
  } catch {}
}


// ============================================================================
// Faz 13.C — SkyLadder status chip + last ramp note
// ============================================================================
const sSkyEl = document.getElementById('s-sky');
const sSkySubEl = document.getElementById('s-sky-sub');

async function pollSkyladder() {
  try {
    const r = await fetch('/api/train/skyladder');
    if (!r.ok) return;
    const sk = await r.json();
    if (!sk.active) {
      sSkyEl.textContent = '—';
      sSkySubEl.textContent = '—';
      return;
    }
    sSkyEl.textContent = `L${sk.current_level} • ${sk.max_seq_len} tok`;
    const sub = sk.commits_at_level !== null
      ? `${sk.commits_at_level} commit @ L${sk.current_level}`
      : 'aktif';
    sSkySubEl.textContent = sub;
  } catch {}
}


// ============================================================================
// Faz 13.C — Arena family + veto aggregation panel
// ============================================================================
const familyTableEl = document.getElementById('family-table');
const vetoTableEl = document.getElementById('veto-table');

function renderFamilyTable(analysis) {
  const entries = Object.entries(analysis.family_counts || {});
  if (entries.length === 0) {
    familyTableEl.innerHTML = '<div class="muted">arena log boş</div>';
    return;
  }
  entries.sort((a, b) => (b[1].tries || 0) - (a[1].tries || 0));
  const rows = entries.map(([fam, b]) => `
    <tr>
      <td><span class="fam-pill fam-${fam}">${fam}</span></td>
      <td>${b.tries}</td>
      <td>${b.wins}</td>
      <td>${(b.win_rate * 100).toFixed(1)}%</td>
    </tr>
  `).join('');
  familyTableEl.innerHTML = `
    <table>
      <thead><tr><th>family</th><th>tries</th><th>wins</th><th>rate</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <div class="muted" style="margin-top:0.3rem">${analysis.total_tournaments} turnuva, ${analysis.total_records} aday</div>
  `;
}

function renderVetoTable(analysis) {
  const entries = Object.entries(analysis.veto_counts || {});
  if (entries.length === 0) {
    vetoTableEl.innerHTML = '<div class="muted">—</div>';
    return;
  }
  entries.sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((s, [, n]) => s + n, 0);
  const rows = entries.map(([reason, n]) => `
    <tr>
      <td>${reason === 'none' ? '<span class="muted">geçti</span>' : reason}</td>
      <td>${n}</td>
      <td>${((n / total) * 100).toFixed(1)}%</td>
    </tr>
  `).join('');
  vetoTableEl.innerHTML = `
    <table>
      <thead><tr><th>sebep</th><th>n</th><th>%</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

async function pollAnalysis() {
  try {
    const r = await fetch('/api/arena/analysis');
    if (!r.ok) return;
    const a = await r.json();
    renderFamilyTable(a);
    renderVetoTable(a);
  } catch {}
}


// ============================================================================
// Faz 13.C — V1 data-prep button (501-aware; uses prepare_v1 endpoints)
// dataV1Btn (btn-faz2-v1) is declared near the top with the rest of the Faz 2 refs.
// ============================================================================
async function checkV1Config() {
  if (!dataV1Btn) return;
  try {
    const r = await fetch('/api/data/prepare_v1/config');
    if (!r.ok) return;
    const cfg = await r.json();
    const trOk = cfg.tr_long && cfg.tr_long.configured;
    const codeOk = cfg.code && cfg.code.configured;
    if (trOk || codeOk) {
      dataV1Btn.disabled = false;
      const parts = [];
      if (trOk) parts.push('tr_long');
      if (codeOk) parts.push('code');
      dataV1Btn.title = 'V1: ' + parts.join(' + ');
    } else {
      dataV1Btn.disabled = true;
      dataV1Btn.title = 'V1 yapılandırılmadı (mind/config.py V1_DATA_PREP)';
    }
  } catch {}
}

if (dataV1Btn) dataV1Btn.addEventListener('click', async () => {
  dataV1Btn.disabled = true;
  if (dataStatus) setStatus(dataStatus, 'V1 starting…', 'running');
  try {
    const r = await fetch('/api/data/prepare_v1/start', { method: 'POST' });
    if (r.status === 501) {
      const body = await r.json().catch(() => ({}));
      if (dataStatus) setStatus(dataStatus, '501: ' + (body.detail || 'V1 not configured'), 'bad');
      dataV1Btn.disabled = false;
      return;
    }
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const out = await r.json();
    if (dataStatus) setStatus(dataStatus, 'V1 prep running — task ' + out.task_id, 'running');
    startDataPoll(out.task_id);
  } catch (err) {
    if (dataStatus) setStatus(dataStatus, 'V1 error: ' + err.message, 'bad');
    dataV1Btn.disabled = false;
  }
});

// ============================================================================
// Pollers kick-off (signals/skyladder/analysis/arena)
// ============================================================================
checkV1Config();
setInterval(pollSignals, 2000);
setInterval(pollSkyladder, 2000);
setInterval(pollAnalysis, 5000);
setInterval(pollArena, 2000);
pollSignals();
pollSkyladder();
pollAnalysis();
