/**
 * PolicyKF static interactive web demo frontend (ES modules + Web Worker + offline uPlot copy, no build step).
 *
 * Supports English/Chinese bilingual switching (default English; copy centralized in i18n.js)
 * and the R-prior Bayesian reference in single-run mode (N=1).
 */

import {
  buildScenario, CARDS, composition, FAULTS, formatWarnings, MAX_T, MAX_T_SLOW, publicScenario, SHORTCUTS,
} from './scenario.js';
import {
  cardText, choiceLabel, dict, getLang, methodText, setLang, shortcutLabel, t,
} from './i18n.js';

const $ = (id) => document.getElementById(id);

const METHODS = [
  { id: 'w16', group: 'ours', kind: 'policykf', default: true },
  { id: 'w32', group: 'ours', kind: 'policykf', default: true },
  { id: 'w64', group: 'ours', kind: 'policykf', default: true },
  { id: 'kf', group: 'classic', kind: 'bayes', default: true },
  { id: 'gpb1', group: 'classic', kind: 'bayes', default: true },
  { id: 'aorkf', group: 'classic', kind: 'baseline', default: true },
  { id: 'ssmkf_s', group: 'classic', kind: 'baseline', default: true },
  { id: 'swrkf', group: 'classic', kind: 'baseline', default: true },
  { id: 'astf', group: 'classic', kind: 'baseline', default: true },
  { id: 'rprior', group: 'slow', kind: 'bayes', default: false, singleOnly: true },
];

const MC_CHOICES = [1, 30, 100];
const MC_DEFAULT = 30;

const COLORS = {
  w64: '#2f9e44', w32: '#1971c2', w16: '#15aabf',
  kf: '#868e96', gpb1: '#7048e8', aorkf: '#f59f00', ssmkf_s: '#e8590c', swrkf: '#a61e4d',
  astf: '#e64980', rprior: '#343a40',
};
const DASH = { kf: [6, 4], rprior: [2, 3] };
const EV = { outlier: '#fa5252', ghost: '#be4bdb', bias: '#fd7e14', proc: '#339af0', fault: '#000000' };
const GROUP_FILL = {
  ours: ['#d3f9d8', '#2b8a3e'],
  classic: ['#e9ecef', '#495057'],
  slow: ['#dee2e6', '#343a40'],
};
const CHI2_95 = 5.991464547107979;
const EXAMPLE = [[0, 0], [1500, 300], [2600, 1400], [3000, 2800], [4300, 3300], [5200, 2400]];
const YCAP = 1e4;

const S = {
  spec: null, scen: null, scenErr: null, scenState: 'none', lab: {},
  results: {}, resDigest: null, mc: null, show: {}, actionModel: null,
  worker: null, workerReady: false, workerState: 'loading', workerErr: null,
  verified: [], jobId: 0, activeJobId: null, running: false,
  runState: null, progState: null,
  view: { cx: 2600, cy: 1600, scale: 0.12 }, step: 0, inject: 'none', drag: null, tdrag: null,
  scrub: false, charts: [], ecdfChart: null, timeChart: null, flashUntil: 0,
  lastDigest: null, lastT: null, paretoZoom: null, paretoLay: null, paretoHi: null, paretoLegendSig: undefined,
};

/* ---------------- Utilities ---------------- */
function load(key, dflt) { try { const v = localStorage.getItem(key); return v ? JSON.parse(v) : dflt; } catch { return dflt; } }
function save(key, v) { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* ignore */ } }
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function fmt(v, d = 2) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const n = Number(v);
  return Math.abs(n) >= 1e5 ? n.toExponential(2) : n.toFixed(d);
}
function gnum(v) { return v === null || v === undefined ? '—' : String(+Number(v).toPrecision(4)); }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
function deep(o) { return JSON.parse(JSON.stringify(o)); }
function toast(msg, ms = 3500) {
  const el = $('toast'); el.textContent = msg; el.classList.remove('hidden');
  clearTimeout(toast.timer); toast.timer = setTimeout(() => el.classList.add('hidden'), ms);
}
function methodInfo(k) {
  const base = METHODS.find((m) => m.id === k) || { id: k, group: 'classic', kind: 'baseline' };
  const mt = methodText(k);
  return { ...base, ...mt };
}
function groupName(g) { return dict().groupNames[g] || g; }
function download(name, url) { const a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); }
function randSeed() { return Math.floor(Math.random() * 2 ** 31); }

function cardDefaults(defs) {
  const o = {};
  for (const [k, d] of Object.entries(defs.params)) o[k] = d.default;
  return o;
}
function defaultSpec() {
  return {
    version: 2, mode: 'drawn', waypoints: EXAMPLE.map((p) => p.slice()), speed: 15, T: 400, process_nominal: false,
    traj_seed: 1, noise: { seed: 20261102, cards: { meas_outlier: cardDefaults(CARDS.meas_outlier) } }, faults: {},
    x0_seed: 1, manual: [],
  };
}
function validSpec(s) {
  return s && s.version === 2 && s.noise && s.noise.cards && typeof s.noise.cards === 'object' && s.faults
    && Object.keys(s.noise.cards).every((k) => CARDS[k])
    && Object.keys(s.faults).every((k) => FAULTS[k])
    && Array.isArray(s.manual);
}

/* ---------------- Bilingual refresh ---------------- */
function applyStaticI18n() {
  const lang = getLang();
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.title = t('pageTitle');

  document.querySelectorAll('#langSwitch button').forEach((b) => {
    b.classList.toggle('on', b.dataset.lang === lang);
  });
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  document.querySelectorAll('[data-i18n-html]').forEach((el) => {
    el.innerHTML = t(el.dataset.i18nHtml);
  });
  document.querySelectorAll('[data-i18n-title]').forEach((el) => {
    el.title = t(el.dataset.i18nTitle);
  });
  document.querySelectorAll('[data-i18n-placeholder]').forEach((el) => {
    el.placeholder = t(el.dataset.i18nPlaceholder);
  });
  document.querySelectorAll('[data-i18n-aria]').forEach((el) => {
    el.setAttribute('aria-label', t(el.dataset.i18nAria));
  });

  $('rules').innerHTML = dict().compositionRules.map((r) => `<li>${esc(r)}</li>`).join('');
  $('notes').innerHTML = dict().notesItems.map((item) => `<li>${esc(item)}</li>`).join('');
  populateShortcuts();
  renderBadgeAndBanner();
  renderRunStatus();
}

function populateShortcuts() {
  for (const id of ['tbShortcut', 'shortcut2']) {
    const sel = $(id);
    sel.innerHTML = `<option value="">${esc(t('tbShortcutPlaceholder'))}</option>`;
    for (const sc of SHORTCUTS) {
      const o = document.createElement('option');
      o.value = sc.id;
      o.textContent = shortcutLabel(sc.id);
      sel.appendChild(o);
    }
  }
}

function renderBadgeAndBanner() {
  const badge = $('checkBadge');
  const banner = $('checkBanner');
  badge.title = t('badgeTitle');
  if (S.workerState === 'ready') {
    badge.className = 'badge passed';
    badge.textContent = t('badgeReady', { n: S.verified.length });
    banner.classList.add('hidden');
  } else if (S.workerState === 'fatal') {
    badge.className = 'badge failed';
    badge.textContent = t('badgeFailed');
    banner.innerHTML = t('fatalBanner', { error: esc(S.workerErr || '') });
    banner.classList.remove('hidden');
  } else if (S.workerState === 'error') {
    badge.className = 'badge failed';
    badge.textContent = t('badgeWorkerErr');
    banner.textContent = t('workerErrorBanner', { error: S.workerErr || '' });
    banner.classList.remove('hidden');
  } else {
    badge.className = 'badge pending';
    badge.textContent = t('badgeLoading');
    banner.classList.add('hidden');
  }
}

function formatPhase(phaseKey, phaseParams) {
  if (!phaseKey) return '';
  return t(phaseKey, phaseParams);
}

function renderRunStatus() {
  if (S.progState) {
    const p = S.progState;
    if (p.kind === 'progress') {
      const phase = formatPhase(p.phaseKey, p.phaseParams);
      const eta = p.eta === null || p.eta === undefined ? null : (p.eta < 10 ? p.eta.toFixed(1) : String(Math.round(p.eta)));
      $('tbProg').textContent = t('statusProgress', { phase, done: p.done, total: p.total, sec: p.elapsed.toFixed(1), eta });
      $('runStatus').textContent = t('statusProgressSide', { phase, done: p.done, total: p.total });
    } else if (p.kind === 'starting') {
      $('tbProg').textContent = t('statusStarting');
      $('runStatus').textContent = t('statusRunningN', { n: p.n });
    } else if (p.kind === 'canceling') {
      $('tbProg').textContent = t('statusCanceling');
    } else if (p.kind === 'done') {
      $('tbProg').textContent = t('statusDoneShort', { sec: p.elapsed.toFixed(1) });
      $('runStatus').textContent = t('statusDoneLong', {
        count: Object.keys(S.results).length, n: p.n, sec: p.elapsed.toFixed(1), digest: p.digest,
      });
    } else if (p.kind === 'canceled') {
      $('tbProg').textContent = t('statusCanceledShort');
      $('runStatus').textContent = t('statusCanceledLong');
    } else if (p.kind === 'error') {
      $('tbProg').textContent = t('statusFailedShort');
      $('runStatus').innerHTML = `<span class="fail">${esc(t('statusFailedLong', { err: p.error }))}</span>`;
    } else if (p.kind === 'cleared') {
      $('tbProg').textContent = '';
      $('runStatus').textContent = t(p.msgKey);
    }
  }
}

function switchLanguage(lang) {
  setLang(lang);
  S.paretoLegendSig = undefined;
  applyStaticI18n();
  buildMethodList();
  renderCards('noise');
  renderCards('fault');
  renderInjectList();
  refreshScenChipAndInfo();
  renderTable();
  renderStats();
  buildActionCharts();
  renderCheckTable(S.workerErr);
  drawAll();
  resize();
}

/* ---------------- Web Worker management ---------------- */
function initWorker() {
  S.workerState = 'loading';
  S.workerErr = null;
  renderBadgeAndBanner();

  const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  S.worker = worker;

  worker.addEventListener('message', (e) => {
    const msg = e.data;
    if (!msg) return;
    if (msg.type === 'ready') {
      S.workerReady = true;
      S.workerState = 'ready';
      S.workerErr = null;
      S.verified = msg.verified || [];
      renderBadgeAndBanner();
      renderCheckTable();
      setRunUI(S.running);
      return;
    }
    if (msg.type === 'fatal') {
      S.workerReady = false;
      S.workerState = 'fatal';
      S.workerErr = msg.error;
      renderBadgeAndBanner();
      renderCheckTable(msg.error);
      return;
    }
    if (msg.jobId !== S.activeJobId) return;

    if (msg.type === 'progress') {
      S.progState = {
        kind: 'progress',
        phaseKey: msg.phaseKey,
        phaseParams: msg.phaseParams,
        done: msg.done,
        total: msg.total,
        elapsed: msg.elapsed,
        eta: msg.eta,
      };
      renderRunStatus();
      return;
    }
    if (msg.type === 'single') {
      const res = msg.data;
      if (S.scen && res.digest === S.scen.digest) {
        S.results = res.results;
        S.resDigest = res.digest;
        for (const k of Object.keys(res.results)) {
          if (S.show[k] === undefined) S.show[k] = true;
        }
        const policykfs = Object.keys(S.results).filter((k) => S.results[k].ok && S.results[k].actions);
        if (!policykfs.includes(S.actionModel)) S.actionModel = policykfs.includes('w64') ? 'w64' : policykfs[0] || null;
        renderTable();
        buildActionCharts();
        drawAll();
      }
      return;
    }
    if (msg.type === 'done') {
      S.running = false;
      setRunUI(false);
      if (S.scen && msg.mc.digest === S.scen.digest) {
        S.mc = msg.mc;
        S.paretoZoom = null;
        S.paretoLegendSig = undefined;
        renderTable();
        renderStats();
      }
      S.progState = { kind: 'done', elapsed: msg.elapsed, n: msg.mc.n, digest: msg.mc.digest };
      renderRunStatus();
      if (msg.mc.n > 1) toast(t('toastMcUpdated'));
      S.activeJobId = null;
      return;
    }
    if (msg.type === 'canceled') {
      S.running = false;
      setRunUI(false);
      S.progState = { kind: 'canceled' };
      renderRunStatus();
      S.activeJobId = null;
      return;
    }
    if (msg.type === 'error') {
      S.running = false;
      setRunUI(false);
      S.progState = { kind: 'error', error: msg.error };
      renderRunStatus();
      toast(t('toastRunFailed', { err: msg.error }));
      S.activeJobId = null;
    }
  });

  worker.addEventListener('error', (err) => {
    S.workerReady = false;
    S.running = false;
    S.workerState = 'error';
    S.workerErr = err.message || 'Unknown error';
    setRunUI(false);
    renderBadgeAndBanner();
  });

  const weightsBaseUrl = new URL('../weights/', import.meta.url).href;
  worker.postMessage({ type: 'init', weightsBaseUrl });
}

/* ---------------- Initialization ---------------- */
function init() {
  S.spec = load('policykf-web-spec-v2', null);
  if (!validSpec(S.spec)) S.spec = defaultSpec();
  buildToolbar();
  applyStaticI18n();
  buildMethodList();
  syncControls();
  bindControls();
  bindCanvas();
  bindTimeline();
  renderTable();
  renderStats();
  renderCheckTable();
  setInjectMode('none');
  window.addEventListener('resize', resize);
  resize();
  requestScenario(true);
  initWorker();
}

function buildToolbar() {
  for (const id of ['tbShortcut', 'shortcut2']) {
    $(id).addEventListener('change', (e) => { if (e.target.value) applyShortcut(e.target.value); e.target.value = ''; });
  }
  const n = $('tbN'); n.innerHTML = '';
  for (const v of MC_CHOICES) {
    const o = document.createElement('option'); o.value = v; o.textContent = v; n.appendChild(o);
  }
  const savedN = load('policykf-web-n', MC_DEFAULT);
  n.value = String(MC_CHOICES.includes(savedN) ? savedN : MC_DEFAULT);
  n.addEventListener('change', () => {
    save('policykf-web-n', Number(n.value));
    syncRpriorAvailability();
  });
}

/* ---------------- Noise / fault cards ---------------- */
function cardSummary(group, name, defs, p) {
  const ct = cardText(group, name);
  const sep = dict().compoFmt.listSep;
  const parts = [];
  for (const [k, d] of Object.entries(defs.params)) {
    const v = p[k];
    if (d.kind === 'choice') {
      if (k === 'form' || k === 'dir') parts.push(choiceLabel(k, v));
      continue;
    }
    if (k === 'angle' && p.dir === 'random') continue;
    if (p.form === 'cos' && k === 'd0') continue;
    if (p.form === 'range' && ['cq0', 'cq1', 'cr0', 'cr1'].includes(k)) continue;
    const rawLab = (ct.params && ct.params[k]) || k;
    const cleanLab = rawLab.replace(/[（(].*[）)]/, '').trim();
    parts.push(`${cleanLab}=${v === null ? t('nullMidpoint') : gnum(v)}`);
  }
  return parts.join(sep);
}

function renderCards(group) {
  const defsAll = group === 'noise' ? CARDS : FAULTS;
  const state = group === 'noise' ? S.spec.noise.cards : S.spec.faults;
  const tiles = $(group === 'noise' ? 'noiseTiles' : 'faultTiles'); tiles.innerHTML = '';
  const params = $(group === 'noise' ? 'noiseParams' : 'faultParams'); params.innerHTML = '';
  for (const [name, defs] of Object.entries(defsAll)) {
    const ct = cardText(group, name);
    const on = !!state[name];
    const b = document.createElement('button'); b.className = 'tile' + (on ? ' on' : '');
    b.innerHTML = `${on ? '☑' : '☐'} ${esc(ct.label)}<small>${on ? esc(cardSummary(group, name, defs, state[name])) : esc(ct.desc)}</small>`;
    b.title = `${ct.desc}\n${t('cardSourceTipPrefix')}${ct.source}`;
    b.addEventListener('click', () => toggleCard(group, name));
    tiles.appendChild(b);
    if (on) params.appendChild(cardPanel(group, name, defs, state[name]));
  }
}

function cardPanel(group, name, defs, p) {
  const ct = cardText(group, name);
  const box = document.createElement('div'); box.className = 'cardparams';
  box.innerHTML = `<div class="ch"><span>${esc(ct.label)}</span><span><button data-a="reset">${esc(t('cardReset'))}</button> <button data-a="off" title="${esc(t('cardOffTitle'))}">✕</button></span></div>
    <div class="cd">${esc(ct.desc)}<br>${esc(t('cardSourcePrefix'))}${esc(ct.source)}</div>`;
  box.querySelector('[data-a=reset]').addEventListener('click', () => setCard(group, name, cardDefaults(defs)));
  box.querySelector('[data-a=off]').addEventListener('click', () => toggleCard(group, name));
  for (const [key, d] of Object.entries(defs.params)) {
    if (p.form === 'cos' && key === 'd0') continue;
    if (p.form === 'range' && ['cq0', 'cq1', 'cr0', 'cr1'].includes(key)) continue;
    if (key === 'angle' && p.dir === 'random') continue;
    box.appendChild(paramRow(group, name, key, d, p[key]));
  }
  return box;
}

function paramRow(group, name, key, d, value) {
  const ct = cardText(group, name);
  const label = (ct.params && ct.params[key]) || key;
  const unit = (ct.units && ct.units[key]) || '';
  const row = document.createElement('div'); row.className = 'prow'; row.dataset.key = key;
  const hi = stepParamMax(group, key, d.max);
  const rangeTxt = d.kind === 'choice'
    ? ''
    : t('paramRange', {
      min: gnum(d.min),
      max: gnum(hi),
      unit,
      dflt: d.default === null ? t('nullMidpoint') : gnum(d.default),
    });
  row.innerHTML = `<div class="pl"><span>${esc(label)}</span><small>${esc(rangeTxt)}</small></div>`;
  const commit = (v, rerender) => {
    const st = group === 'noise' ? S.spec.noise.cards : S.spec.faults;
    st[name][key] = v;
    // Coupled limits: when one value changes, push the values it constrains to a valid range instead of waiting for validation to fail.
    for (const [k2, v2] of Object.entries(coupleParams(name, key, st[name]))) {
      st[name][k2] = v2;
      const sib = row.parentElement && row.parentElement.querySelector(`.prow[data-key="${k2}"]`);
      if (sib && sib._set) sib._set(v2);
    }
    scheduleScenario();
    if (rerender) renderCards(group); else updateTile(group);
  };
  if (d.kind === 'choice') {
    const sel = document.createElement('select');
    for (const v of d.options) {
      const o = document.createElement('option'); o.value = v; o.textContent = choiceLabel(key, v); sel.appendChild(o);
    }
    sel.value = value; sel.addEventListener('change', () => commit(sel.value, true));
    row.appendChild(sel);
    return row;
  }
  const log = !!d.log;
  const toS = (v) => (log ? Math.log10(Math.max(v, d.min)) : v);
  const fromS = (s) => { let v = log ? 10 ** Number(s) : Number(s); if (d.integer) v = Math.round(v); return +v.toPrecision(6); };
  const slider = document.createElement('input'); slider.type = 'range';
  slider.min = toS(d.min); slider.max = toS(hi); slider.step = log ? 0.01 : (d.step || (d.integer ? 1 : (d.max - d.min) / 200));
  const num = document.createElement('input'); num.type = 'number'; num.min = d.min; num.max = hi; num.step = d.integer ? 1 : 'any';
  const isNull = value === null || value === undefined;
  if (d.nullable) {
    const nb = document.createElement('label'); nb.className = 'nullbox';
    nb.innerHTML = `<input type="checkbox" ${isNull ? 'checked' : ''}> ${esc(t('nullMidpoint'))}`;
    nb.querySelector('input').addEventListener('change', (e) => {
      const T = S.scen ? S.scen.T : 400;
      commit(e.target.checked ? null : Math.floor((T - 1) / 2), true);
    });
    row.appendChild(nb);
  }
  const v0 = isNull ? (S.scen ? Math.floor((S.scen.T - 1) / 2) : 0) : value;
  slider.value = toS(v0); num.value = v0; slider.disabled = num.disabled = isNull;
  slider.addEventListener('input', () => { const v = fromS(slider.value); num.value = v; commit(v, false); });
  num.addEventListener('change', () => {
    const v = clamp(Number(num.value), d.min, hi);
    num.value = v; slider.value = toS(v); commit(d.integer ? Math.round(v) : v, false);
  });
  row._set = (v) => { num.value = v; slider.value = toS(v); };
  row.appendChild(slider); row.appendChild(num);
  return row;
}

/** The cosine amplitude of time-varying noise cannot exceed its mean (c1 <= c0); editing either one pushes the other. */
function coupleParams(name, key, p) {
  if (name !== 'time_varying') return {};
  const pairs = { cq0: ['cq0', 'cq1'], cq1: ['cq0', 'cq1'], cr0: ['cr0', 'cr1'], cr1: ['cr0', 'cr1'] };
  const pr = pairs[key];
  if (!pr) return {};
  const [m, a] = pr;
  if (p[a] <= p[m]) return {};
  return key === m ? { [a]: p[m] } : { [m]: p[a] };
}

/** Upper-bound fault and bias start steps by the current trajectory length (bias <= T-1, filter fault <= T-2). */
function stepParamMax(group, key, dmax) {
  if (!S.scen) return dmax;
  if (group === 'noise' && key === 't_s') return Math.min(dmax, S.scen.T - 1);
  if (group === 'fault' && key === 't') return Math.min(dmax, Math.max(0, S.scen.T - 2));
  return dmax;
}

/** After the trajectory shrinks, pull step indices back inside it instead of letting the scenario warn and ignore them. Returns whether anything changed. */
function clampSpecToTrack(spec, T) {
  let changed = false;
  const lim = (v, hi) => { if (v !== null && v !== undefined && v > hi) { changed = true; return hi; } return v; };
  const bs = spec.noise.cards.bias_step;
  if (bs) bs.t_s = lim(bs.t_s, T - 1);
  for (const f of Object.values(spec.faults)) f.t = lim(f.t, Math.max(0, T - 2));
  for (const it of spec.manual || []) {
    if (it.type === 'shock' || it.type === 'outlier') it.k = lim(it.k, T - 1);
    else if (it.type === 'bias') { it.k0 = lim(it.k0, T - 1); if (it.k1 < it.k0) { it.k1 = it.k0; changed = true; } }
  }
  return changed;
}

function updateTile(group) {
  const defsAll = group === 'noise' ? CARDS : FAULTS;
  const state = group === 'noise' ? S.spec.noise.cards : S.spec.faults;
  const tiles = $(group === 'noise' ? 'noiseTiles' : 'faultTiles').children;
  Object.keys(defsAll).forEach((name, i) => {
    if (state[name] && tiles[i]) tiles[i].querySelector('small').textContent = cardSummary(group, name, defsAll[name], state[name]);
  });
}

function toggleCard(group, name) {
  const defs = (group === 'noise' ? CARDS : FAULTS)[name];
  const state = group === 'noise' ? S.spec.noise.cards : S.spec.faults;
  if (state[name]) delete state[name]; else state[name] = cardDefaults(defs);
  renderCards(group); scheduleScenario();
}

function setCard(group, name, params) {
  (group === 'noise' ? S.spec.noise.cards : S.spec.faults)[name] = params;
  renderCards(group); scheduleScenario();
}

function applyShortcut(id) {
  const sc = SHORTCUTS.find((x) => x.id === id); if (!sc) return;
  const fill = (defsAll, cards) => {
    const o = {};
    for (const [k, p] of Object.entries(cards)) o[k] = Object.assign(cardDefaults(defsAll[k]), p);
    return o;
  };
  if (sc.noise !== undefined) S.spec.noise.cards = fill(CARDS, sc.noise);
  if (sc.faults !== undefined) S.spec.faults = fill(FAULTS, sc.faults);
  renderCards('noise'); renderCards('fault'); scheduleScenario();
  toast(t('toastShortcutApplied', { label: shortcutLabel(id) }));
}

/* ---------------- Left-panel methods and controls ---------------- */
function buildMethodList() {
  const box = $('methodList'); box.innerHTML = '';
  const saved = load('policykf-web-methods', null);
  for (const g of ['ours', 'classic', 'slow']) {
    const h = document.createElement('div'); h.className = 'methods-group'; h.textContent = groupName(g); box.appendChild(h);
    for (const m of METHODS.filter((x) => x.group === g)) {
      const mi = methodInfo(m.id);
      const row = document.createElement('label'); row.className = 'mrow'; row.dataset.method = m.id;
      const checked = saved ? saved.includes(m.id) : m.default;
      const meta = m.singleOnly ? t('methodMetaSlow') : t('methodMetaF64');
      row.innerHTML = `<input type="checkbox" value="${m.id}" ${checked ? 'checked' : ''}><span class="dot" style="background:${COLORS[m.id] || '#000'}"></span>${esc(mi.label)}<span class="meta">${esc(meta)}</span>`;
      row.title = `${mi.note}\n${t('methodTooltipImpl')}: ${mi.impl}`;
      row.querySelector('input').addEventListener('change', () => save('policykf-web-methods', selectedMethodsRaw()));
      box.appendChild(row);
    }
  }
  syncRpriorAvailability();
}

function syncRpriorAvailability() {
  const isSingle = Number($('tbN').value) === 1;
  const row = document.querySelector('#methodList .mrow[data-method="rprior"]');
  if (!row) return;
  const input = row.querySelector('input');
  input.disabled = !isSingle;
  row.classList.toggle('disabled', !isSingle);
  const mi = methodInfo('rprior');
  row.title = isSingle
    ? `${mi.note}\n${t('methodTooltipImpl')}: ${mi.impl}`
    : `${t('rpriorDisabledHint')}\n${mi.note}`;
}

function selectedMethodsRaw() {
  return [...document.querySelectorAll('#methodList input:checked')].map((x) => x.value);
}

function selectedMethods() {
  const isSingle = Number($('tbN').value) === 1;
  return [...document.querySelectorAll('#methodList input:checked')]
    .filter((x) => isSingle || x.value !== 'rprior')
    .map((x) => x.value);
}

function syncControls() {
  const s = S.spec;
  document.querySelectorAll('input[name=mode]').forEach((r) => { r.checked = r.value === s.mode; });
  $('drawnBox').classList.toggle('hidden', s.mode !== 'drawn');
  $('randomBox').classList.toggle('hidden', s.mode !== 'random_cv');
  $('ood').classList.toggle('hidden', s.mode !== 'drawn');
  $('speed').value = s.speed; $('randT').value = s.T; $('procNominal').checked = !!s.process_nominal;
  $('noiseSeed').value = s.noise.seed; $('x0Seed').value = s.x0_seed; $('trajSeed').value = s.traj_seed;
  renderCards('noise'); renderCards('fault'); renderInjectList();
}

function bindControls() {
  document.querySelectorAll('#langSwitch button').forEach((b) => {
    b.addEventListener('click', () => {
      if (b.dataset.lang !== getLang()) switchLanguage(b.dataset.lang);
    });
  });
  document.querySelectorAll('input[name=mode]').forEach((r) => r.addEventListener('change', () => {
    S.spec.mode = r.value; syncControls(); requestScenario(true);
  }));
  $('speed').addEventListener('change', (e) => { S.spec.speed = Number(e.target.value); scheduleScenario(); });
  $('procNominal').addEventListener('change', (e) => { S.spec.process_nominal = e.target.checked; scheduleScenario(true); });
  $('randT').addEventListener('change', (e) => { S.spec.T = clamp(Number(e.target.value), 10, MAX_T); scheduleScenario(true); });
  $('trajSeed').addEventListener('change', (e) => { S.spec.traj_seed = Number(e.target.value); scheduleScenario(true); });
  $('tbRandom').addEventListener('click', () => { S.spec.mode = 'random_cv'; S.spec.traj_seed = randSeed(); syncControls(); requestScenario(true); });
  $('tbExample').addEventListener('click', () => { S.spec.mode = 'drawn'; S.spec.waypoints = EXAMPLE.map((p) => p.slice()); syncControls(); requestScenario(true); });
  $('tbClear').addEventListener('click', () => { S.spec.mode = 'drawn'; S.spec.waypoints = []; S.spec.manual = []; syncControls(); requestScenario(false); });
  $('btnUndo').addEventListener('click', () => { S.spec.waypoints.pop(); requestScenario(false); });
  $('tbGen').addEventListener('click', () => { clearTimeout(scenTimer); requestScenario(S.spec.mode === 'random_cv'); });
  $('noiseSeed').addEventListener('change', (e) => { S.spec.noise.seed = Number(e.target.value); scheduleScenario(); });
  $('x0Seed').addEventListener('change', (e) => { S.spec.x0_seed = Number(e.target.value); scheduleScenario(); });
  $('btnReseed').addEventListener('click', () => { S.spec.noise.seed = randSeed(); $('noiseSeed').value = S.spec.noise.seed; scheduleScenario(); });
  $('btnReseedX0').addEventListener('click', () => { S.spec.x0_seed = randSeed(); $('x0Seed').value = S.spec.x0_seed; scheduleScenario(); });
  document.querySelectorAll('#injectModes button').forEach((b) => b.addEventListener('click', () => setInjectMode(b.dataset.mode)));
  for (const id of ['tbRun', 'btnRun']) $(id).addEventListener('click', startRun);
  $('tbCancel').addEventListener('click', cancelRun);
  $('btnAll').addEventListener('click', () => {
    document.querySelectorAll('#methodList input').forEach((x) => {
      if (!x.disabled) x.checked = true;
    });
    save('policykf-web-methods', selectedMethodsRaw());
  });
  $('btnOurs').addEventListener('click', () => {
    document.querySelectorAll('#methodList input').forEach((x) => {
      x.checked = methodInfo(x.value).group === 'ours';
    });
    save('policykf-web-methods', selectedMethodsRaw());
  });
  $('btnFit').addEventListener('click', () => { fitView(); drawWorld(); });
  for (const id of ['showBase', 'showTruth', 'showZ', 'showEll']) $(id).addEventListener('change', drawWorld);
  $('logStats').addEventListener('change', renderStats);
  bindPareto();
  $('actionModel').addEventListener('change', (e) => { S.actionModel = e.target.value; buildActionCharts(); });
  $('slider').addEventListener('input', (e) => setStep(Number(e.target.value)));
  $('btnExportJson').addEventListener('click', exportJson);
  $('fileImport').addEventListener('change', (e) => { if (e.target.files[0]) importJson(e.target.files[0]); e.target.value = ''; });
  $('btnExportPng').addEventListener('click', exportPng);
  $('checkBadge').addEventListener('click', () => $('checkCard').scrollIntoView({ behavior: 'smooth' }));
  $('tbResults').addEventListener('click', (e) => { e.preventDefault(); $('results').scrollIntoView({ behavior: 'smooth' }); });
  document.addEventListener('keydown', (e) => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName) || !S.scen) return;
    if (e.key === 'ArrowRight') { setStep(S.step + (e.shiftKey ? 10 : 1)); e.preventDefault(); }
    if (e.key === 'ArrowLeft') { setStep(S.step - (e.shiftKey ? 10 : 1)); e.preventDefault(); }
  });
}

function setInjectMode(mode) {
  S.inject = mode;
  document.querySelectorAll('#injectModes button').forEach((b) => b.classList.toggle('on', b.dataset.mode === mode));
  document.querySelectorAll('#injectParams > div').forEach((d) => d.classList.toggle('on', d.dataset.for === mode));
  $('world').style.cursor = mode === 'none' ? 'crosshair' : 'copy';
}

function renderInjectList() {
  const ul = $('injectList'); ul.innerHTML = '';
  S.spec.manual.forEach((m, i) => {
    const li = document.createElement('li');
    let txt;
    if (m.type === 'outlier') txt = t('injItemOutlier', { k: m.k, t: m.k + 1, sigma: m.sigma, angle: fmt(m.angle_deg, 1) });
    else if (m.type === 'bias') txt = t('injItemBias', { k0: m.k0, k1: m.k1, bx: m.bx_sigma, by: m.by_sigma });
    else txt = t('injItemShock', { k: m.k, t: m.k + 1, dv: m.dv, angle: m.angle_deg });
    li.innerHTML = `<span>${esc(txt)}</span><button title="${esc(t('injDelTitle'))}">✕</button>`;
    li.querySelector('button').addEventListener('click', () => { S.spec.manual.splice(i, 1); renderInjectList(); scheduleScenario(); });
    ul.appendChild(li);
  });
  if (!S.spec.manual.length) ul.innerHTML = `<li class="small">${esc(t('injEmpty'))}</li>`;
}

function addInjection(type, k, k1) {
  if (type === 'outlier') {
    const a = $('outAngle').value === '' ? Math.round(Math.random() * 3600) / 10 : Number($('outAngle').value);
    S.spec.manual.push({ type, k, sigma: Number($('outSigma').value), angle_deg: a });
  } else if (type === 'shock') {
    S.spec.manual.push({ type, k, dv: Number($('shockDv').value), angle_deg: Number($('shockAngle').value) });
  } else if (type === 'bias') {
    S.spec.manual.push({ type, k0: Math.min(k, k1), k1: Math.max(k, k1), bx_sigma: Number($('biasX').value), by_sigma: Number($('biasY').value) });
  }
  renderInjectList(); scheduleScenario();
}

/* ---------------- Local scenario generation and state ---------------- */
let scenTimer = null;
function scheduleScenario(fit = false) { clearTimeout(scenTimer); setScenState('busy'); scenTimer = setTimeout(() => requestScenario(fit), 80); }

function clearResults(msgKey = null) {
  S.results = {}; S.resDigest = null; S.mc = null; S.paretoZoom = null; S.paretoLegendSig = undefined;
  if (msgKey) {
    S.progState = { kind: 'cleared', msgKey };
    renderRunStatus();
  }
  renderTable(); renderStats(); buildActionCharts();
}

function setScenState(state, text = null) {
  S.scenState = state; const chip = $('scenChip');
  const cls = { ok: 'ok', busy: 'busy', insufficient: 'warnc', error: 'err', none: 'wait' }[state] || 'wait';
  chip.className = 'chip ' + cls;
  chip.textContent = text || {
    busy: t('scenBusy'),
    insufficient: t('scenInsufficient'),
    none: t('scenNone'),
  }[state] || chip.textContent;
  chip.title = chip.textContent;
  $('tbGen').textContent = S.scen ? t('tbRegen') : t('tbGen');
}

function refreshScenChipAndInfo() {
  if (S.scen) {
    const sc = S.scen;
    const n = (k) => (sc.labels[k] || []).length;
    setScenState('ok', t('scenOk', { T: sc.T, out: n('outlier'), proc: n('proc'), faults: sc.faults.length }));
  } else if (S.scenState === 'error') {
    setScenState('error', t('scenErrChip', { err: S.scenErr || '' }));
  } else {
    setScenState(S.scenState);
  }
  updateScenInfo();
}

function requestScenario(fit) {
  save('policykf-web-spec-v2', S.spec);
  if (S.spec.mode === 'drawn' && S.spec.waypoints.length < 2) {
    S.scen = null; S.scenErr = null; setScenState('insufficient');
    if (S.resDigest) clearResults();
    updateScenInfo(); drawAll(); return;
  }
  try {
    let raw = buildScenario(S.spec);
    if (clampSpecToTrack(S.spec, raw.T)) { save('policykf-web-spec-v2', S.spec); raw = buildScenario(S.spec); }
    const sc = publicScenario(raw);
    S.scen = sc; S.scenErr = null;
    S.spec.manual = sc.spec.manual; renderInjectList();
    S.lab = {}; for (const [k, v] of Object.entries(sc.labels)) S.lab[k] = new Set(v);
    if (S.resDigest && S.resDigest !== sc.digest) clearResults('scenClearedMsg');
    S.step = clamp(S.step, 0, sc.T - 1);
    $('slider').max = sc.T - 1; $('slider').value = S.step;
    if (fit) fitView();
    refreshScenChipAndInfo();
    if (sc.digest !== S.lastDigest) { S.lastDigest = sc.digest; flash(); }
    if (sc.T !== S.lastT) { S.lastT = sc.T; renderCards('fault'); renderCards('noise'); }
  } catch (e) {
    S.scen = null; S.scenErr = e.message; setScenState('error', t('scenErrChip', { err: e.message }));
    if (S.resDigest) clearResults();
    updateScenInfo();
  }
  drawAll();
}

function flash() {
  S.flashUntil = performance.now() + 900;
  const card = $('canvasCard'); card.classList.remove('flash'); void card.offsetWidth; card.classList.add('flash');
  const tick = () => { drawWorld(); if (performance.now() < S.flashUntil) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}

function pathLength() {
  if (!S.scen || !S.scen.base) return null;
  const b = S.scen.base; let L = 0;
  for (let i = 1; i < b.length; i++) L += Math.hypot(b[i][0] - b[i - 1][0], b[i][1] - b[i - 1][1]);
  return L;
}

function updateScenInfo() {
  const box = $('scenInfo'); const msg = $('worldMsg');
  if (!S.scen) {
    box.textContent = S.scenErr || '';
    msg.textContent = S.spec.mode === 'drawn' && S.spec.waypoints.length < 2
      ? t('canvasEmptyDrawn')
      : (S.scenErr ? t('canvasScenErr', { err: S.scenErr }) : '');
    $('tbCompo').textContent = t('tbCompoPrefix') + t('compoEmpty');
    $('compoText').textContent = '';
    return;
  }
  msg.textContent = '';
  const sc = S.scen; const L = pathLength();
  const n = (k) => (sc.labels[k] || []).length;
  const compo = composition(sc.spec, sc.T);
  const warns = formatWarnings(sc.warnings);
  const warnHtml = warns.length ? `<br><span class="fail">${esc(warns.join(dict().compoFmt.sep))}</span>` : '';
  box.innerHTML = t('scenInfoHtml', {
    T: sc.T,
    sec: sc.T * sc.Ts,
    lenKm: L !== null ? (L / 1000).toFixed(2) : null,
    out: n('outlier'),
    ghost: n('ghost'),
    bias: n('bias'),
    proc: n('proc'),
    faults: sc.faults.length,
    digest: sc.digest,
    warnHtml,
  });
  $('tbCompo').textContent = t('tbCompoPrefix') + compo.text;
  $('compoText').textContent = t('compoPrefix') + compo.text;
  $('tbCompo').title = `${compo.text}\n\n${t('compoOrderTitle')}\n${dict().compositionRules.join('\n')}`;
}

/* ---------------- Run (Web Worker jobs) ---------------- */
function setRunUI(running) {
  const disabled = running || !S.workerReady;
  $('tbRun').disabled = disabled;
  $('btnRun').disabled = disabled;
  $('tbCancel').classList.toggle('hidden', !running);
}

function startRun() {
  if (!S.workerReady) { toast(t('toastWeightsLoading')); return; }
  if (S.running) { toast(t('toastAlreadyRunning')); return; }
  clearTimeout(scenTimer); requestScenario(false);
  if (!S.scen) { $('tbProg').textContent = ''; toast(t('toastInvalidScen')); return; }
  const n = Number($('tbN').value);
  const rawKeys = selectedMethodsRaw();
  const keys = n > 1 ? rawKeys.filter((k) => k !== 'rprior') : rawKeys;
  if (n > 1 && rawKeys.includes('rprior')) toast(t('toastRpriorMcSkipped'));
  if (!keys.length) { $('tbProg').textContent = ''; toast(t('toastNoMethods')); return; }
  if (keys.includes('rprior') && S.scen.T > MAX_T_SLOW) {
    toast(t('toastRpriorTooLong', { T: S.scen.T, max: MAX_T_SLOW }));
    return;
  }
  const influenceCap = $('guardCap').checked ? 100.0 : null;

  S.jobId += 1;
  S.activeJobId = S.jobId;
  S.running = true;
  setRunUI(true);
  S.results = {}; S.mc = null; S.paretoZoom = null; S.paretoLegendSig = undefined; S.resDigest = S.scen.digest;
  renderTable(); renderStats();
  S.progState = { kind: 'starting', n };
  renderRunStatus();

  S.worker.postMessage({
    type: 'run',
    jobId: S.activeJobId,
    spec: S.scen.spec,
    methods: keys,
    n,
    influenceCap,
  });
}

function cancelRun() {
  if (S.activeJobId !== null && S.worker) {
    S.worker.postMessage({ type: 'cancel', jobId: S.activeJobId });
    S.progState = { kind: 'canceling' };
    renderRunStatus();
  }
}

/* ---------------- Canvas: coordinates and rendering ---------------- */
function cssSize(c) { return [c.clientWidth, c.clientHeight]; }
function prep(c) {
  const dpr = window.devicePixelRatio || 1; const [w, h] = cssSize(c);
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); return [ctx, w, h];
}
function w2s(x, y) { const [w, h] = cssSize($('world')); return [(x - S.view.cx) * S.view.scale + w / 2, h / 2 - (y - S.view.cy) * S.view.scale]; }
function s2w(sx, sy) { const [w, h] = cssSize($('world')); return [(sx - w / 2) / S.view.scale + S.view.cx, (h / 2 - sy) / S.view.scale + S.view.cy]; }
function niceStep(raw) { const p = 10 ** Math.floor(Math.log10(raw)); const f = raw / p; return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p; }

function fitView() {
  const pts = [];
  if (S.scen) { S.scen.truth.forEach((x) => pts.push(x)); if (S.scen.base) S.scen.base.forEach((x) => pts.push(x)); }
  if (S.spec.mode === 'drawn') S.spec.waypoints.forEach((x) => pts.push(x));
  if (!pts.length) return;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of pts) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
  const [w, h] = cssSize($('world'));
  S.view.scale = Math.min((w - 60) / ((x1 - x0) || 100), (h - 60) / ((y1 - y0) || 100));
  S.view.cx = (x0 + x1) / 2; S.view.cy = (y0 + y1) / 2;
}

function drawGrid(ctx, w, h) {
  const step = niceStep(90 / S.view.scale);
  const [wx0, wy1] = s2w(0, 0); const [wx1, wy0] = s2w(w, h);
  const lab = (v) => (step >= 1000 ? `${(v / 1000).toFixed(0)} km` : `${Math.round(v)} m`);
  ctx.lineWidth = 1; ctx.font = '11px sans-serif'; ctx.fillStyle = '#868e96';
  for (let x = Math.ceil(wx0 / step) * step; x <= wx1; x += step) {
    const [sx] = w2s(x, 0); ctx.strokeStyle = Math.abs(x) < 1e-9 ? '#adb5bd' : '#eef0f2';
    ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, h); ctx.stroke(); ctx.fillText(lab(x), sx + 3, h - 4);
  }
  for (let y = Math.ceil(wy0 / step) * step; y <= wy1; y += step) {
    const [, sy] = w2s(0, y); ctx.strokeStyle = Math.abs(y) < 1e-9 ? '#adb5bd' : '#eef0f2';
    ctx.beginPath(); ctx.moveTo(0, sy); ctx.lineTo(w, sy); ctx.stroke(); ctx.fillText(lab(y), 3, sy - 3);
  }
  const [ox, oy] = w2s(0, 0);
  ctx.strokeStyle = '#495057'; ctx.beginPath(); ctx.moveTo(ox - 6, oy); ctx.lineTo(ox + 6, oy); ctx.moveTo(ox, oy - 6); ctx.lineTo(ox, oy + 6); ctx.stroke();
  ctx.fillStyle = '#495057'; ctx.fillText(t('canvasOrigin'), ox + 5, oy + 13);
}

function crPreview(points, nPer = 24) {
  const pts = []; for (const p of points) if (!pts.length || Math.hypot(p[0] - pts[pts.length - 1][0], p[1] - pts[pts.length - 1][1]) > 1e-6) pts.push(p);
  if (pts.length < 2) return pts;
  const n = pts.length;
  const ext = [[2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1]], ...pts, [2 * pts[n - 1][0] - pts[n - 2][0], 2 * pts[n - 1][1] - pts[n - 2][1]]];
  const out = []; const lerp = (a, b, ta, tb, tau) => [((tb - tau) * a[0] + (tau - ta) * b[0]) / (tb - ta), ((tb - tau) * a[1] + (tau - ta) * b[1]) / (tb - ta)];
  for (let i = 1; i < ext.length - 2; i++) {
    const P = [ext[i - 1], ext[i], ext[i + 1], ext[i + 2]]; const tau = [0];
    for (let j = 0; j < 3; j++) tau.push(tau[j] + Math.max(Math.hypot(P[j + 1][0] - P[j][0], P[j + 1][1] - P[j][1]), 1e-12) ** 0.5);
    for (let s = 0; s <= nPer; s++) {
      const tt = tau[1] + (tau[2] - tau[1]) * s / nPer;
      const A1 = lerp(P[0], P[1], tau[0], tau[1], tt), A2 = lerp(P[1], P[2], tau[1], tau[2], tt), A3 = lerp(P[2], P[3], tau[2], tau[3], tt);
      out.push(lerp(lerp(A1, A2, tau[0], tau[2], tt), lerp(A2, A3, tau[1], tau[3], tt), tau[1], tau[2], tt));
    }
  }
  return out;
}

function polyline(ctx, pts, color, width, dash) {
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath();
  let pen = false;
  for (const p of pts) {
    if (!p || p[0] === null || p[1] === null || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) { pen = false; continue; }
    const [sx, sy] = w2s(p[0], p[1]);
    if (!pen) { ctx.moveTo(sx, sy); pen = true; } else ctx.lineTo(sx, sy);
  }
  ctx.stroke(); ctx.setLineDash([]);
}

function ellipse(ctx, cx, cy, P, color) {
  const [a, b, c] = P; if ([a, b, c].some((v) => v === null || !Number.isFinite(v))) return;
  const m = (a + c) / 2, d = Math.sqrt(((a - c) / 2) ** 2 + b * b);
  const l1 = Math.max(m + d, 0), l2 = Math.max(m - d, 0); const th = 0.5 * Math.atan2(2 * b, a - c);
  const [sx, sy] = w2s(cx, cy);
  ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
  ctx.ellipse(sx, sy, Math.sqrt(CHI2_95 * l1) * S.view.scale, Math.sqrt(CHI2_95 * l2) * S.view.scale, -th, 0, 2 * Math.PI); ctx.stroke();
}

function triangle(ctx, sx, sy, color, size = 7) {
  ctx.fillStyle = color; ctx.strokeStyle = '#1f2328'; ctx.lineWidth = 1; ctx.beginPath();
  ctx.moveTo(sx, sy - size); ctx.lineTo(sx - size * 0.8, sy + size * 0.6); ctx.lineTo(sx + size * 0.8, sy + size * 0.6); ctx.closePath(); ctx.fill(); ctx.stroke();
}

function diamond(ctx, sx, sy, color, size = 6) {
  ctx.fillStyle = color; ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2; ctx.beginPath();
  ctx.moveTo(sx, sy - size); ctx.lineTo(sx + size, sy); ctx.lineTo(sx, sy + size); ctx.lineTo(sx - size, sy); ctx.closePath(); ctx.fill(); ctx.stroke();
}

function visibleMethods() { return Object.keys(S.results).filter((k) => S.results[k].ok && S.show[k] !== false); }

function drawWorld() {
  const [ctx, w, h] = prep($('world'));
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h); drawGrid(ctx, w, h);
  const sc = S.scen; const drawn = S.spec.mode === 'drawn';
  if (drawn && $('showBase').checked) polyline(ctx, S.drag || !sc || !sc.base ? crPreview(S.spec.waypoints) : sc.base, '#ced4da', 3, [8, 6]);
  const fl = Math.max(0, (S.flashUntil - performance.now()) / 900);
  if (sc && fl > 0) { ctx.globalAlpha = 0.55 * fl; polyline(ctx, sc.truth, '#fab005', 9); ctx.globalAlpha = 1; }
  if (sc && $('showZ').checked) {
    for (let k = 0; k < sc.T; k++) {
      const [sx, sy] = w2s(sc.z[k][0], sc.z[k][1]);
      if (sx < -10 || sy < -10 || sx > w + 10 || sy > h + 10) continue;
      const col = S.lab.ghost.has(k) ? EV.ghost : S.lab.bias.has(k) ? EV.bias : S.lab.outlier.has(k) ? EV.outlier : '#adb5bd';
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(sx, sy, col === '#adb5bd' ? 1.8 + 1.5 * fl : 2.8 + 1.5 * fl, 0, 2 * Math.PI); ctx.fill();
      if (S.lab.manual_outlier.has(k)) { ctx.strokeStyle = EV.outlier; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(sx, sy, 7, 0, 2 * Math.PI); ctx.stroke(); }
    }
  }
  if (sc && $('showTruth').checked) polyline(ctx, sc.truth, '#111', 2);
  for (const k of visibleMethods()) polyline(ctx, S.results[k].x, COLORS[k] || '#000', methodInfo(k).group === 'ours' ? 2.2 : 1.4, DASH[k]);
  if (sc) {
    for (const k of S.lab.manual_shock) { const [sx, sy] = w2s(sc.truth[k][0], sc.truth[k][1]); triangle(ctx, sx, sy, EV.proc, 8); }
    for (const f of sc.faults) { const [sx, sy] = w2s(sc.truth[f.t][0], sc.truth[f.t][1]); diamond(ctx, sx, sy, EV.fault, 7); ctx.fillStyle = '#000'; ctx.font = '11px sans-serif'; ctx.fillText(t('canvasFaultTag'), sx + 8, sy - 6); }
    const st = clamp(S.step, 0, sc.T - 1);
    if ($('showEll').checked) for (const k of visibleMethods()) { const r = S.results[k]; const x = r.x[st]; if (x[0] !== null) ellipse(ctx, x[0], x[1], r.Ppos[st], COLORS[k] || '#000'); }
    for (const k of visibleMethods()) { const x = S.results[k].x[st]; if (x[0] === null) continue; const [sx, sy] = w2s(x[0], x[1]); ctx.fillStyle = COLORS[k] || '#000'; ctx.beginPath(); ctx.arc(sx, sy, 4, 0, 2 * Math.PI); ctx.fill(); }
    const [tx, ty] = w2s(sc.truth[st][0], sc.truth[st][1]);
    ctx.strokeStyle = '#111'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(tx, ty, 6, 0, 2 * Math.PI); ctx.stroke();
    const [zx, zy] = w2s(sc.z[st][0], sc.z[st][1]);
    ctx.strokeStyle = S.lab.outlier.has(st) || S.lab.ghost.has(st) ? EV.outlier : '#495057'; ctx.lineWidth = 1.5; ctx.strokeRect(zx - 4, zy - 4, 8, 8);
    const [x0x, x0y] = w2s(sc.x0[0], sc.x0[1]);
    ctx.fillStyle = '#111'; ctx.font = '12px sans-serif'; ctx.fillText(t('canvasStart'), x0x + 6, x0y - 6);
  }
  if (drawn) S.spec.waypoints.forEach((p, i) => {
    const [sx, sy] = w2s(p[0], p[1]);
    ctx.fillStyle = '#fff'; ctx.strokeStyle = '#1f2328'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(sx, sy, 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#1f2328'; ctx.font = '10px sans-serif'; ctx.fillText(String(i + 1), sx + 8, sy + 4);
  });
}

function renderLegend() {
  const box = $('legend');
  const dot = (c) => `<span class="sw" style="background:${c};height:6px;width:6px;border-radius:3px"></span>`;
  box.innerHTML = [
    `<span><span class="sw" style="background:#111"></span> ${esc(t('legendTruth'))}</span>`,
    `<span><span class="sw" style="background:#ced4da"></span> ${esc(t('legendBase'))}</span>`,
    `<span>${dot('#adb5bd')} ${esc(t('legendZ'))}</span>`,
    `<span>${dot(EV.outlier)} ${esc(t('legendOutlier'))}</span>`,
    `<span>${dot(EV.ghost)} ${esc(t('legendGhost'))}</span>`,
    `<span>${dot(EV.bias)} ${esc(t('legendBias'))}</span>`,
    `<span>${esc(t('legendFault'))}</span>`,
  ].join('');
  for (const k of Object.keys(S.results).filter((x) => S.results[x].ok)) {
    const lab = document.createElement('label');
    lab.innerHTML = `<input type="checkbox" ${S.show[k] !== false ? 'checked' : ''}><span class="sw" style="background:${COLORS[k]}"></span>${esc(methodInfo(k).label)}`;
    lab.querySelector('input').addEventListener('change', (e) => { S.show[k] = e.target.checked; drawAll(); renderStats(); });
    box.appendChild(lab);
  }
}

/* ---------------- Canvas interaction ---------------- */
function hitWaypoint(sx, sy) {
  if (S.spec.mode !== 'drawn') return -1;
  for (let i = S.spec.waypoints.length - 1; i >= 0; i--) {
    const [px, py] = w2s(...S.spec.waypoints[i]);
    if (Math.hypot(px - sx, py - sy) <= 9) return i;
  }
  return -1;
}
function nearestStep(sx, sy, maxPx = 25) {
  if (!S.scen) return -1; let best = -1, bd = maxPx;
  S.scen.truth.forEach((p, k) => {
    const [px, py] = w2s(p[0], p[1]); const d = Math.hypot(px - sx, py - sy);
    if (d < bd) { bd = d; best = k; }
  });
  return best;
}
function bindCanvas() {
  const c = $('world');
  const pos = (e) => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  c.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const [sx, sy] = pos(e); c.setPointerCapture(e.pointerId);
    const i = S.inject === 'none' ? hitWaypoint(sx, sy) : -1;
    S.drag = i >= 0 ? { kind: 'wp', i, sx, sy, moved: false } : { kind: 'pan', sx, sy, cx: S.view.cx, cy: S.view.cy, moved: false };
  });
  c.addEventListener('pointermove', (e) => {
    if (!S.drag) return;
    const [sx, sy] = pos(e); const d = S.drag;
    if (Math.hypot(sx - d.sx, sy - d.sy) > 3) d.moved = true;
    if (!d.moved) return;
    if (d.kind === 'wp') S.spec.waypoints[d.i] = s2w(sx, sy);
    else { S.view.cx = d.cx - (sx - d.sx) / S.view.scale; S.view.cy = d.cy + (sy - d.sy) / S.view.scale; }
    drawWorld();
  });
  c.addEventListener('pointerup', (e) => {
    const d = S.drag; S.drag = null; if (!d) return;
    const [sx, sy] = pos(e);
    if (d.kind === 'wp' && d.moved) { requestScenario(false); return; }
    if (d.moved) { drawWorld(); return; }
    if (S.inject === 'outlier' || S.inject === 'shock') {
      const k = nearestStep(sx, sy);
      if (k >= 0) addInjection(S.inject, k); else toast(t('toastClickNearTrack'));
    } else if (S.inject === 'bias') toast(t('toastDragBiasTimeline'));
    else if (S.spec.mode === 'drawn') { S.spec.waypoints.push(s2w(sx, sy)); requestScenario(false); }
    else { const k = nearestStep(sx, sy); if (k >= 0) setStep(k); }
  });
  c.addEventListener('contextmenu', (e) => {
    e.preventDefault(); const i = hitWaypoint(...pos(e));
    if (i >= 0) { S.spec.waypoints.splice(i, 1); requestScenario(false); }
  });
  c.addEventListener('wheel', (e) => {
    e.preventDefault(); const [sx, sy] = pos(e); const [wx, wy] = s2w(sx, sy);
    S.view.scale = clamp(S.view.scale * Math.exp(-e.deltaY * 0.0015), 1e-4, 50);
    const [nx, ny] = s2w(sx, sy); S.view.cx += wx - nx; S.view.cy += wy - ny; drawWorld();
  }, { passive: false });
}

/* ---------------- Timeline ---------------- */
const TL0 = 44;
function tlX(k, w) { const T = S.scen ? S.scen.T : 1; return TL0 + (w - TL0 - 8) * (k + 0.5) / T; }
function tlK(sx, w) { const T = S.scen ? S.scen.T : 1; return clamp(Math.floor((sx - TL0) / (w - TL0 - 8) * T), 0, T - 1); }

function drawTimeline() {
  const [ctx, w, h] = prep($('timeline'));
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h);
  if (!S.scen) { ctx.fillStyle = '#868e96'; ctx.font = '12px sans-serif'; ctx.fillText(t('tlNoScen'), 10, 20); return; }
  const T = S.scen.T; const bw = Math.max(1, (w - TL0 - 8) / T);
  ctx.fillStyle = '#f8f9fa'; ctx.fillRect(TL0, 14, w - TL0 - 8, 18); ctx.fillRect(TL0, 36, w - TL0 - 8, 18);
  ctx.fillStyle = '#495057'; ctx.font = '11px sans-serif'; ctx.fillText(t('tlMeas'), 6, 27); ctx.fillText(t('tlProc'), 6, 49);
  const band = (set, color) => { ctx.fillStyle = color; for (const k of set) ctx.fillRect(tlX(k, w) - bw / 2, 14, bw, 18); };
  ctx.globalAlpha = 0.45; band(S.lab.bias, EV.bias); band(S.lab.ghost, EV.ghost); ctx.globalAlpha = 1;
  const tick = (set, color, y) => {
    ctx.strokeStyle = color; ctx.lineWidth = Math.max(1, Math.min(2, bw));
    for (const k of set) { const x = tlX(k, w); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + 18); ctx.stroke(); }
  };
  tick(S.lab.outlier, EV.outlier, 14); tick(S.lab.proc, EV.proc, 36);
  for (const k of S.lab.manual_outlier) triangle(ctx, tlX(k, w), 9, EV.outlier, 5);
  for (const k of S.lab.manual_shock) triangle(ctx, tlX(k, w), 58, EV.proc, 5);
  for (const f of S.scen.faults) {
    const x = tlX(f.t, w); ctx.strokeStyle = EV.fault; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, 10); ctx.lineTo(x, 58); ctx.stroke(); diamond(ctx, x, 8, EV.fault, 5);
  }
  if (S.tdrag) {
    const a = Math.min(S.tdrag.k0, S.tdrag.k1), b = Math.max(S.tdrag.k0, S.tdrag.k1);
    ctx.fillStyle = 'rgba(253,126,20,.35)'; ctx.fillRect(tlX(a, w) - bw / 2, 12, tlX(b, w) - tlX(a, w) + bw, 44);
  }
  ctx.fillStyle = '#868e96'; ctx.font = '10px sans-serif';
  const st = niceStep(T / 10);
  for (let tt = 0; tt <= T; tt += st) { const x = tlX(tt - 1, w) + bw / 2; ctx.fillText(`${tt}`, x - 6, h - 3); ctx.fillRect(x, h - 14, 1, 4); }
  const x = tlX(S.step, w); ctx.strokeStyle = '#1f2328'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, h - 12); ctx.stroke();
}

function bindTimeline() {
  const c = $('timeline');
  const sx = (e) => e.clientX - c.getBoundingClientRect().left;
  c.addEventListener('pointerdown', (e) => {
    if (!S.scen) return; c.setPointerCapture(e.pointerId); const k = tlK(sx(e), c.clientWidth);
    if (S.inject === 'bias') { S.tdrag = { k0: k, k1: k }; drawTimeline(); }
    else if (S.inject === 'outlier' || S.inject === 'shock') addInjection(S.inject, k);
    else { S.scrub = true; setStep(k); }
  });
  c.addEventListener('pointermove', (e) => {
    if (!S.scen) return; const k = tlK(sx(e), c.clientWidth);
    if (S.tdrag) { S.tdrag.k1 = k; drawTimeline(); } else if (S.scrub) setStep(k);
  });
  c.addEventListener('pointerup', () => {
    if (S.tdrag) { const d = S.tdrag; S.tdrag = null; addInjection('bias', d.k0, d.k1); }
    S.scrub = false;
  });
}

function setStep(k) {
  if (!S.scen) return; S.step = clamp(Math.round(k), 0, S.scen.T - 1);
  $('slider').value = S.step;
  const st = S.step; let txt = t('stepLabel', { k: st, t: (st + 1) * S.scen.Ts });
  const ev = [];
  if (S.lab.outlier.has(st)) ev.push(t('stepEvOutlier'));
  if (S.lab.ghost.has(st)) ev.push(t('stepEvGhost'));
  if (S.lab.bias.has(st)) ev.push(t('stepEvBias'));
  if (S.lab.proc.has(st)) ev.push(t('stepEvProc'));
  if (S.lab.fault.has(st)) ev.push(t('stepEvFault'));
  if (ev.length) txt += ' · ' + ev.join(dict().compoFmt.listSep);
  $('stepLabel').textContent = txt;
  drawWorld(); drawTimeline();
  for (const u of [S.timeChart, ...S.charts]) if (u) u.redraw(false, false);
}

function drawAll() { if (S.scen) setStep(S.step); else { drawWorld(); drawTimeline(); $('stepLabel').textContent = ''; } }

function resize() {
  const top = $('topbar').offsetHeight;
  document.documentElement.style.setProperty('--topbar', top + 'px');
  $('world').style.height = clamp(window.innerHeight - top - 140, 300, 640) + 'px';
  drawAll(); renderStats();
  const w = $('actionCharts').clientWidth || 800;
  for (const u of S.charts) u.setSize({ width: w, height: u.height });
}

/* ---------------- Results table and recovery table ---------------- */
function renderTable() {
  const box = $('resultsTable'); const keys = Object.keys(S.results);
  renderLegend();
  if (!keys.length) {
    box.innerHTML = `<p class="small">${esc(t('resultsEmpty'))}</p>`;
    $('resultsNote').textContent = ''; $('recoveryBox').innerHTML = ''; return;
  }
  const mc = S.mc && S.mc.n > 1 ? S.mc : null; const fault = S.scen && S.scen.faults.length;
  const ok = keys.filter((k) => S.results[k].ok && S.results[k].metrics.rmse !== null);
  const best = ok.length ? Math.min(...ok.map((k) => S.results[k].metrics.rmse)) : null;
  const cols = [t('colMethod'), t('colRmse'), t('colP95'), t('colMax'), t('colTail50'), t('colDiv')];
  if (fault) cols.push(t('colRecSingle'));
  cols.push(t('colMs'));
  if (mc) cols.push(t('colMcMed', { n: mc.n }), t('colMcDiv', { n: mc.n }));
  let html = '<table><tr>' + cols.map((c) => `<th>${esc(c)}</th>`).join('') + '</tr>';
  for (const g of ['ours', 'classic', 'slow']) {
    const ks = keys.filter((k) => methodInfo(k).group === g)
      .sort((a, b) => METHODS.findIndex((m) => m.id === a) - METHODS.findIndex((m) => m.id === b));
    if (!ks.length) continue;
    html += `<tr class="group"><td colspan="${cols.length}">${esc(groupName(g))}</td></tr>`;
    for (const k of ks) {
      const r = S.results[k];
      const mi = methodInfo(k);
      const lab = `<span title="${esc(mi.impl || '')}"><span class="sw" style="background:${COLORS[k]}"></span> ${esc(mi.label)}</span>`;
      if (!r.ok) { html += `<tr><td>${lab}</td><td colspan="${cols.length - 1}" class="l fail">${esc(t('failPrefix'))}${esc(r.error)}</td></tr>`; continue; }
      const m = r.metrics; const isBest = best !== null && m.rmse === best;
      let row = `<tr><td>${lab}</td><td>${isBest ? '<b>' + fmt(m.rmse) + '</b>' : fmt(m.rmse)}</td><td>${fmt(m.p95)}</td><td>${fmt(m.max)}</td><td>${fmt(m.tail50)}</td><td>${m.divergent ? `<span class="fail">${esc(t('yes'))}</span>` : esc(t('no'))}</td>`;
      if (fault) row += `<td>${r.recovery ? (r.recovery.recovered ? r.recovery.steps : `&gt;${r.recovery.W}`) : '—'}</td>`;
      row += `<td>${fmt(r.ms_per_step, 3)}</td>`;
      if (mc) {
        const s = mc.methods[k];
        row += s ? `<td>${fmt(s.rmse_median)} [${fmt(s.rmse_q1)}–${fmt(s.rmse_q3)}]</td><td>${s.n_divergent ? `<span class="fail">${s.n_divergent}/${s.n}</span>` : `0/${s.n}`}</td>` : '<td colspan="2" class="small">—</td>';
      }
      row += '</tr>';
      html += row;
    }
  }
  box.innerHTML = html + '</table>';
  $('resultsNote').textContent = t('resultsNote', {
    digest: S.resDigest,
    T: S.scen ? S.scen.T : '?',
    mcN: mc ? mc.n : null,
  });
  renderRecovery();
}

function renderRecovery() {
  const box = $('recoveryBox'); const mc = S.mc;
  if (!mc || mc.n <= 1 || mc.fault_t === null || mc.fault_t === undefined) { box.innerHTML = ''; return; }
  let html = `<h3 style="font-size:13px;margin:10px 0 4px">${esc(t('recHeader', {
    n: mc.n,
    t: mc.fault_t,
    multi: S.scen && S.scen.faults.length > 1,
  }))}</h3>`;
  html += `<table><tr><th>${esc(t('recColMethod'))}</th><th>${esc(t('recColUnrec'))}</th><th>${esc(t('recColMed'))}</th><th>${esc(t('recColP95'))}</th><th>${esc(t('recColPeak'))}</th><th>${esc(t('recColW'))}</th></tr>`;
  for (const [k, s] of Object.entries(mc.methods)) {
    const r = s.recovery; if (!r) continue;
    const gt = (v) => (v > r.W ? `&gt;${r.W}` : gnum(v));
    html += `<tr><td><span class="sw" style="background:${COLORS[k]}"></span> ${esc(methodInfo(k).label)}</td><td>${r.unrecovered ? `<span class="fail">${(100 * r.unrecovered_rate).toFixed(0)}%</span>` : '0%'} (${r.unrecovered}/${r.n})</td><td>${gt(r.median)}</td><td>${gt(r.p95)}</td><td>${fmt(r.peak_median, 0)}</td><td>${r.W}</td></tr>`;
  }
  box.innerHTML = html + '</table>';
}

/* ---------------- Statistical charts ---------------- */
function statKeys() {
  if (!S.mc) return [];
  return Object.keys(S.mc.methods)
    .filter((k) => S.show[k] !== false)
    .sort((a, b) => METHODS.findIndex((m) => m.id === a) - METHODS.findIndex((m) => m.id === b));
}
function niceTicks(lo, hi, log) {
  if (log) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) out.push(10 ** e);
    return out.filter((v) => v >= lo / 1.0001 && v <= hi * 1.0001);
  }
  const st = niceStep((hi - lo) / 5); const out = [];
  for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) out.push(+v.toPrecision(6));
  return out;
}
function tickLabel(v) { return v >= 1e4 || (v < 1e-2 && v > 0) ? v.toExponential(0) : String(+v.toPrecision(3)); }

function drawBox() {
  const c = $('boxChart'); const [ctx, w, h] = prep(c); ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h);
  const keys = statKeys().filter((k) => S.mc.methods[k].box.n_finite > 0);
  const n = S.mc ? S.mc.n : 0;
  $('boxTitle').innerHTML = n > 1 ? t('boxTitleMc', { n }) : (n === 1 ? t('boxTitleSingle') : esc(t('boxTitleDefault')));
  if (!keys.length) { ctx.fillStyle = '#868e96'; ctx.font = '13px sans-serif'; ctx.fillText(t('statsEmpty'), 12, 24); return; }
  const log = $('logStats').checked; const L = 56, R = 10, Tp = 34;
  const tilt = (w - L - R) / keys.length < 78; const B = tilt ? 78 : 52;
  let lo = Infinity, hi = -Infinity;
  for (const k of keys) {
    const b = S.mc.methods[k].box;
    lo = Math.min(lo, b.p5, ...(b.outliers.length ? b.outliers : [b.p5]));
    hi = Math.max(hi, b.p95, ...(b.outliers.length ? b.outliers : [b.p95]));
  }
  const capped = hi > YCAP; hi = Math.min(hi, YCAP);
  if (log) { lo = Math.max(lo, 1e-3) / 1.3; hi = hi * 1.3; } else { const pad = (hi - lo) * 0.08 || 1; lo = Math.max(0, lo - pad); hi += pad; }
  const y = (v0) => {
    const v = Math.min(v0, hi);
    const a = log ? (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)) : (v - lo) / (hi - lo);
    return h - B - a * (h - B - Tp);
  };
  if (capped) { ctx.fillStyle = '#c92a2a'; ctx.font = '10px sans-serif'; ctx.textAlign = 'right'; ctx.fillText(t('boxCapped', { km: YCAP / 1000 }), w - R, 11); ctx.textAlign = 'left'; }
  ctx.strokeStyle = '#dee2e6'; ctx.fillStyle = '#495057'; ctx.font = '11px sans-serif'; ctx.lineWidth = 1;
  for (const tk of niceTicks(lo, hi, log)) { const yy = y(tk); ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(w - R, yy); ctx.stroke(); ctx.textAlign = 'right'; ctx.fillText(tickLabel(tk), L - 4, yy + 4); ctx.textAlign = 'left'; }
  ctx.save(); ctx.translate(12, (h - B + Tp) / 2 + 40); ctx.rotate(-Math.PI / 2); ctx.fillText(n > 1 ? t('boxYMc') : t('boxYSingle'), 0, 0); ctx.restore();
  const slot = (w - L - R) / keys.length; const bwid = Math.min(46, slot * 0.55);
  keys.forEach((k, i) => {
    const s = S.mc.methods[k]; const b = s.box; const cx = L + slot * (i + 0.5); const g = GROUP_FILL[methodInfo(k).group] || GROUP_FILL.classic;
    ctx.strokeStyle = g[1]; ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(cx, y(b.p95)); ctx.lineTo(cx, y(b.q3)); ctx.moveTo(cx, y(b.q1)); ctx.lineTo(cx, y(b.p5));
    ctx.moveTo(cx - bwid / 4, y(b.p95)); ctx.lineTo(cx + bwid / 4, y(b.p95)); ctx.moveTo(cx - bwid / 4, y(b.p5)); ctx.lineTo(cx + bwid / 4, y(b.p5)); ctx.stroke();
    ctx.fillStyle = g[0]; ctx.fillRect(cx - bwid / 2, y(b.q3), bwid, y(b.q1) - y(b.q3)); ctx.strokeRect(cx - bwid / 2, y(b.q3), bwid, y(b.q1) - y(b.q3));
    ctx.strokeStyle = COLORS[k] || '#000'; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(cx - bwid / 2, y(b.med)); ctx.lineTo(cx + bwid / 2, y(b.med)); ctx.stroke();
    ctx.fillStyle = g[1];
    for (const o of b.outliers) {
      if (o <= 0 && log) continue; const ox = cx + ((o * 7919) % 1 - 0.5) * bwid * 0.6;
      if (o > hi) { ctx.fillStyle = '#c92a2a'; ctx.fillText('▲', ox - 4, Tp + 2); ctx.fillStyle = g[1]; continue; }
      ctx.beginPath(); ctx.arc(ox, y(o), 1.8, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
    const nd = s.n_divergent; ctx.fillStyle = nd ? '#c92a2a' : '#868e96';
    ctx.fillText(n > 1 ? `${nd}/${s.n}` : (nd ? t('boxDiv') : '—'), cx, Tp - 8);
    ctx.fillStyle = '#212529';
    const lbl = methodInfo(k).label;
    if (tilt) { ctx.save(); ctx.translate(cx + 4, h - B + 12); ctx.rotate(-0.6); ctx.textAlign = 'right'; ctx.fillText(lbl, 0, 0); ctx.restore(); }
    else lbl.replace(' ', '\n').split('\n').forEach((line, j) => ctx.fillText(line, cx, h - B + 16 + j * 13));
    ctx.textAlign = 'left';
  });
}

/* ---------------- Accuracy vs. runtime (Pareto) ---------------- */
const PARETO = { margin: 0.2, minSpan: 0.3, ref: ['kf', 'rprior'], pad: { L: 60, R: 14, T: 12, B: 40 }, r: 5, th: 13, font: '11px sans-serif' };
const DIRS = [[1, 0], [-1, 0], [0, -1], [0, 1], [1, -1], [1, 1], [-1, -1], [-1, 1]];
let measureCtx = null;
function textWidth(txt, font = PARETO.font) {
  if (!measureCtx) measureCtx = document.createElement('canvas').getContext('2d');
  measureCtx.font = font; return measureCtx.measureText(txt).width;
}
function shortLabel(k) { return methodInfo(k).label.replace(/^PolicyKF\s+/, ''); }
function shapeOf(k) {
  if (k === 'kf') return 'diamond';
  const kind = methodInfo(k).kind;
  return kind === 'policykf' ? 'circle' : kind === 'baseline' ? 'square' : 'triangle';
}
function shapeLegendEntries() {
  return [
    ['circle', t('paretoShapeOurs')],
    ['square', t('paretoShapeBaseline')],
    ['triangle', t('paretoShapeBayes')],
    ['diamond', t('paretoShapeKf')],
  ];
}
function fmtMs(v) { return !(v < Infinity) ? '∞' : String(+v.toPrecision(v < 0.01 ? 2 : 3)); }
function fmtM(v) { return v === null || v === undefined ? '—' : !(v < Infinity) ? '∞' : v >= 1e4 ? v.toExponential(2).replace('e+', 'e') : String(+v.toPrecision(4)); }
function logRange(vals, margin = PARETO.margin, minSpan = PARETO.minSpan) {
  const lv = vals.filter((v) => v > 0 && v < Infinity).map((v) => Math.log10(v));
  if (!lv.length) return null;
  let lo = Math.min(...lv), hi = Math.max(...lv);
  if (hi - lo < minSpan) { const c = (lo + hi) / 2; lo = c - minSpan / 2; hi = c + minSpan / 2; }
  const pad = margin * (hi - lo);
  return [10 ** (lo - pad), 10 ** (hi + pad)];
}
function paretoXRange(pts) {
  const core = pts.filter((p) => !PARETO.ref.includes(p.k));
  return logRange((core.length ? core : pts).map((p) => p.x));
}
function paretoYRange(pts, logY) {
  const vals = [];
  for (const p of pts) for (const v of [p.y, p.lo, p.hi]) if (v > 0 && v <= YCAP) vals.push(v);
  if (!vals.length) return { range: [1, YCAP], log: true };
  const lo = Math.min(...vals), hi = Math.max(...vals);
  if (logY && hi / lo > 8) return { range: logRange(vals), log: true };
  const pad = (hi - lo) * 0.15 || Math.max(1, hi * 0.1);
  return { range: [Math.max(0, lo - pad), hi + pad], log: false };
}
function boxesOverlap(a, b, gap = 1) { return a.x < b.x + b.w + gap && b.x < a.x + a.w + gap && a.y < b.y + b.h + gap && b.y < a.y + a.h + gap; }
function segHitsBox(x0, y0, x1, y1, b, pad = 0) {
  const dx = x1 - x0, dy = y1 - y0; let t0 = 0, t1 = 1;
  for (const [pp, q] of [[-dx, x0 - (b.x - pad)], [dx, b.x + b.w + pad - x0], [-dy, y0 - (b.y - pad)], [dy, b.y + b.h + pad - y0]]) {
    if (pp === 0) { if (q < 0) return false; continue; }
    const u = q / pp;
    if (pp < 0) { if (u > t1) return false; if (u > t0) t0 = u; } else { if (u < t0) return false; if (u < t1) t1 = u; }
  }
  return t0 <= t1;
}
function placeAt(cx, cy, ux, uy, d, tw, th) {
  const n = Math.hypot(ux, uy) || 1; const ax = cx + (ux / n) * d, ay = cy + (uy / n) * d;
  return { x: ux > 0 ? ax : ux < 0 ? ax - tw : ax - tw / 2, y: uy > 0 ? ay : uy < 0 ? ay - th : ay - th / 2, w: tw, h: th, ax, ay };
}
function paretoLayout(pts, opt) {
  const P = PARETO.pad; const measure = opt.measure || textWidth; const r = PARETO.r, th = PARETO.th;
  const plot = { x0: P.L, x1: opt.w - P.R, y0: P.T, y1: opt.h - P.B };
  const autoX = paretoXRange(pts), autoY = paretoYRange(pts, opt.logY), logY = autoY.log;
  const z = opt.zoom || {};
  const xr = z.x && z.x[0] > 0 && z.x[1] > z.x[0] ? z.x : autoX;
  const yr = z.y && z.y[1] > z.y[0] && (!logY || z.y[0] > 0) ? z.y : autoY.range;
  const L10 = Math.log10;
  const X = (v) => plot.x0 + ((L10(v) - L10(xr[0])) / (L10(xr[1]) - L10(xr[0]))) * (plot.x1 - plot.x0);
  const Y = (v) => plot.y1 - (logY ? (L10(v) - L10(yr[0])) / (L10(yr[1]) - L10(yr[0])) : (v - yr[0]) / (yr[1] - yr[0])) * (plot.y1 - plot.y0);
  const xInv = (sx) => 10 ** (L10(xr[0]) + ((sx - plot.x0) / (plot.x1 - plot.x0)) * (L10(xr[1]) - L10(xr[0])));
  const yInv = (sy) => { const a = (plot.y1 - sy) / (plot.y1 - plot.y0); return logY ? 10 ** (L10(yr[0]) + a * (L10(yr[1]) - L10(yr[0]))) : yr[0] + a * (yr[1] - yr[0]); };
  const clampY = (v) => (!(v <= yr[1]) ? plot.y0 : v < yr[0] ? plot.y1 : Y(v));
  const front = []; let best = Infinity;
  for (const p of pts.filter((q) => q.y < Infinity).sort((a, b) => a.x - b.x || a.y - b.y)) if (p.y < best) { front.push(p.k); best = p.y; }
  const points = pts.map((p) => {
    const ox = p.x < xr[0] ? 'left' : p.x > xr[1] ? 'right' : null;
    const oy = !(p.y <= yr[1]) ? 'top' : p.y < yr[0] ? 'bottom' : null;
    const sx = ox === 'left' ? plot.x0 : ox === 'right' ? plot.x1 : X(p.x);
    const sy = oy === 'top' ? plot.y0 : oy === 'bottom' ? plot.y1 : Y(p.y);
    const hb = r + (front.includes(p.k) ? 4.5 : 2);
    const q = { ...p, sx, sy, ox, oy, out: !!(ox || oy), box: { x: sx - hb, y: sy - hb, w: 2 * hb, h: 2 * hb } };
    if (p.lo !== null && p.lo !== undefined && p.hi !== null && p.hi !== undefined) {
      q.bar = { top: clampY(p.hi), bottom: clampY(p.lo), up: !(p.hi <= yr[1]), down: p.lo < yr[0] };
    }
    return q;
  });
  const obstacles = points.map((p) => p.box);
  const byK = Object.fromEntries(points.map((p) => [p.k, p])); const lines = [];
  for (const p of points) if (p.bar) lines.push([p.sx, p.bar.top, p.sx, p.bar.bottom]);
  for (let i = 1; i < front.length; i++) { const a = byK[front[i - 1]], b = byK[front[i]]; lines.push([a.sx, a.sy, b.sx, b.sy]); }
  const inside = (b) => b.x >= plot.x0 + 1 && b.x + b.w <= plot.x1 - 1 && b.y >= plot.y0 + 1 && b.y + b.h <= plot.y1 - 1;
  const free = (b) => inside(b) && !obstacles.some((o) => boxesOverlap(b, o)) && !lines.some((l) => segHitsBox(...l, b, 1));
  const notes = [], labels = [], omitted = [];
  for (const p of points.filter((q) => q.out)) {
    const vals = [p.ox ? `${fmtMs(p.x)} ms` : '', p.oy ? `${fmtM(p.y)} m` : ''].filter(Boolean).join(', ');
    const pre = (p.ox === 'left' ? '← ' : '') + (p.oy === 'top' ? '↑ ' : p.oy === 'bottom' ? '↓ ' : '');
    const text = `${pre}${p.label} ${vals}${p.ox === 'right' ? ' →' : ''}`;
    const tw = measure(text);
    const ux = p.ox === 'left' ? 1 : p.ox === 'right' ? -1 : 0, uy = p.oy === 'top' ? 1 : p.oy === 'bottom' ? -1 : 0;
    const d = (p.box.w / 2 + 2) * (ux && uy ? Math.SQRT2 : 1);
    const cands = [];
    for (const s of [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8]) {
      const dx = ux === 0 ? s * (tw / 2 + 8) : 0, dy = ux !== 0 ? s * (th + 3) : 0;
      cands.push(placeAt(p.sx + dx, p.sy + dy, ux, uy, d, tw, th));
    }
    let i = cands.findIndex(free); const forced = i < 0;
    if (forced) { i = 0; cands[0].x = clamp(cands[0].x, plot.x0 + 1, plot.x1 - 1 - tw); cands[0].y = clamp(cands[0].y, plot.y0 + 1, plot.y1 - 1 - th); }
    const c = cands[i]; const box = { x: c.x, y: c.y, w: tw, h: th };
    const n = Math.hypot(ux, uy) || 1;
    const leader = i > 0 ? [p.sx + (ux / n) * (r + 1), p.sy + (uy / n) * (r + 1), c.ax, c.ay] : null;
    notes.push({ k: p.k, text, box, forced, leader }); obstacles.push(box);
  }
  const rank = (p) => (p.shape === 'circle' ? 0 : front.includes(p.k) ? 1 : 2);
  for (const p of points.filter((q) => !q.out).sort((a, b) => rank(a) - rank(b) || a.y - b.y)) {
    const tw = measure(p.label); const hb = p.box.w / 2; let got = null;
    for (const [level, extra] of [[0, 0], [1, 10], [2, 22], [3, 36]]) {
      for (const [ux, uy] of DIRS) {
        const d = (hb + 2 + extra) * (ux && uy ? Math.SQRT2 : 1);
        const c = placeAt(p.sx, p.sy, ux, uy, d, tw, th);
        if (!free(c)) continue;
        let leader = null;
        if (level > 0) {
          const n = Math.hypot(ux, uy); leader = [p.sx + (ux / n) * (r + 1), p.sy + (uy / n) * (r + 1), c.ax, c.ay];
          if (obstacles.some((o) => o !== p.box && segHitsBox(...leader, o))) continue;
        }
        got = { k: p.k, text: p.label, box: { x: c.x, y: c.y, w: tw, h: th }, leader };
        break;
      }
      if (got) break;
    }
    if (got) { labels.push(got); obstacles.push(got.box); } else omitted.push(p.k);
  }
  return { plot, xr, yr, logY, X, Y, xInv, yInv, points, front, lines, labels, notes, omitted, autoX, autoY: autoY.range };
}
function logTicks(lo, hi) {
  const e0 = Math.floor(Math.log10(lo)), e1 = Math.ceil(Math.log10(hi)); const mult = e1 - e0 <= 3 ? [1, 2, 5] : [1];
  const out = [];
  for (let e = e0; e <= e1; e++) for (const m of mult) { const v = +(m * 10 ** e).toPrecision(6); if (v >= lo * 0.9999 && v <= hi * 1.0001) out.push(v); }
  return out.length >= 2 ? out : [+lo.toPrecision(2), +hi.toPrecision(2)];
}
function drawMarker(ctx, shape, x, y, r, color, hollow = false, lw = 1) {
  ctx.beginPath();
  if (shape === 'circle') ctx.arc(x, y, r, 0, 2 * Math.PI);
  else if (shape === 'square') { const a = r * 0.88; ctx.rect(x - a, y - a, 2 * a, 2 * a); }
  else if (shape === 'triangle') { ctx.moveTo(x, y - r * 1.15); ctx.lineTo(x + r * 1.1, y + r * 0.8); ctx.lineTo(x - r * 1.1, y + r * 0.8); ctx.closePath(); }
  else { ctx.moveTo(x, y - r * 1.3); ctx.lineTo(x + r * 1.05, y); ctx.lineTo(x, y + r * 1.3); ctx.lineTo(x - r * 1.05, y); ctx.closePath(); }
  if (hollow) { ctx.fillStyle = '#fff'; ctx.fill(); ctx.strokeStyle = color; ctx.lineWidth = 2 * lw; ctx.stroke(); }
  else { ctx.fillStyle = color; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = lw; ctx.stroke(); }
}
function markerSvg(shape, color, hollow = false) {
  const body = shape === 'circle' ? '<circle cx="7" cy="7" r="5"/>' : shape === 'square' ? '<rect x="2.6" y="2.6" width="8.8" height="8.8"/>'
    : shape === 'triangle' ? '<polygon points="7,1.6 12.6,11.2 1.4,11.2"/>' : '<polygon points="7,0.8 12.4,7 7,13.2 1.6,7"/>';
  return `<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><g fill="${hollow ? '#fff' : color}" stroke="${hollow ? color : '#fff'}" stroke-width="${hollow ? 1.8 : 0.8}">${body}</g></svg>`;
}
function paretoPoints() {
  const pts = []; if (!S.mc) return pts;
  const n = S.mc.n;
  for (const k of statKeys()) {
    const s = S.mc.methods[k]; if (!(s.ms_per_step > 0)) continue;
    const many = n > 1 && s.rmse_q1 !== null && s.rmse_q1 !== undefined;
    pts.push({
      k, x: s.ms_per_step, y: s.rmse_median ?? Infinity,
      lo: many ? s.rmse_q1 : null, hi: many ? (s.rmse_q3 ?? Infinity) : null,
      label: shortLabel(k), shape: shapeOf(k), single: n <= 1,
    });
  }
  return pts;
}
function renderParetoLegend(pts) {
  const sig = `${getLang()}|${pts.map((p) => p.k).join(',')}`;
  if (sig === S.paretoLegendSig) return;
  S.paretoLegendSig = sig; const el = $('paretoLegend');
  if (!pts.length) { el.innerHTML = ''; return; }
  const used = new Set(pts.map((p) => p.shape));
  el.innerHTML = pts.map((p) => `<span class="pli" data-k="${esc(p.k)}">${markerSvg(p.shape, COLORS[p.k] || '#000')}${esc(methodInfo(p.k).label)}</span>`).join('')
    + `<div class="pkey">${esc(t('paretoShapesPrefix'))}`
    + shapeLegendEntries().filter(([s]) => used.has(s)).map(([s, name]) => `<span>${markerSvg(s, '#868e96')}${esc(name)}</span>`).join('')
    + `<span>${markerSvg('circle', '#868e96', true)}${esc(t('paretoHollowNote'))}</span></div>`;
}
function drawPareto(sel = null) {
  const c = $('paretoChart'); const [ctx, w, h] = prep(c); ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h);
  const pts = paretoPoints(); renderParetoLegend(pts);
  $('paretoHint').textContent = S.paretoZoom ? t('paretoHintZoomed') : t('paretoHintDefault');
  if (!pts.length) { S.paretoLay = null; ctx.fillStyle = '#868e96'; ctx.font = '13px sans-serif'; ctx.fillText(t('statsEmpty'), 12, 24); return; }
  const lay = paretoLayout(pts, { w, h, zoom: S.paretoZoom, logY: $('logStats').checked });
  S.paretoLay = lay; const P = lay.plot; const byK = Object.fromEntries(lay.points.map((p) => [p.k, p]));
  ctx.font = PARETO.font; ctx.lineWidth = 1;
  let last = -Infinity; ctx.textAlign = 'center';
  for (const tk of logTicks(lay.xr[0], lay.xr[1])) {
    const xx = lay.X(tk); ctx.strokeStyle = '#e9ecef'; ctx.beginPath(); ctx.moveTo(xx, P.y0); ctx.lineTo(xx, P.y1); ctx.stroke();
    const s = tickLabel(tk); const tw = ctx.measureText(s).width;
    if (xx - tw / 2 > last + 4) { ctx.fillStyle = '#495057'; ctx.fillText(s, xx, P.y1 + 13); last = xx + tw / 2; }
  }
  last = Infinity; ctx.textAlign = 'right';
  for (const tk of (lay.logY ? logTicks(lay.yr[0], lay.yr[1]) : niceTicks(lay.yr[0], lay.yr[1], false))) {
    const yy = lay.Y(tk); ctx.strokeStyle = '#e9ecef'; ctx.beginPath(); ctx.moveTo(P.x0, yy); ctx.lineTo(P.x1, yy); ctx.stroke();
    if (yy < last - 12) { ctx.fillStyle = '#495057'; ctx.fillText(tickLabel(tk), P.x0 - 4, yy + 4); last = yy; }
  }
  ctx.textAlign = 'center'; ctx.fillStyle = '#495057';
  ctx.fillText(t('paretoX'), (P.x0 + P.x1) / 2, h - 6);
  ctx.save(); ctx.translate(12, (P.y0 + P.y1) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(S.mc.n > 1 ? t('paretoYMc') : t('paretoYSingle'), 0, 0); ctx.restore();
  ctx.textAlign = 'left'; ctx.strokeStyle = '#ced4da'; ctx.strokeRect(P.x0, P.y0, P.x1 - P.x0, P.y1 - P.y0);
  ctx.save(); ctx.beginPath(); ctx.rect(P.x0, P.y0, P.x1 - P.x0, P.y1 - P.y0); ctx.clip();
  if (lay.front.length > 1) {
    ctx.strokeStyle = '#2f9e44'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5; ctx.beginPath();
    lay.front.forEach((k, i) => { const p = byK[k]; if (i === 0) ctx.moveTo(p.sx, p.sy); else ctx.lineTo(p.sx, p.sy); });
    ctx.stroke(); ctx.setLineDash([]);
  }
  for (const p of lay.points) {
    if (!p.bar) continue;
    const col = COLORS[p.k] || '#000'; const b = p.bar; ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(p.sx, b.top); ctx.lineTo(p.sx, b.bottom); ctx.stroke();
    for (const [yy, beyond, dir] of [[b.top, b.up, -1], [b.bottom, b.down, 1]]) {
      ctx.beginPath();
      if (beyond) { ctx.moveTo(p.sx, yy); ctx.lineTo(p.sx - 4, yy - dir * 7); ctx.lineTo(p.sx + 4, yy - dir * 7); ctx.closePath(); ctx.fill(); }
      else { ctx.moveTo(p.sx - 3.5, yy); ctx.lineTo(p.sx + 3.5, yy); ctx.stroke(); }
    }
  }
  ctx.restore();
  for (const p of lay.points) {
    if (lay.front.includes(p.k)) { ctx.strokeStyle = '#2f9e44'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(p.sx, p.sy, PARETO.r + 3.5, 0, 2 * Math.PI); ctx.stroke(); }
    drawMarker(ctx, p.shape, p.sx, p.sy, PARETO.r, COLORS[p.k] || '#000', p.out);
    if (S.paretoHi === p.k) { ctx.strokeStyle = '#212529'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(p.sx, p.sy, PARETO.r + 6, 0, 2 * Math.PI); ctx.stroke(); }
  }
  ctx.font = PARETO.font; ctx.textBaseline = 'middle';
  for (const l of lay.labels) {
    if (l.leader) { ctx.strokeStyle = '#adb5bd'; ctx.lineWidth = 0.8; ctx.beginPath(); ctx.moveTo(l.leader[0], l.leader[1]); ctx.lineTo(l.leader[2], l.leader[3]); ctx.stroke(); }
    ctx.fillStyle = '#212529'; ctx.fillText(l.text, l.box.x, l.box.y + l.box.h / 2);
  }
  for (const n of lay.notes) {
    if (n.leader) { ctx.strokeStyle = '#adb5bd'; ctx.lineWidth = 0.8; ctx.beginPath(); ctx.moveTo(n.leader[0], n.leader[1]); ctx.lineTo(n.leader[2], n.leader[3]); ctx.stroke(); }
    ctx.fillStyle = 'rgba(255,255,255,0.88)'; ctx.fillRect(n.box.x - 2, n.box.y, n.box.w + 4, n.box.h);
    ctx.fillStyle = '#212529'; ctx.fillText(n.text, n.box.x, n.box.y + n.box.h / 2);
  }
  if (S.paretoHi && lay.omitted.includes(S.paretoHi)) {
    const p = byK[S.paretoHi]; const tw = ctx.measureText(p.label).width;
    const bx = clamp(p.sx + 10, P.x0 + 2, P.x1 - tw - 4), by = clamp(p.sy - 22, P.y0 + 1, P.y1 - 15);
    ctx.fillStyle = 'rgba(255,255,255,0.92)'; ctx.fillRect(bx - 2, by, tw + 4, 14); ctx.fillStyle = '#212529'; ctx.fillText(p.label, bx, by + 7);
  }
  ctx.textBaseline = 'alphabetic';
  if (sel) {
    const x = Math.min(sel.x0, sel.x1), y = Math.min(sel.y0, sel.y1);
    ctx.fillStyle = 'rgba(25,113,194,0.12)'; ctx.fillRect(x, y, Math.abs(sel.x1 - sel.x0), Math.abs(sel.y1 - sel.y0));
    ctx.strokeStyle = '#1971c2'; ctx.lineWidth = 1; ctx.strokeRect(x, y, Math.abs(sel.x1 - sel.x0), Math.abs(sel.y1 - sel.y0));
  }
}
function paretoTipAt(clientX, clientY) {
  const c = $('paretoChart'); const tip = $('paretoTip'); const lay = S.paretoLay;
  const rc = c.getBoundingClientRect(); const mx = clientX - rc.left, my = clientY - rc.top;
  let best = null, bd = 11;
  if (lay) for (const p of lay.points) { const d = Math.hypot(p.sx - mx, p.sy - my); if (d <= bd) { bd = d; best = p; } }
  if (!best) { tip.classList.add('hidden'); return null; }
  const lines = [`<b>${esc(methodInfo(best.k).label)}</b>`, esc(t('paretoTipMs', { v: fmtMs(best.x) }))];
  if (best.single) lines.push(esc(t('paretoTipRmseSingle', { v: fmtM(best.y) })));
  else {
    lines.push(esc(t('paretoTipRmseMc', { v: fmtM(best.y), n: S.mc.n })));
    if (best.lo !== null && best.lo !== undefined) lines.push(esc(t('paretoTipIqr', { lo: fmtM(best.lo), hi: fmtM(best.hi) })));
  }
  if (best.out) lines.push(`<span class="dim">${esc(t('paretoTipOut'))}</span>`);
  tip.innerHTML = lines.join('<br>'); tip.classList.remove('hidden');
  const host = c.parentElement; const tw = tip.offsetWidth;
  let left = c.offsetLeft + best.sx + 14; if (left + tw > host.clientWidth - 4) left = c.offsetLeft + best.sx - tw - 14;
  tip.style.left = Math.max(0, left) + 'px'; tip.style.top = Math.max(0, c.offsetTop + best.sy - 10) + 'px';
  return best.k;
}
function bindPareto() {
  const c = $('paretoChart'); let drag = null;
  const pos = (e) => { const rc = c.getBoundingClientRect(); return [e.clientX - rc.left, e.clientY - rc.top]; };
  c.addEventListener('mousedown', (e) => {
    const lay = S.paretoLay; if (e.button !== 0 || !lay) return;
    const [x, y] = pos(e); const P = lay.plot;
    if (x < P.x0 || x > P.x1 || y < P.y0 || y > P.y1) return;
    drag = { x0: x, y0: y, x1: x, y1: y }; $('paretoTip').classList.add('hidden'); e.preventDefault();
  });
  window.addEventListener('mousemove', (e) => {
    if (!drag || !S.paretoLay) return;
    const [x, y] = pos(e); const P = S.paretoLay.plot;
    drag.x1 = clamp(x, P.x0, P.x1); drag.y1 = clamp(y, P.y0, P.y1); drawPareto(drag);
  });
  window.addEventListener('mouseup', () => {
    if (!drag) return;
    const d = drag; drag = null; const lay = S.paretoLay;
    const dx = Math.abs(d.x1 - d.x0), dy = Math.abs(d.y1 - d.y0);
    if (lay && (dx >= 6 || dy >= 6)) {
      const zm = { x: lay.xr.slice(), y: lay.yr.slice() };
      if (dx >= 6) zm.x = [lay.xInv(Math.min(d.x0, d.x1)), lay.xInv(Math.max(d.x0, d.x1))];
      if (dy >= 6) zm.y = [lay.yInv(Math.max(d.y0, d.y1)), lay.yInv(Math.min(d.y0, d.y1))];
      S.paretoZoom = zm;
    }
    drawPareto();
  });
  c.addEventListener('dblclick', () => { S.paretoZoom = null; drawPareto(); });
  c.addEventListener('mousemove', (e) => { if (!drag) paretoTipAt(e.clientX, e.clientY); });
  c.addEventListener('mouseleave', () => $('paretoTip').classList.add('hidden'));
  const lg = $('paretoLegend');
  lg.addEventListener('mouseover', (e) => { const it = e.target.closest('.pli'); const k = it ? it.dataset.k : null; if (k !== S.paretoHi) { S.paretoHi = k; drawPareto(); } });
  lg.addEventListener('mouseleave', () => { if (S.paretoHi) { S.paretoHi = null; drawPareto(); } });
}

function logSplits(u, ai, min, max) {
  const lo = Math.floor(Math.log10(min)), hi = Math.ceil(Math.log10(max)); const out = []; const mult = hi - lo <= 2 ? [1, 2, 5] : [1];
  for (let e = lo; e <= hi; e++) for (const m of mult) { const v = m * 10 ** e; if (v >= min * 0.999 && v <= max * 1.001) out.push(v); }
  return out;
}
function logValues(u, vals) { return vals.map((v) => (v === null || v === undefined || !Number.isFinite(v) ? '' : tickLabel(v))); }
function uopts(title, width, height, yLabel, log, series, extra = {}) {
  const yAxis = { label: yLabel, labelSize: 18, size: 60 };
  if (log) Object.assign(yAxis, { splits: logSplits, values: logValues });
  return Object.assign({
    title, width, height, cursor: { sync: { key: 'policykf' }, drag: { x: true, y: false } },
    scales: { x: { time: false }, y: log ? { distr: 3 } : {} }, axes: [{ labelSize: 18, size: 36 }, yAxis],
    series: [{ label: 'x' }, ...series], legend: { live: false },
  }, extra);
}

function renderStats() {
  if (S.ecdfChart) { S.ecdfChart.destroy(); S.ecdfChart = null; }
  if (S.timeChart) { S.timeChart.destroy(); S.timeChart = null; }
  $('ecdfChart').innerHTML = ''; $('timeChart').innerHTML = '';
  const mc = S.mc;
  $('statsNote').textContent = mc
    ? (mc.n > 1
      ? t('statsNoteMc', { n: mc.n, ns0: mc.seeds.noise[0], ns1: mc.seeds.noise[1], xs0: mc.seeds.x0[0], xs1: mc.seeds.x0[1] })
      : t('statsNoteSingle'))
    : '';
  drawBox(); drawPareto();
  const cw = Math.max(320, $('ecdfChart').clientWidth || 480);
  if (!mc) {
    $('ecdfChart').innerHTML = `<p class="small">${esc(t('statsEmpty'))}</p>`;
    $('timeChart').innerHTML = `<p class="small">${esc(t('statsEmpty'))}</p>`;
    $('timeTitle').textContent = t('timeTitleDefault');
    return;
  }
  const keys = statKeys(); const log = $('logStats').checked;
  if (!keys.length) return;
  const grid = mc.grid;
  const ecdfHook = (u) => {
    const ctx = u.ctx; const { left, width } = u.bbox; const dpr = window.devicePixelRatio || 1;
    ctx.save(); ctx.setLineDash([4 * dpr, 3 * dpr]); ctx.strokeStyle = '#868e96'; ctx.lineWidth = dpr;
    for (const q of [0.95, 0.99]) {
      const yy = u.valToPos(q, 'y', true);
      ctx.beginPath(); ctx.moveTo(left, yy); ctx.lineTo(left + width, yy); ctx.stroke();
      ctx.fillStyle = '#495057'; ctx.font = `${10 * dpr}px sans-serif`; ctx.fillText(q === 0.95 ? 'P95' : 'P99', left + 4 * dpr, yy - 3 * dpr);
    }
    ctx.setLineDash([]);
    for (const k of keys) {
      const s = mc.methods[k]; ctx.fillStyle = COLORS[k] || '#000';
      for (const [v, q] of [[s.p95, 0.95], [s.p99, 0.99]]) {
        if (!v || !Number.isFinite(v) || v < grid[0] || v > grid[grid.length - 1]) continue;
        drawMarker(ctx, shapeOf(k), u.valToPos(v, 'x', true), u.valToPos(q, 'y', true), 3.5 * dpr, COLORS[k] || '#000', false, dpr);
      }
    }
    ctx.restore();
  };
  S.ecdfChart = new uPlot(uopts('', cw, 300, t('ecdfY'), false,
    keys.map((k) => ({ label: methodInfo(k).label, stroke: COLORS[k], width: methodInfo(k).group === 'ours' ? 2 : 1.3, dash: DASH[k] })),
    {
      scales: { x: { time: false, distr: 3 }, y: { range: [0, 1.0] } },
      axes: [{ label: t('ecdfX'), labelSize: 18, size: 36, splits: logSplits, values: logValues }, { label: t('ecdfY'), labelSize: 18, size: 50 }],
      hooks: { draw: [ecdfHook] }, cursor: { drag: { x: true, y: false } },
    }),
  [grid, ...keys.map((k) => mc.methods[k].ecdf)], $('ecdfChart'));

  const T = mc.T; const ts = Array.from({ length: T }, (_, k) => k + 1);
  const cap = (v) => (v === null ? null : log ? Math.max(v, 1e-3) : v);
  $('timeTitle').textContent = mc.n > 1 ? t('timeTitleMc', { n: mc.n }) : t('timeTitleSingle');
  const bandHook = (u) => {
    if (mc.n <= 1) return;
    const ctx = u.ctx; ctx.save(); const { left, top, width, height } = u.bbox; ctx.beginPath(); ctx.rect(left, top, width, height); ctx.clip();
    for (const k of keys) {
      const b = mc.methods[k].bands; ctx.fillStyle = (COLORS[k] || '#000') + '26'; ctx.beginPath(); let started = false;
      for (let i = 0; i < T; i++) { const v = b.q75[i]; if (v === null) continue; const x = u.valToPos(i + 1, 'x', true), y = u.valToPos(cap(v), 'y', true); if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y); }
      for (let i = T - 1; i >= 0; i--) { const v = b.q25[i]; if (v === null) continue; ctx.lineTo(u.valToPos(i + 1, 'x', true), u.valToPos(cap(v), 'y', true)); }
      ctx.closePath(); ctx.fill();
    }
    ctx.restore();
  };
  const series = keys.map((k) => ({ label: methodInfo(k).label, stroke: COLORS[k], width: methodInfo(k).group === 'ours' ? 2 : 1.2, dash: DASH[k] }));
  const data = [ts, ...keys.map((k) => mc.methods[k].bands.q50.map(cap))];
  S.timeChart = new uPlot(uopts('', cw, 300, t('timeY'), log, series,
    { hooks: { drawClear: [bandHook], draw: [(u) => eventsHook(u, mc.n > 1)] } }), data, $('timeChart'));
  S.timeChart.over.addEventListener('click', () => { const i = S.timeChart.cursor.idx; if (i !== null && i !== undefined) setStep(i); });
}

/* ---------------- Action charts (single run) ---------------- */
function eventsHook(u, commonOnly = false) {
  if (!S.scen) return;
  if (commonOnly) return commonEvents(u);
  const ctx = u.ctx; const { left, top, width, height } = u.bbox; const dpr = window.devicePixelRatio || 1;
  const xp = (k) => u.valToPos(k + 1, 'x', true);
  ctx.save(); ctx.beginPath(); ctx.rect(left, top, width, height); ctx.clip();
  const bw = Math.max(1, width / S.scen.T);
  ctx.globalAlpha = 0.18;
  ctx.fillStyle = EV.bias; for (const k of S.lab.bias) ctx.fillRect(xp(k) - bw / 2, top, bw, height);
  ctx.fillStyle = EV.ghost; for (const k of S.lab.ghost) ctx.fillRect(xp(k) - bw / 2, top, bw, height);
  ctx.globalAlpha = 0.35; ctx.lineWidth = dpr;
  ctx.strokeStyle = EV.outlier; for (const k of S.lab.outlier) { const x = xp(k); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); }
  ctx.strokeStyle = EV.proc; for (const k of S.lab.proc) { const x = xp(k); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); }
  ctx.globalAlpha = 1; ctx.strokeStyle = EV.fault; ctx.lineWidth = 2 * dpr;
  for (const f of S.scen.faults) { const x = xp(f.t); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); ctx.fillStyle = '#000'; ctx.font = `${10 * dpr}px sans-serif`; ctx.fillText(t('canvasFaultTag'), x + 3 * dpr, top + 12 * dpr); }
  ctx.strokeStyle = '#1f2328'; ctx.setLineDash([4 * dpr, 3 * dpr]); ctx.lineWidth = 1.2 * dpr;
  const x = xp(S.step); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); ctx.setLineDash([]);
  ctx.restore();
}

function commonEvents(u) {
  const ctx = u.ctx; const { left, top, width, height } = u.bbox; const dpr = window.devicePixelRatio || 1;
  const xp = (k) => u.valToPos(k + 1, 'x', true);
  ctx.save(); ctx.beginPath(); ctx.rect(left, top, width, height); ctx.clip();
  ctx.globalAlpha = 0.5; ctx.lineWidth = 1.5 * dpr;
  ctx.strokeStyle = EV.outlier; for (const k of S.lab.manual_outlier) { const x = xp(k); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); }
  ctx.strokeStyle = EV.proc; for (const k of S.lab.manual_shock) { const x = xp(k); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); }
  ctx.globalAlpha = 1; ctx.strokeStyle = EV.fault; ctx.lineWidth = 2 * dpr;
  for (const f of S.scen.faults) { const x = xp(f.t); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); ctx.fillStyle = '#000'; ctx.font = `${10 * dpr}px sans-serif`; ctx.fillText(t('canvasFaultTag'), x + 3 * dpr, top + 12 * dpr); }
  ctx.strokeStyle = '#1f2328'; ctx.setLineDash([4 * dpr, 3 * dpr]); ctx.lineWidth = 1.2 * dpr;
  const x = xp(S.step); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke(); ctx.restore();
}

function buildActionCharts() {
  for (const u of S.charts) u.destroy(); S.charts = []; $('actionCharts').innerHTML = '';
  const sel = $('actionModel'); sel.innerHTML = '';
  const keys = Object.keys(S.results).filter((k) => S.results[k].ok && S.results[k].actions);
  for (const k of keys) { const o = document.createElement('option'); o.value = k; o.textContent = methodInfo(k).label; sel.appendChild(o); }
  if (!keys.length || !S.scen) { $('actionCharts').innerHTML = `<p class="small">${esc(t('actionsEmpty'))}</p>`; return; }
  if (!keys.includes(S.actionModel)) S.actionModel = keys.includes('w64') ? 'w64' : keys[0];
  sel.value = S.actionModel;
  const a = S.results[S.actionModel].actions; const T = S.scen.T; const ts = Array.from({ length: T }, (_, k) => k + 1);
  const col = (arr, j) => arr.map((r) => r[j]);
  const pos = (arr, j) => arr.map((r) => (r[j] === null || r[j] <= 0 ? null : r[j]));
  const C2 = ['#1c7ed6', '#f76707'];
  const panels = [
    [t('actLamTitle'), 'λ', true, [['λ_x', pos(a.lam, 0)], ['λ_y', pos(a.lam, 1)]], (u, lo, hi) => [Math.min(1e-3, lo || 1) / 1.5, Math.max(1.6, (hi || 1) * 1.2)]],
    [t('actAlphaTitle'), 'α', true, [[t('actAlphaPos'), pos(a.alpha, 0)], [t('actAlphaVel'), pos(a.alpha, 1)]], (u, lo, hi) => [Math.min(0.8, lo || 1), Math.max(10, (hi || 1) * 1.5)]],
    [t('actBTitle'), 'b (m)', false, [['b_x', col(a.b, 0)], ['b_y', col(a.b, 1)]], null],
    [t('actSTitle'), 's', true, [['s_Q', pos(a.s, 0)], ['s_R', pos(a.s, 1)]], null],
    [t('actGammaTitle'), 'γ', true, [[t('actGammaPos'), pos(a.gamma, 0)], [t('actGammaVel'), pos(a.gamma, 1)]], null],
  ];
  const w = $('actionCharts').clientWidth || 800;
  for (const [title, ylab, log, ser, range] of panels) {
    const opts = uopts(title, w, 150, ylab, log, ser.map(([name], j) => ({ label: name, stroke: C2[j], width: 1.5 })), { hooks: { draw: [eventsHook] }, legend: { live: true } });
    opts.series[0].label = 't';
    opts.axes[0].label = t('actTimeAxis');
    if (range) opts.scales.y.range = range;
    const div = document.createElement('div'); div.className = 'chart'; $('actionCharts').appendChild(div);
    const u = new uPlot(opts, [ts, ...ser.map((s) => s[1])], div);
    u.over.addEventListener('click', () => { if (u.cursor.idx !== null && u.cursor.idx !== undefined) setStep(u.cursor.idx); });
    S.charts.push(u);
  }
}

/* ---------------- Weight verification table ---------------- */
function renderCheckTable(errMsg = null) {
  const box = $('checkTable');
  if (errMsg) {
    $('checkSummary').textContent = t('checkFailed');
    box.innerHTML = `<p class="fail">${esc(errMsg)}</p>`;
    return;
  }
  if (!S.verified.length) {
    $('checkSummary').textContent = t('checkLoading');
    box.innerHTML = `<p class="small">${esc(t('checkLoadingBody'))}</p>`;
    return;
  }
  const totalKB = (S.verified.reduce((s, r) => s + r.bytes, 0) / 1024).toFixed(1);
  $('checkSummary').textContent = t('checkPassed', { n: S.verified.length, kb: totalKB });
  let html = `<table><tr><th>${esc(t('checkColModel'))}</th><th>${esc(t('checkColParams'))}</th><th>${esc(t('checkColSize'))}</th><th>${esc(t('checkColFormat'))}</th><th class="l">${esc(t('checkColBinSha'))}</th><th class="l">${esc(t('checkColCkptSha'))}</th><th>${esc(t('checkColStatus'))}</th></tr>`;
  for (const r of S.verified) {
    html += `<tr><td>${esc(methodInfo(r.id).label)}</td><td>${r.n_params.toLocaleString()}</td><td>${(r.bytes / 1024).toFixed(1)} KB</td><td>${esc(r.dtype)} → Float64</td><td class="l mono">${esc(r.sha256.slice(0, 24))}…</td><td class="l mono">${esc(r.checkpoint_sha256.slice(0, 24))}…</td><td><span class="pass">${esc(t('checkStatusPass'))}</span></td></tr>`;
  }
  box.innerHTML = html + '</table>';
}

/* ---------------- Import / Export ---------------- */
function exportJson() {
  if (!S.scen) { toast(t('toastNoExportScen')); return; }
  const compo = composition(S.scen.spec, S.scen.T);
  const obj = {
    format: 'policykf-demo-scenario', version: 2, created: new Date().toISOString(), lang: getLang(),
    spec: S.scen.spec, digest: S.scen.digest, T: S.scen.T,
    methods: selectedMethods(), n: Number($('tbN').value), composition: compo.text,
    note: t('exportJsonNote'),
  };
  const txt = JSON.stringify(obj, null, 1);
  const name = `policykf-demo-scenario-${S.scen.digest}.json`;
  download(name, URL.createObjectURL(new Blob([txt], { type: 'application/json' })));
  $('ioStatus').textContent = t('exportDone', { name });
}

async function importJson(file) {
  try {
    const obj = JSON.parse(await file.text());
    if (obj.format !== 'policykf-demo-scenario' || !obj.spec) throw new Error(t('importWrongFormat'));
    const rebuilt = publicScenario(buildScenario(obj.spec));
    S.spec = Object.assign(deep(rebuilt.spec), { version: 2 }); S.step = 0;
    if (obj.n && MC_CHOICES.includes(obj.n)) {
      $('tbN').value = String(obj.n);
      save('policykf-web-n', Number(obj.n));
      syncRpriorAvailability();
    }
    if (Array.isArray(obj.methods)) {
      document.querySelectorAll('#methodList input').forEach((x) => { x.checked = obj.methods.includes(x.value); });
      save('policykf-web-methods', selectedMethodsRaw());
    }
    syncControls(); clearResults('importCleared');
    requestScenario(true);
    if (obj.digest) {
      const same = S.scen && S.scen.digest === obj.digest;
      $('ioStatus').innerHTML = same
        ? t('importDigestMatch', { digest: esc(obj.digest) })
        : t('importDigestDiff', { fileDigest: esc(obj.digest), curDigest: esc(S.scen ? S.scen.digest : 'error') });
    }
  } catch (e) { toast(t('toastImportFailed', { err: e.message })); }
}

function chartCanvas(u) { return u.root.querySelector('canvas'); }

function exportPng() {
  if (!S.scen) { toast(t('toastNoExportRes')); return; }
  const W = 1600; const pad = 20; const blocks = []; const sc = S.scen;
  const keys = Object.keys(S.results).filter((k) => S.results[k].ok);
  const compo = composition(sc.spec, sc.T);
  const trackStr = sc.spec.mode === 'drawn'
    ? t('exportPngTrackDrawn', { nWp: sc.spec.waypoints.length, speed: sc.spec.speed })
    : t('exportPngTrackRandom');
  const head = [
    t('exportPngTitle', { time: new Date().toLocaleString() }),
    t('exportPngMeta', { track: trackStr, T: sc.T, Ts: sc.Ts, nSeed: sc.spec.noise.seed, x0Seed: sc.spec.x0_seed, digest: sc.digest }),
    t('exportPngCompo', { text: compo.text }),
    t('exportPngStats', { n: S.mc ? S.mc.n : null }),
  ];
  blocks.push({ img: $('world'), cap: t('exportPngCapWorld') });
  blocks.push({ img: $('timeline'), cap: t('exportPngCapTimeline', { k: S.step }) });
  if (S.mc) {
    const leg = statKeys().map((k) => [methodInfo(k).label, COLORS[k]]);
    blocks.push({ img: $('boxChart'), cap: $('boxTitle').textContent });
    if (S.ecdfChart) blocks.push({ img: chartCanvas(S.ecdfChart), cap: t('exportPngCapEcdf'), legend: leg });
    if (S.timeChart) blocks.push({ img: chartCanvas(S.timeChart), cap: $('timeTitle').textContent, legend: leg });
    blocks.push({
      img: $('paretoChart'),
      cap: t('exportPngCapPareto'),
      legend: paretoPoints().map((p) => [methodInfo(p.k).label, COLORS[p.k] || '#000', p.shape]),
    });
  }
  for (const u of S.charts) {
    blocks.push({
      img: chartCanvas(u),
      cap: `${methodInfo(S.actionModel).label}: ${u.root.querySelector('.u-title') ? u.root.querySelector('.u-title').textContent : ''}`,
      legend: u.series.slice(1).map((s) => [s.label, s._stroke || s.stroke]),
    });
  }
  const colTitles = dict().exportPngCols;
  const colXs = [0, 230, 340, 440, 540, 650, 710, 820, 1060, 1170];
  const cols = colTitles.map((label, idx) => [label, colXs[idx]]);
  const rows = keys.map((k) => {
    const m = S.results[k].metrics; const s = S.mc && S.mc.n > 1 ? S.mc.methods[k] : null; const rc = S.results[k].recovery;
    return [methodInfo(k).label, fmt(m.rmse), fmt(m.p95), fmt(m.max), fmt(m.tail50), m.divergent ? t('yes') : t('no'), fmt(S.results[k].ms_per_step, 3),
      s ? `${fmt(s.rmse_median)} [${fmt(s.rmse_q1)}–${fmt(s.rmse_q3)}]` : '—', s ? `${s.n_divergent}/${s.n}` : '—', rc ? (rc.recovered ? String(rc.steps) : `>${rc.W}`) : '—'];
  });
  let H = pad + head.length * 22 + 10;
  for (const b of blocks) H += 26 + (b.legend ? 20 : 0) + Math.round(b.img.height * W / b.img.width) + 10;
  H += 46 + rows.length * 20 + pad;
  const out = document.createElement('canvas'); out.width = W + 2 * pad; out.height = H; const ctx = out.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, out.width, out.height); ctx.fillStyle = '#111';
  let y = pad + 16; ctx.font = 'bold 18px sans-serif'; ctx.fillText(head[0], pad, y); ctx.font = '13px sans-serif';
  for (const line of head.slice(1)) { y += 22; ctx.fillText(line, pad, y); }
  y += 16;
  for (const b of blocks) {
    y += 20; ctx.font = 'bold 14px sans-serif'; ctx.fillStyle = '#111'; ctx.fillText(b.cap, pad, y); y += 6;
    if (b.legend) {
      y += 16; let x = pad; ctx.font = '12px sans-serif';
      for (const [lab, colr, shape] of b.legend) {
        ctx.fillStyle = typeof colr === 'string' ? colr : '#000';
        if (shape) drawMarker(ctx, shape, x + 8, y - 6, 5, ctx.fillStyle); else ctx.fillRect(x, y - 8, 16, 4);
        ctx.fillStyle = '#111'; ctx.fillText(lab, x + 20, y - 3); x += 30 + ctx.measureText(lab).width;
      }
    }
    const h = Math.round(b.img.height * W / b.img.width); ctx.drawImage(b.img, pad, y, W, h); y += h + 10;
  }
  y += 20; ctx.font = 'bold 14px sans-serif'; ctx.fillStyle = '#111'; ctx.fillText(t('exportPngTableTitle'), pad, y);
  y += 22; ctx.font = 'bold 13px sans-serif'; for (const [hh, x] of cols) ctx.fillText(hh, pad + x, y);
  ctx.font = '13px sans-serif';
  rows.forEach((r, i) => {
    y += 20; ctx.fillStyle = COLORS[keys[i]] || '#111'; ctx.fillRect(pad, y - 8, 14, 4);
    ctx.fillStyle = '#111'; r.forEach((v, j) => ctx.fillText(String(v), pad + cols[j][1] + (j === 0 ? 20 : 0), y));
  });
  const url = out.toDataURL('image/png'); const name = `policykf-demo-result-${sc.digest}.png`;
  download(name, url);
  $('ioStatus').textContent = t('exportDone', { name });
}

init();
