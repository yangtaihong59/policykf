/**
 * Scenario generation (mirrors demo/scenario.py):
 * drawn waypoints -> centripetal Catmull-Rom smoothing -> arc-length constant-speed resampling -> truth;
 * random CV track; all noise card combinations, filter fault cards, manual injections, normalization, and digest.
 */

import { createTrackModel, SIGMA_R, TS } from './model.js';
import { cholDense, matVec44 } from './mat.js';
import { createRng, digestFloat64Arrays } from './prng.js';
import { cardText, dict, getLang, scenarioMsg } from './i18n.js';

export const MAX_T = 3000;
export const MAX_T_SLOW = 1200;
export const SPEC_VERSION = 2;

const TAG_NOISE = 0x44454d4f4e4f4953n; // "DEMONOIS"
const TAG_X0 = 0x44454d4f58304841n;    // "DEMOX0HA"

const STREAM = {
  w: 1, v: 2, meas_mix: 3, proc_mix: 4, proc_alt: 5,
  t_meas: 6, t_proc: 7, ghost: 8, bias: 9, fault0: 10, fault1: 11,
};

function streamRng(seed, name) {
  return createRng([BigInt(Math.trunc(seed)), TAG_NOISE, BigInt(STREAM[name])]);
}

/* ---------------- Card parameter schemas and shortcut presets (copy centralized in i18n.js) ---------------- */

function _num(dflt, lo, hi, opt = {}) {
  return {
    kind: 'num', default: dflt, min: lo, max: hi,
    integer: !!opt.integer, log: !!opt.log, step: opt.step ?? null, nullable: !!opt.nullable,
  };
}

function _choice(dflt, options) {
  return { kind: 'choice', default: dflt, options };
}

const _DIR = _choice('random', ['random', 'fixed']);
const _ANGLE = _num(0.0, -180.0, 180.0, { step: 5 });
const _T_MID = { integer: true, nullable: true };

export const CARDS = {
  meas_outlier: {
    params: {
      p: _num(0.10, 0.0, 0.5, { step: 0.005 }),
      kappa: _num(1000.0, 1.0, 1e5, { log: true }),
    },
  },
  proc_shock: {
    params: {
      p: _num(0.02, 0.0, 0.5, { step: 0.005 }),
      kappa: _num(200.0, 1.0, 1e5, { log: true }),
    },
  },
  student_t: {
    params: {
      nu: _num(3.0, 0.5, 1000.0, { log: true }),
      nu_proc: _num(0.0, 0.0, 1000.0, { step: 0.5 }),
    },
  },
  ghost: {
    params: {
      p_start: _num(0.02, 0.0, 0.5, { step: 0.005 }),
      k: _num(5, 1, 500, { integer: true }),
      amp: _num(100.0, 0.0, 5000.0, { step: 10 }),
    },
  },
  correlated: {
    params: {
      rho_t: _num(0.5, -0.99, 0.99, { step: 0.01 }),
      rho_xy: _num(0.0, -0.99, 0.99, { step: 0.01 }),
    },
  },
  time_varying: {
    params: {
      form: _choice('cos', ['cos', 'range']),
      cq0: _num(3.0, 0.0, 100.0, { step: 0.1 }),
      cq1: _num(1.5, 0.0, 100.0, { step: 0.1 }),
      cr0: _num(0.3, 0.0, 100.0, { step: 0.05 }),
      cr1: _num(0.15, 0.0, 100.0, { step: 0.05 }),
      d0: _num(2000.0, 10.0, 1e6, { log: true }),
    },
  },
  bias_step: {
    params: {
      t_s: _num(null, 0, MAX_T - 1, _T_MID),
      mag: _num(3.0, 0.0, 100.0, { step: 0.5 }),
      dir: _DIR,
      angle: _ANGLE,
    },
  },
};

export const FAULTS = {
  push_bias: {
    params: {
      t: _num(null, 0, MAX_T - 1, _T_MID),
      m: _num(5.0, 1.0, 30.0, { step: 0.5 }),
      dir: _DIR,
      angle: _ANGLE,
    },
  },
  push_overconf: {
    params: {
      t: _num(null, 0, MAX_T - 1, _T_MID),
      m: _num(5.0, 1.0, 30.0, { step: 0.5 }),
      dir: _DIR,
      angle: _ANGLE,
      c: _num(0.01, 0.001, 1.0, { log: true }),
    },
  },
};

export const FAULT_ORDER = ['push_bias', 'push_overconf'];

export const SHORTCUTS = [
  { id: 'nominal', noise: {} },
  { id: 'meas', noise: { meas_outlier: { p: 0.10, kappa: 1000.0 } } },
  { id: 'yh16', noise: { meas_outlier: { p: 0.10, kappa: 1000.0 }, proc_shock: { p: 0.05, kappa: 1000.0 } } },
  { id: 'c2a', noise: { correlated: { rho_t: 0.5, rho_xy: 0.0 }, meas_outlier: { p: 0.01, kappa: 50.0 } } },
  { id: 'c2c', noise: { correlated: { rho_t: 0.5, rho_xy: 0.0 }, meas_outlier: { p: 0.10, kappa: 1000.0 } } },
  { id: 'c3a', noise: { time_varying: { form: 'cos', cq0: 3.0, cq1: 1.5, cr0: 0.3, cr1: 0.15 } } },
  { id: 'o1a', noise: { student_t: { nu: 3.0, nu_proc: 0.0 } } },
  { id: 'o1b', noise: { student_t: { nu: 1.5, nu_proc: 3.0 } } },
  { id: 'o2a', noise: { correlated: { rho_t: 0.0, rho_xy: 0.7 }, meas_outlier: { p: 0.10, kappa: 300.0 } } },
  { id: 'o4a', noise: { time_varying: { form: 'range', d0: 2000.0 } } },
  { id: 'o5a', noise: { ghost: { p_start: 0.02, k: 5, amp: 100.0 } } },
  { id: 'o5b', noise: { ghost: { p_start: 0.02, k: 20, amp: 300.0 } } },
  { id: 'bias', noise: { bias_step: { mag: 3.0 } } },
  { id: 'p2a', faults: { push_bias: { m: 5.0 } } },
  { id: 'p2b', faults: { push_bias: { m: 20.0 } } },
  { id: 'p3', faults: { push_overconf: { m: 5.0, c: 0.01 } } },
  { id: 'nofault', faults: {} },
];

export const DEFAULT_SPEC = {
  version: SPEC_VERSION,
  mode: 'drawn',
  waypoints: [],
  speed: 15.0,
  T: 400,
  process_nominal: false,
  traj_seed: 1,
  noise: { seed: 20261102, cards: { meas_outlier: {} } },
  faults: {},
  x0_seed: 1,
  manual: [],
};

const _V1 = {
  clean: () => ({}),
  meas_outlier: (p) => ({ meas_outlier: p }),
  proc_shock: (p) => ({ proc_shock: p }),
  both_yh16: (p) => ({
    meas_outlier: { p: p.p_meas ?? 0.1, kappa: p.k_meas ?? 1e3 },
    proc_shock: { p: p.p_proc ?? 0.05, kappa: p.k_proc ?? 1e3 },
  }),
  student_t: (p) => ({ student_t: p }),
  ghost: (p) => ({ ghost: p }),
  corr_xy: (p) => ({
    correlated: { rho_t: 0.0, rho_xy: p.rho ?? 0.7 },
    meas_outlier: { p: p.p ?? 0.1, kappa: p.kappa ?? 300.0 },
  }),
  corr_ar: (p) => ({
    correlated: { rho_t: p.rho ?? 0.5, rho_xy: 0.0 },
    meas_outlier: { p: p.p ?? 0.01, kappa: p.kappa ?? 50.0 },
  }),
  tv_cos: (p) => ({ time_varying: { form: 'cos', ...p } }),
  tv_range: (p) => ({ time_varying: { form: 'range', ...p } }),
};

/* ---------------- Centripetal Catmull-Rom spline and arc-length resampling ---------------- */

function dedupe(points, tol = 1e-6) {
  const keep = [points[0]];
  for (let i = 1; i < points.length; i++) {
    const prev = keep[keep.length - 1];
    if (Math.hypot(points[i][0] - prev[0], points[i][1] - prev[1]) > tol) keep.push(points[i]);
  }
  return keep;
}

function buildSegments(pts, alpha = 0.5) {
  const n = pts.length;
  const ext = [
    [2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1]],
    ...pts,
    [2 * pts[n - 1][0] - pts[n - 2][0], 2 * pts[n - 1][1] - pts[n - 2][1]],
  ];
  const segs = [];
  for (let i = 1; i < ext.length - 2; i++) {
    const P0 = ext[i - 1], P1 = ext[i], P2 = ext[i + 1], P3 = ext[i + 2];
    const t0 = 0.0;
    const t1 = t0 + Math.pow(Math.max(Math.hypot(P1[0] - P0[0], P1[1] - P0[1]), 1e-12), alpha);
    const t2 = t1 + Math.pow(Math.max(Math.hypot(P2[0] - P1[0], P2[1] - P1[1]), 1e-12), alpha);
    const t3 = t2 + Math.pow(Math.max(Math.hypot(P3[0] - P2[0], P3[1] - P2[1]), 1e-12), alpha);
    segs.push({ P0, P1, P2, P3, t0, t1, t2, t3 });
  }
  return segs;
}

/** Barry-Goldman pyramid evaluation: returns position and derivative [cx, cy, dcx, dcy]. */
function evalSeg(seg, t) {
  const { P0, P1, P2, P3, t0, t1, t2, t3 } = seg;
  const d10 = t1 - t0, d21 = t2 - t1, d32 = t3 - t2, d20 = t2 - t0, d31 = t3 - t1;
  const a1x = ((t1 - t) * P0[0] + (t - t0) * P1[0]) / d10;
  const a1y = ((t1 - t) * P0[1] + (t - t0) * P1[1]) / d10;
  const a2x = ((t2 - t) * P1[0] + (t - t1) * P2[0]) / d21;
  const a2y = ((t2 - t) * P1[1] + (t - t1) * P2[1]) / d21;
  const a3x = ((t3 - t) * P2[0] + (t - t2) * P3[0]) / d32;
  const a3y = ((t3 - t) * P2[1] + (t - t2) * P3[1]) / d32;

  const da1x = (P1[0] - P0[0]) / d10, da1y = (P1[1] - P0[1]) / d10;
  const da2x = (P2[0] - P1[0]) / d21, da2y = (P2[1] - P1[1]) / d21;
  const da3x = (P3[0] - P2[0]) / d32, da3y = (P3[1] - P2[1]) / d32;

  const b1x = ((t2 - t) * a1x + (t - t0) * a2x) / d20;
  const b1y = ((t2 - t) * a1y + (t - t0) * a2y) / d20;
  const b2x = ((t3 - t) * a2x + (t - t1) * a3x) / d31;
  const b2y = ((t3 - t) * a2y + (t - t1) * a3y) / d31;

  const db1x = (a2x - a1x) / d20 + ((t2 - t) * da1x + (t - t0) * da2x) / d20;
  const db1y = (a2y - a1y) / d20 + ((t2 - t) * da1y + (t - t0) * da2y) / d20;
  const db2x = (a3x - a2x) / d31 + ((t3 - t) * da2x + (t - t1) * da3x) / d31;
  const db2y = (a3y - a2y) / d31 + ((t3 - t) * da2y + (t - t1) * da3y) / d31;

  const cx = ((t2 - t) * b1x + (t - t1) * b2x) / d21;
  const cy = ((t2 - t) * b1y + (t - t1) * b2y) / d21;
  const dcx = (b2x - b1x) / d21 + ((t2 - t) * db1x + (t - t1) * db2x) / d21;
  const dcy = (b2y - b1y) / d21 + ((t2 - t) * db1y + (t - t1) * db2y) / d21;
  return [cx, cy, dcx, dcy];
}

/** Resample along the spline at constant speed by arc length; returns baseline states Array<[x, y, vx, vy]> (length T + 1). */
export function drawnBase(waypoints, speed, ts = TS) {
  if (!(speed > 0)) throw new Error(scenarioMsg('speedPositive'));
  const pts = dedupe(waypoints);
  if (pts.length < 2) throw new Error(scenarioMsg('minWaypoints'));
  const segs = buildSegments(pts);

  const us = [];
  const px = [];
  const py = [];
  for (let i = 0; i < segs.length; i++) {
    const seg = segs[i];
    const chord = Math.hypot(seg.P2[0] - seg.P1[0], seg.P2[1] - seg.P1[1]);
    const n = Math.min(Math.max(Math.ceil(chord / 1.0), 32), 20000);
    const limit = i < segs.length - 1 ? n : n + 1;
    for (let s = 0; s < limit; s++) {
      const frac = s / n;
      const t = seg.t1 + frac * (seg.t2 - seg.t1);
      const [cx, cy] = evalSeg(seg, t);
      us.push(i + frac);
      px.push(cx);
      py.push(cy);
    }
  }

  const N = us.length;
  const cum = new Float64Array(N);
  for (let i = 1; i < N; i++) {
    cum[i] = cum[i - 1] + Math.hypot(px[i] - px[i - 1], py[i] - py[i - 1]);
  }
  const L = cum[N - 1];
  const T = Math.floor(L / (speed * ts) + 1e-9);
  if (T < 1) {
    throw new Error(scenarioMsg('trackTooShort', { L: L.toFixed(1), step: (speed * ts).toFixed(1) }));
  }

  // Binary search equivalent to searchsorted(cum, s, side='right') - 1
  const out = new Array(T + 1);
  let loHint = 0;
  for (let k = 0; k <= T; k++) {
    const sk = k * speed * ts;
    let lo = loHint, hi = N;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (cum[mid] <= sk) lo = mid + 1;
      else hi = mid;
    }
    const j = Math.max(0, Math.min(lo - 1, N - 2));
    loHint = j;
    const denom = Math.max(cum[j + 1] - cum[j], 1e-300);
    const f = Math.max(0.0, Math.min(1.0, (sk - cum[j]) / denom));
    const uk = us[j] + f * (us[j + 1] - us[j]);
    const idx = Math.max(0, Math.min(Math.floor(uk), segs.length - 1));
    const seg = segs[idx];
    const t = seg.t1 + (uk - idx) * (seg.t2 - seg.t1);
    const [cx, cy, dcx, dcy] = evalSeg(seg, t);
    const dn = Math.max(Math.hypot(dcx, dcy), 1e-300);
    out[k] = [cx, cy, speed * (dcx / dn), speed * (dcy / dn)];
  }
  return out;
}

/* ---------------- Scenario specification normalization and validation ---------------- */

function _val(x, name, lo, hi, integer = false) {
  const v = Number(x);
  if (x === null || x === '' || !Number.isFinite(v)) {
    throw new Error(scenarioMsg('notNumber', { name, x }));
  }
  if (v < lo || v > hi) {
    throw new Error(scenarioMsg('outOfRange', { name, v, lo, hi }));
  }
  return integer ? Math.round(v) : v;
}

function _normCard(group, name, defs, given) {
  const g = given || {};
  if (typeof g !== 'object' || Array.isArray(g)) {
    throw new Error(scenarioMsg('cardDict', { name }));
  }
  const ct = cardText(group, name);
  const out = {};
  for (const [key, d] of Object.entries(defs.params)) {
    const v = g[key] !== undefined ? g[key] : d.default;
    const plab = (ct && ct.params && ct.params[key]) || key;
    if (d.kind === 'choice') {
      if (!d.options.includes(v)) {
        throw new Error(scenarioMsg('invalidChoice', { card: ct ? ct.label : name, param: plab, v }));
      }
      out[key] = v;
    } else if (v === null && d.nullable) {
      out[key] = null;
    } else {
      out[key] = _val(v, `${ct ? ct.label : name}.${plab}`, d.min, d.max, d.integer);
    }
  }
  if (name === 'time_varying' && (out.cq1 > out.cq0 || out.cr1 > out.cr0)) {
    throw new Error(scenarioMsg('cosAmpGtMean'));
  }
  return out;
}

export function normalize(spec) {
  const s = JSON.parse(JSON.stringify(DEFAULT_SPEC));
  const warnings = [];
  for (const [k, v] of Object.entries(spec || {})) {
    if (k in s) s[k] = JSON.parse(JSON.stringify(v));
  }
  if (s.mode !== 'drawn' && s.mode !== 'random_cv') {
    throw new Error(scenarioMsg('unknownMode', { mode: s.mode }));
  }
  s.speed = _val(s.speed, 'speed', 0.5, 200.0);
  s.T = _val(s.T, 'T', 10, MAX_T, true);
  s.process_nominal = Boolean(s.process_nominal);
  for (const key of ['x0_seed', 'traj_seed']) {
    s[key] = _val(s[key], key, 0, Number.MAX_SAFE_INTEGER, true);
  }
  let wp = s.waypoints;
  if (s.mode === 'drawn') {
    if (!Array.isArray(wp) || wp.length < 2) {
      throw new Error(scenarioMsg('needTwoFiniteWp'));
    }
    wp = wp.map((p) => {
      if (!Array.isArray(p) || p.length < 2) throw new Error(scenarioMsg('wpFormat'));
      const a = Number(p[0]), b = Number(p[1]);
      if (!Number.isFinite(a) || !Number.isFinite(b)) throw new Error(scenarioMsg('needTwoFiniteWp'));
      if (Math.abs(a) > 1e6 || Math.abs(b) > 1e6) throw new Error(scenarioMsg('wpBounds'));
      return [a, b];
    });
  }
  s.waypoints = wp;

  let noise = s.noise && typeof s.noise === 'object' ? s.noise : {};
  if ('preset' in noise) {
    const conv = _V1[noise.preset];
    if (!conv) throw new Error(scenarioMsg('unknownV1Preset', { p: noise.preset }));
    noise = { seed: noise.seed ?? 20261102, cards: conv({ ...(noise.params || {}) }) };
    warnings.push({ key: 'v1Warning' });
  }
  const rawCards = noise.cards !== undefined ? noise.cards : DEFAULT_SPEC.noise.cards;
  if (!rawCards || typeof rawCards !== 'object' || Array.isArray(rawCards)) {
    throw new Error(scenarioMsg('cardsDict'));
  }
  for (const k of Object.keys(rawCards)) {
    if (!(k in CARDS)) throw new Error(scenarioMsg('unknownCard', { k }));
  }
  const cards = {};
  for (const k of Object.keys(CARDS)) {
    if (k in rawCards) cards[k] = _normCard('noise', k, CARDS[k], rawCards[k]);
  }
  s.noise = {
    seed: _val(noise.seed ?? 20261102, 'noise.seed', 0, Number.MAX_SAFE_INTEGER, true),
    cards,
  };

  const rawFaults = s.faults || {};
  if (typeof rawFaults !== 'object' || Array.isArray(rawFaults)) {
    throw new Error(scenarioMsg('faultsDict'));
  }
  for (const k of Object.keys(rawFaults)) {
    if (!(k in FAULTS)) throw new Error(scenarioMsg('unknownFault', { k }));
  }
  const faults = {};
  for (const k of FAULT_ORDER) {
    if (k in rawFaults) faults[k] = _normCard('fault', k, FAULTS[k], rawFaults[k]);
  }
  s.faults = faults;

  const manual = [];
  (s.manual || []).forEach((item, i) => {
    const kind = item && item.type;
    if (kind === 'outlier') {
      manual.push({
        type: kind,
        k: _val(item.k, `manual[${i}].k`, 0, 1e7, true),
        sigma: _val(item.sigma ?? 30.0, `manual[${i}].sigma`, 0.0, 1e4),
        angle_deg: _val(item.angle_deg ?? 0.0, `manual[${i}].angle_deg`, -720, 720),
      });
    } else if (kind === 'bias') {
      const k0 = _val(item.k0, `manual[${i}].k0`, 0, 1e7, true);
      const k1 = _val(item.k1, `manual[${i}].k1`, 0, 1e7, true);
      manual.push({
        type: kind,
        k0: Math.min(k0, k1),
        k1: Math.max(k0, k1),
        bx_sigma: _val(item.bx_sigma ?? 3.0, `manual[${i}].bx_sigma`, -1e4, 1e4),
        by_sigma: _val(item.by_sigma ?? 3.0, `manual[${i}].by_sigma`, -1e4, 1e4),
      });
    } else if (kind === 'shock') {
      manual.push({
        type: kind,
        k: _val(item.k, `manual[${i}].k`, 0, 1e7, true),
        dv: _val(item.dv ?? 10.0, `manual[${i}].dv`, -1e3, 1e3),
        angle_deg: _val(item.angle_deg ?? 90.0, `manual[${i}].angle_deg`, -720, 720),
      });
    } else {
      throw new Error(scenarioMsg('unknownManual', { kind }));
    }
  });
  s.manual = manual;
  s.version = SPEC_VERSION;
  if (warnings.length) s._warnings = warnings;
  return s;
}

/** i-th Monte Carlo scenario spec: shifts noise seed by +i and x0 seed by +i, keeping everything else fixed. */
export function mcSpec(spec, i) {
  const s = JSON.parse(JSON.stringify(spec));
  s.noise.seed = Math.trunc(s.noise.seed) + i;
  s.x0_seed = Math.trunc(s.x0_seed) + i;
  return s;
}

/* ---------------- Scenario generation ---------------- */

function _shockVec(vx, vy, item) {
  const sp = Math.hypot(vx, vy);
  const hx = sp > 1e-9 ? vx / sp : 1.0;
  const hy = sp > 1e-9 ? vy / sp : 0.0;
  const a = (item.angle_deg * Math.PI) / 180.0;
  const ca = Math.cos(a), sa = Math.sin(a);
  return [item.dv * (hx * ca - hy * sa), item.dv * (hx * sa + hy * ca)];
}

function _resolveT(value, T) {
  return value === null || value === undefined ? ((T - 1) >> 1) : Math.trunc(value);
}

function _direction(card, rngFn) {
  if (card.dir === 'random') return rngFn().uniform(0.0, 2.0 * Math.PI);
  return (card.angle * Math.PI) / 180.0;
}

function _fmt(v) {
  return String(+Number(v).toPrecision(6));
}

export function composition(s, T = null, lang = getLang()) {
  const cf = dict(lang).compoFmt;
  const c = s.noise.cards;
  const tv = c.time_varying;
  const proc = [s.mode === 'random_cv' || s.process_nominal ? cf.procNominal : cf.procDrawn];
  const meas = [cf.measNominal + (c.correlated && c.correlated.rho_xy ? cf.measCorr({ v: _fmt(c.correlated.rho_xy) }) : '')];
  if (tv && tv.form === 'cos') {
    proc.push(cf.cosScale({ c0: _fmt(tv.cq0), c1: _fmt(tv.cq1) }));
    meas.push(cf.cosScale({ c0: _fmt(tv.cr0), c1: _fmt(tv.cr1) }));
  }
  if (c.proc_shock) proc.push(cf.shock({ p: _fmt(c.proc_shock.p), k: _fmt(c.proc_shock.kappa) }));
  if (c.meas_outlier) meas.push(cf.outlier({ p: _fmt(c.meas_outlier.p), k: _fmt(c.meas_outlier.kappa) }));
  if (c.student_t) {
    meas.push(cf.studentT({ nu: _fmt(c.student_t.nu) }));
    if (c.student_t.nu_proc > 0) proc.push(cf.studentT({ nu: _fmt(c.student_t.nu_proc) }));
  }
  if (c.correlated && c.correlated.rho_t) meas.push(cf.ar1({ r: _fmt(c.correlated.rho_t) }));
  if (tv && tv.form === 'range') meas.push(cf.range({ d0: _fmt(tv.d0) }));

  const offs = [];
  if (c.bias_step) {
    const b = c.bias_step;
    const ks = b.t_s === null ? (T === null ? cf.mid : _resolveT(null, T)) : b.t_s;
    offs.push(cf.biasStep({ ks, mag: _fmt(b.mag) }));
  }
  if (c.ghost) {
    const gh = c.ghost;
    offs.push(cf.ghost({ p: _fmt(gh.p_start), k: gh.k, amp: _fmt(gh.amp) }));
  }
  if (s.manual.length) offs.push(cf.manual({ n: s.manual.length }));

  const faults = [];
  for (const [name, f] of Object.entries(s.faults)) {
    const t = f.t === null ? (T === null ? cf.mid : _resolveT(null, T)) : f.t;
    const fText = cardText('fault', name, lang);
    faults.push(cf.fault({ label: fText ? fText.label : name, t, m: _fmt(f.m), c: 'c' in f ? _fmt(f.c) : null }));
  }
  const parts = [`${cf.secMeas}${meas.join(' → ')}`, `${cf.secProc}${proc.join(' → ')}`];
  if (offs.length) parts.push(cf.secOff + offs.join(' + '));
  if (faults.length) parts.push(cf.secFault + faults.join(' + '));
  return { meas, proc, offsets: offs, faults, text: parts.join(cf.sep) };
}

/** Format scenario warning list into localized text. */
export function formatWarnings(warnings, lang = getLang()) {
  return (warnings || []).map((w) => {
    if (typeof w === 'string') return w;
    const params = w.params ? { ...w.params } : {};
    if (w.faultName) {
      const ft = cardText('fault', w.faultName, lang);
      params.label = ft ? ft.label : w.faultName;
    }
    return scenarioMsg(w.key, params, lang);
  });
}

/** Normalized scenario spec -> truth, measurements, labels, fault events, and digest. */
export function generate(s) {
  const m = createTrackModel();
  const warnings = [...(s._warnings || [])];
  let base = null, T, x0;
  if (s.mode === 'drawn') {
    base = drawnBase(s.waypoints, s.speed);
    T = base.length - 1;
    if (T > MAX_T) throw new Error(scenarioMsg('trackTooLong', { T, max: MAX_T }));
    if (T < 10) throw new Error(scenarioMsg('trackUnderMin', { T }));
    x0 = Float64Array.from(base[0]);
  } else {
    T = s.T;
    x0 = new Float64Array(m.x0);
  }

  const cards = s.noise.cards;
  const seed = s.noise.seed;
  const tv = cards.time_varying;
  const cosine = !!tv && tv.form === 'cos';
  const st = cards.student_t;

  // ---- Process noise ----
  const g = new Float64Array(T);
  g.fill(1.0);
  const shock = new Uint8Array(T);
  if (cosine) {
    for (let k = 0; k < T; k++) g[k] *= tv.cq0 + tv.cq1 * Math.cos(Math.PI * (k + 1) / T);
  }
  if (cards.proc_shock) {
    const ps = cards.proc_shock;
    const r = streamRng(seed, 'proc_mix');
    for (let k = 0; k < T; k++) {
      if (r.random() < ps.p) {
        g[k] *= ps.kappa;
        shock[k] = 1;
      }
    }
  }
  if (st && st.nu_proc > 0) {
    const r = streamRng(seed, 't_proc');
    const shape = st.nu_proc / 2.0, scale = 2.0 / st.nu_proc;
    for (let k = 0; k < T; k++) {
      const lamP = r.gamma(shape, scale);
      g[k] /= lamP;
      if (1.0 / lamP >= 10.0) shock[k] = 1;
    }
  }

  const Lq = cholDense(m.Q0, 4);
  const rAlt = streamRng(seed, 'proc_alt');
  const rW = streamRng(s.traj_seed, 'w');
  const w = new Float64Array(T * 4);
  for (let k = 0; k < T; k++) {
    // Both substreams consume T x 4 draws in lockstep so toggling cards does not perturb other draws
    const a0 = rAlt.randn(), a1 = rAlt.randn(), a2 = rAlt.randn(), a3 = rAlt.randn();
    const w0 = rW.randn(), w1 = rW.randn(), w2 = rW.randn(), w3 = rW.randn();
    if (base !== null && !s.process_nominal && !shock[k]) continue;
    const e0 = shock[k] ? a0 : w0;
    const e1 = shock[k] ? a1 : w1;
    const e2 = shock[k] ? a2 : w2;
    const e3 = shock[k] ? a3 : w3;
    const sg = Math.sqrt(g[k]);
    const off = k * 4;
    for (let i = 0; i < 4; i++) {
      w[off + i] = sg * (Lq[i * 4] * e0 + Lq[i * 4 + 1] * e1 + Lq[i * 4 + 2] * e2 + Lq[i * 4 + 3] * e3);
    }
  }

  const manualShocks = new Map();
  for (const item of s.manual) {
    if (item.type === 'shock') {
      if (item.k >= T) {
        warnings.push({ key: 'warnShockOob', params: { k: item.k } });
        continue;
      }
      if (!manualShocks.has(item.k)) manualShocks.set(item.k, [item]);
      else manualShocks.get(item.k).push(item);
    }
  }

  const truth = new Float64Array(T * 4);
  const cur = new Float64Array(4);
  const nxt = new Float64Array(4);
  if (base === null) {
    cur.set(x0);
    for (let k = 0; k < T; k++) {
      matVec44(nxt, m.F, cur);
      const off = k * 4;
      for (let i = 0; i < 4; i++) cur[i] = nxt[i] + w[off + i];
      if (manualShocks.has(k)) {
        for (const item of manualShocks.get(k)) {
          const [dvx, dvy] = _shockVec(cur[2], cur[3], item);
          cur[2] += dvx; cur[3] += dvy;
        }
      }
      truth.set(cur, off);
    }
  } else {
    cur.fill(0);
    for (let k = 0; k < T; k++) {
      matVec44(nxt, m.F, cur);
      const off = k * 4;
      for (let i = 0; i < 4; i++) cur[i] = nxt[i] + w[off + i];
      const bk = base[k + 1];
      if (manualShocks.has(k)) {
        for (const item of manualShocks.get(k)) {
          const [dvx, dvy] = _shockVec(bk[2] + cur[2], bk[3] + cur[3], item);
          cur[2] += dvx; cur[3] += dvy;
        }
      }
      for (let i = 0; i < 4; i++) truth[off + i] = bk[i] + cur[i];
    }
  }

  // ---- Measurement noise ----
  const corr = cards.correlated || {};
  const rhoT = corr.rho_t ?? 0.0;
  const rhoXy = corr.rho_xy ?? 0.0;
  const sr0 = Math.sqrt(m.R0[0]), sr1 = Math.sqrt(m.R0[3]);
  const Rcorr = new Float64Array([
    sr0 * sr0, sr0 * sr1 * rhoXy,
    sr0 * sr1 * rhoXy, sr1 * sr1,
  ]);
  const Lr = cholDense(Rcorr, 2);

  const h = new Float64Array(T);
  h.fill(1.0);
  const outlier = new Uint8Array(T);
  if (cosine) {
    for (let k = 0; k < T; k++) h[k] *= tv.cr0 + tv.cr1 * Math.cos(Math.PI * (k + 1) / T);
  }
  if (cards.meas_outlier) {
    const mo = cards.meas_outlier;
    const r = streamRng(seed, 'meas_mix');
    for (let k = 0; k < T; k++) {
      if (r.random() < mo.p) {
        h[k] *= mo.kappa;
        outlier[k] = 1;
      }
    }
  }
  if (st) {
    const r = streamRng(seed, 't_meas');
    const shape = st.nu / 2.0, scale = 2.0 / st.nu;
    for (let k = 0; k < T; k++) {
      const lam = r.gamma(shape, scale);
      h[k] /= lam;
      if (1.0 / lam >= 10.0) outlier[k] = 1;
    }
  }

  const rV = streamRng(seed, 'v');
  const z = new Float64Array(T * 2);
  let vxPrev = 0.0, vyPrev = 0.0;
  const rangeScale = !!tv && tv.form === 'range';
  for (let k = 0; k < T; k++) {
    const n0 = rV.randn(), n1 = rV.randn();
    const sh = Math.sqrt(h[k]);
    const ex = sh * (Lr[0] * n0);
    const ey = sh * (Lr[2] * n0 + Lr[3] * n1);
    let vx = ex, vy = ey;
    if (rhoT !== 0.0) {
      vx = rhoT * vxPrev + ex;
      vy = rhoT * vyPrev + ey;
      vxPrev = vx; vyPrev = vy;
    }
    const tx = truth[k * 4], ty = truth[k * 4 + 1];
    if (rangeScale) {
      const sc = 1.0 + Math.hypot(tx, ty) / tv.d0;
      vx *= sc; vy *= sc;
    }
    z[k * 2] = tx + vx;
    z[k * 2 + 1] = ty + vy;
  }

  // ---- Additive bias / shift ----
  const bias = new Uint8Array(T);
  if (cards.bias_step) {
    const bs = cards.bias_step;
    const ks = _resolveT(bs.t_s, T);
    if (ks >= T) {
      warnings.push({ key: 'warnBiasOob', params: { k: ks } });
    } else {
      const a = _direction(bs, () => streamRng(seed, 'bias'));
      const bx = bs.mag * SIGMA_R * Math.cos(a);
      const by = bs.mag * SIGMA_R * Math.sin(a);
      for (let k = ks; k < T; k++) {
        z[k * 2] += bx;
        z[k * 2 + 1] += by;
        bias[k] = 1;
      }
    }
  }

  const ghost = new Uint8Array(T);
  if (cards.ghost) {
    const gh = cards.ghost;
    const r = streamRng(seed, 'ghost');
    const phi = r.uniform(0.0, 2.0 * Math.PI);
    const gx = gh.amp * Math.cos(phi);
    const gy = gh.amp * Math.sin(phi);
    let left = 0;
    for (let k = 0; k < T; k++) {
      const u = r.random();
      if (left === 0 && u < gh.p_start) left = Math.trunc(gh.k);
      if (left > 0) {
        ghost[k] = 1;
        outlier[k] = 1;
        z[k * 2] += gx;
        z[k * 2 + 1] += gy;
        left--;
      }
    }
  }

  // ---- Manual injections (final layer) ----
  const manualOutlier = new Uint8Array(T);
  for (const item of s.manual) {
    if (item.type === 'outlier') {
      if (item.k >= T) {
        warnings.push({ key: 'warnOutlierOob', params: { k: item.k } });
        continue;
      }
      const a = (item.angle_deg * Math.PI) / 180.0;
      z[item.k * 2] += item.sigma * SIGMA_R * Math.cos(a);
      z[item.k * 2 + 1] += item.sigma * SIGMA_R * Math.sin(a);
      outlier[item.k] = 1;
      manualOutlier[item.k] = 1;
    } else if (item.type === 'bias') {
      const k0 = item.k0, kk = Math.min(item.k1, T - 1);
      if (k0 >= T) {
        warnings.push({ key: 'warnManualBiasOob', params: { k: k0 } });
        continue;
      }
      const bx = item.bx_sigma * SIGMA_R, by = item.by_sigma * SIGMA_R;
      for (let k = k0; k <= kk; k++) {
        z[k * 2] += bx;
        z[k * 2 + 1] += by;
        bias[k] = 1;
      }
    }
  }

  // ---- Filter faults ----
  const faults = [];
  FAULT_ORDER.forEach((name, i) => {
    if (!(name in s.faults)) return;
    const f = s.faults[name];
    const t = _resolveT(f.t, T);
    if (t >= T - 1) {
      warnings.push({ key: 'warnFaultOob', faultName: name, params: { t, maxT: T - 1 } });
      return;
    }
    const a = _direction(f, () => streamRng(seed, `fault${i}`));
    faults.push({
      name,
      t,
      shift: [f.m * SIGMA_R * Math.cos(a), f.m * SIGMA_R * Math.sin(a)],
      scale: Number(f.c ?? 1.0),
    });
  });

  const proc = new Uint8Array(shock);
  const manualShockMask = new Uint8Array(T);
  for (const k of manualShocks.keys()) {
    proc[k] = 1;
    manualShockMask[k] = 1;
  }
  const faultMask = new Uint8Array(T);
  for (const f of faults) faultMask[f.t] = 1;

  // Initial estimate x0_hat = x0 + chol(P0) * eps
  const erng = createRng([BigInt(Math.trunc(s.x0_seed)), TAG_X0]);
  const Lp = cholDense(m.P0, 4);
  const e0 = erng.randn(), e1 = erng.randn(), e2 = erng.randn(), e3 = erng.randn();
  const x0Hat = new Float64Array(4);
  for (let i = 0; i < 4; i++) {
    x0Hat[i] = x0[i] + Lp[i * 4] * e0 + Lp[i * 4 + 1] * e1 + Lp[i * 4 + 2] * e2 + Lp[i * 4 + 3] * e3;
  }

  const farr = new Float64Array(faults.length * 4);
  faults.forEach((f, idx) => {
    farr[idx * 4] = f.t;
    farr[idx * 4 + 1] = f.shift[0];
    farr[idx * 4 + 2] = f.shift[1];
    farr[idx * 4 + 3] = f.scale;
  });

  const specClean = {};
  for (const [k, v] of Object.entries(s)) {
    if (!k.startsWith('_')) specClean[k] = v;
  }

  return {
    spec: specClean,
    T,
    Ts: TS,
    x0,
    x0_hat: x0Hat,
    truth,
    z,
    base,
    model: m,
    labels: {
      outlier,
      proc,
      ghost,
      bias,
      fault: faultMask,
      manual_outlier: manualOutlier,
      manual_shock: manualShockMask,
    },
    faults,
    warnings,
    digest: digestFloat64Arrays(truth, z, x0Hat, farr),
    composition: composition(s, T),
  };
}

/** Normalize and generate a scenario (matches demo/scenario.py build). */
export function buildScenario(spec) {
  return generate(normalize(spec));
}

function maskIndices(mask) {
  const out = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) out.push(i);
  return out;
}

/** Convert to a plain JSON view for the frontend UI (schema matches demo/scenario.py public()). */
export function publicScenario(sc) {
  const T = sc.T;
  const truth = new Array(T);
  const z = new Array(T);
  for (let k = 0; k < T; k++) {
    truth[k] = [sc.truth[k * 4], sc.truth[k * 4 + 1], sc.truth[k * 4 + 2], sc.truth[k * 4 + 3]];
    z[k] = [sc.z[k * 2], sc.z[k * 2 + 1]];
  }
  const labels = {};
  for (const [k, mask] of Object.entries(sc.labels)) labels[k] = maskIndices(mask);
  return {
    spec: sc.spec,
    T,
    Ts: sc.Ts,
    digest: sc.digest,
    warnings: sc.warnings,
    x0: Array.from(sc.x0),
    x0_hat: Array.from(sc.x0_hat),
    truth,
    z,
    base: sc.base ? sc.base.map((p) => [p[0], p[1]]) : null,
    labels,
    faults: sc.faults,
    composition: sc.composition,
    nominal: {
      q: sc.model.q,
      r: sc.model.r,
      sigma_r: SIGMA_R,
      Ts: TS,
      P0_diag: [sc.model.P0[0], sc.model.P0[5], sc.model.P0[10], sc.model.P0[15]],
    },
  };
}
