/**
 * Monte Carlo statistics (mirrors demo/stats.py):
 * per-run RMSE boxplots, per-step position-error ECDF, error quantile bands over time,
 * accuracy-vs-runtime tradeoff, and E8 fault recovery steps.
 */

import { DIVERGE_M, TAIL } from './metrics.js';

const ECDF_POINTS = 240;

/** Lower order statistic x_(ceil(q*n)); non-finite values are sorted as +Infinity. */
export function quantile(values, q) {
  const n = values.length;
  if (n === 0) return NaN;
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = Number.isFinite(values[i]) ? values[i] : Infinity;
  v.sort();
  return v[Math.max(Math.ceil(q * n), 1) - 1];
}

function medianNumpy(values) {
  const n = values.length;
  if (n === 0) return NaN;
  const v = Float64Array.from(values).sort();
  const mid = n >> 1;
  return n % 2 === 1 ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

function perRun(err2List, T) {
  const N = err2List.length;
  const rmse = new Float64Array(N);
  const tail50 = new Float64Array(N);
  const finite = new Uint8Array(N);
  const divergent = new Uint8Array(N);
  const tailStart = Math.max(0, T - TAIL);

  for (let i = 0; i < N; i++) {
    const e2 = err2List[i];
    let fin = true;
    let sum = 0.0;
    for (let k = 0; k < T; k++) {
      if (!Number.isFinite(e2[k])) { fin = false; break; }
      sum += e2[k];
    }
    finite[i] = fin ? 1 : 0;
    rmse[i] = fin ? Math.sqrt(sum / T) : Infinity;
    let tSum = 0.0;
    for (let k = tailStart; k < T; k++) tSum += e2[k];
    const tRmse = Math.sqrt(tSum / (T - tailStart));
    tail50[i] = tRmse;
    divergent[i] = (!fin || !Number.isFinite(tRmse) || tRmse > DIVERGE_M) ? 1 : 0;
  }
  return { rmse, tail50, finite, divergent };
}

function boxStats(values) {
  const fin = [];
  for (let i = 0; i < values.length; i++) {
    if (Number.isFinite(values[i])) fin.push(values[i]);
  }
  const out = { n: values.length, n_finite: fin.length };
  if (fin.length === 0) {
    return { ...out, q1: null, med: null, q3: null, p5: null, p95: null, outliers: [] };
  }
  const fArr = Float64Array.from(fin).sort();
  const qAt = (p) => fArr[Math.max(Math.ceil(p * fArr.length), 1) - 1];
  const p5 = qAt(0.05), q1 = qAt(0.25), med = qAt(0.5), q3 = qAt(0.75), p95 = qAt(0.95);
  let outl = [];
  for (let i = 0; i < fArr.length; i++) {
    if (fArr[i] < p5 || fArr[i] > p95) outl.push(fArr[i]);
  }
  if (outl.length > 400) {
    const sub = new Array(400);
    for (let i = 0; i < 400; i++) sub[i] = outl[Math.floor((i * (outl.length - 1)) / 399)];
    outl = sub;
  }
  return { ...out, p5, q1, med, q3, p95, outliers: outl, min: fArr[0], max: fArr[fArr.length - 1] };
}

function ecdfGrid(errMap) {
  let lo = Infinity, hi = 0.0;
  for (const list of Object.values(errMap)) {
    for (const arr of list) {
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        if (Number.isFinite(v) && v > 0) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
    }
  }
  if (!Number.isFinite(lo)) { lo = 0.1; hi = 100.0; }
  lo = Math.max(lo, 1e-3);
  hi = Math.max(Math.min(hi, 1e9), lo * 10);
  const logLo = Math.log(lo), logHi = Math.log(hi);
  const grid = new Array(ECDF_POINTS);
  for (let i = 0; i < ECDF_POINTS; i++) {
    grid[i] = Math.exp(logLo + (logHi - logLo) * (i / (ECDF_POINTS - 1)));
  }
  return grid;
}

function ecdfValues(errList, grid) {
  const N = errList.length;
  const T = errList[0].length;
  const all = new Float64Array(N * T);
  let off = 0;
  for (let i = 0; i < N; i++) {
    const a = errList[i];
    for (let k = 0; k < T; k++) all[off++] = Number.isFinite(a[k]) ? a[k] : Infinity;
  }
  all.sort();
  const total = Math.max(all.length, 1);
  const out = new Array(grid.length);
  let idx = 0;
  for (let g = 0; g < grid.length; g++) {
    const thr = grid[g];
    while (idx < all.length && all[idx] <= thr) idx++;
    out[g] = idx / total;
  }
  return out;
}

function timeBands(errList, T) {
  const N = errList.length;
  const q25 = new Array(T);
  const q50 = new Array(T);
  const q75 = new Array(T);
  const col = new Float64Array(N);
  const i25 = Math.max(Math.ceil(0.25 * N), 1) - 1;
  const i50 = Math.max(Math.ceil(0.50 * N), 1) - 1;
  const i75 = Math.max(Math.ceil(0.75 * N), 1) - 1;

  for (let k = 0; k < T; k++) {
    for (let i = 0; i < N; i++) {
      const v = errList[i][k];
      col[i] = Number.isFinite(v) ? v : Infinity;
    }
    col.sort();
    q25[k] = Number.isFinite(col[i25]) ? col[i25] : null;
    q50[k] = Number.isFinite(col[i50]) ? col[i50] : null;
    q75[k] = Number.isFinite(col[i75]) ? col[i75] : null;
  }
  return { q25, q50, q75 };
}

/** E8 recovery steps: delta is paired excess squared error (m^2) for k = t..t+W; returns W + 1 if unrecovered. */
export function recoverySteps(delta) {
  const W = delta.length - 1;
  let peak = 0, pVal = -Infinity;
  for (let k = 0; k < delta.length; k++) {
    if (!Number.isFinite(delta[k])) return W + 1;
    if (delta[k] > pVal) { pVal = delta[k]; peak = k; }
  }
  const thr = 0.1 * pVal;
  for (let k = peak + 1; k < delta.length - 2; k++) {
    if (delta[k] <= thr && delta[k + 1] <= thr && delta[k + 2] <= thr) return k;
  }
  return W + 1;
}

export function recoveryStats(err2PushList, err2BaseList, t) {
  const N = err2PushList.length;
  const T = err2PushList[0].length;
  const W = Math.min(100, T - 1 - t);
  const len = W + 1;
  const ks = new Array(N);
  const peaks = new Float64Array(N);
  const curveSum = new Float64Array(len);
  let unrec = 0;

  for (let i = 0; i < N; i++) {
    const ep = err2PushList[i], eb = err2BaseList[i];
    const delta = new Float64Array(len);
    let pk = -Infinity;
    for (let j = 0; j < len; j++) {
      const d = ep[t + j] - eb[t + j];
      delta[j] = d;
      curveSum[j] += d;
      const df = Number.isFinite(d) ? d : Infinity;
      if (df > pk) pk = df;
    }
    const step = recoverySteps(delta);
    ks[i] = step;
    if (step > W) unrec++;
    peaks[i] = pk;
  }

  const curve = new Array(len);
  for (let j = 0; j < len; j++) {
    const c = N > 0 ? curveSum[j] / N : 0;
    curve[j] = Number.isFinite(c) ? c : null;
  }
  const peakMed = N > 0 ? quantile(peaks, 0.5) : null;
  return {
    t,
    W,
    n: N,
    steps: ks,
    unrecovered: unrec,
    unrecovered_rate: N > 0 ? unrec / N : 0,
    median: medianNumpy(ks),
    p95: quantile(ks, 0.95),
    peak_median: peakMed !== null && Number.isFinite(peakMed) ? peakMed : null,
    curve,
  };
}

/** Summarize Monte Carlo statistics across all methods (schema matches demo/stats.py summarize()). */
export function summarize(err2Map, msPerStep, err2BaseMap = null, faultT = null) {
  const errMap = {};
  let T = 0;
  for (const [k, list] of Object.entries(err2Map)) {
    T = list[0].length;
    errMap[k] = list.map((e2) => {
      const e = new Float64Array(T);
      for (let i = 0; i < T; i++) e[i] = Number.isFinite(e2[i]) ? Math.sqrt(e2[i]) : Infinity;
      return e;
    });
  }
  const grid = ecdfGrid(errMap);
  const out = { grid, methods: {} };

  for (const [k, e2List] of Object.entries(err2Map)) {
    const runs = perRun(e2List, T);
    const n = e2List.length;
    const eList = errMap[k];
    const flatE = new Float64Array(n * T);
    for (let i = 0; i < n; i++) flatE.set(eList[i], i * T);

    let nDiv = 0, nNonFin = 0;
    const rmseOut = new Array(n);
    for (let i = 0; i < n; i++) {
      if (runs.divergent[i]) nDiv++;
      if (!runs.finite[i]) nNonFin++;
      rmseOut[i] = Number.isFinite(runs.rmse[i]) ? runs.rmse[i] : null;
    }

    const row = {
      n,
      rmse: rmseOut,
      n_divergent: nDiv,
      n_nonfinite: nNonFin,
      box: boxStats(n > 1 ? runs.rmse : eList[0]),
      box_kind: n > 1 ? 'rmse' : 'step',
      rmse_median: quantile(runs.rmse, 0.5),
      rmse_q1: quantile(runs.rmse, 0.25),
      rmse_q3: quantile(runs.rmse, 0.75),
      ecdf: ecdfValues(eList, grid),
      p95: quantile(flatE, 0.95),
      p99: quantile(flatE, 0.99),
      bands: timeBands(eList, T),
      ms_per_step: msPerStep[k] ?? null,
    };
    if (err2BaseMap && faultT !== null && faultT !== undefined && err2BaseMap[k]) {
      row.recovery = recoveryStats(e2List, err2BaseMap[k], faultT);
    }
    for (const key of ['rmse_median', 'rmse_q1', 'rmse_q3', 'p95', 'p99']) {
      if (row[key] !== null && !Number.isFinite(row[key])) row[key] = null;
    }
    out.methods[k] = row;
  }
  return out;
}
