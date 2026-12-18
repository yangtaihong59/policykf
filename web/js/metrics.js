/**
 * Per-trajectory evaluation metrics (mirrors demo/metrics.py).
 *
 * Divergence definition: non-finite values, or tail-50 position RMSE > 100 m.
 * P95 is the ceil(0.95 * T)-th order statistic of per-step position error.
 */

export const TAIL = 50;
export const DIVERGE_M = 100.0;

/**
 * Compute per-step position errors and summary metrics for one trajectory.
 * @param {Float64Array} xFlat      [T*4] state estimates
 * @param {Float64Array} truthFlat  [T*4] ground-truth states
 * @param {Float64Array|null} PFlat [T*16] covariances (optional, checked for finiteness)
 */
export function trajectoryMetrics(xFlat, truthFlat, PFlat = null) {
  const T = truthFlat.length >> 2;
  const err2 = new Float64Array(T);
  const err = new Float64Array(T);
  let finite = true;
  let sumAll = 0.0;
  let maxErr = 0.0;

  for (let k = 0; k < T; k++) {
    const off = k * 4;
    const x0 = xFlat[off], x1 = xFlat[off + 1], x2 = xFlat[off + 2], x3 = xFlat[off + 3];
    if (!Number.isFinite(x0) || !Number.isFinite(x1) || !Number.isFinite(x2) || !Number.isFinite(x3)) {
      finite = false;
    }
    const dx = truthFlat[off] - x0;
    const dy = truthFlat[off + 1] - x1;
    const e2 = dx * dx + dy * dy;
    err2[k] = e2;
    const e = Math.sqrt(e2);
    err[k] = e;
    if (!Number.isFinite(e2)) finite = false;
    else {
      sumAll += e2;
      if (e > maxErr) maxErr = e;
    }
  }

  if (finite && PFlat) {
    for (let k = 0; k < T; k++) {
      const pOff = k * 16;
      if (!Number.isFinite(PFlat[pOff]) || !Number.isFinite(PFlat[pOff + 1]) || !Number.isFinite(PFlat[pOff + 5])) {
        finite = false;
        break;
      }
    }
  }

  const tailStart = Math.max(0, T - TAIL);
  let tailSum = 0.0;
  for (let k = tailStart; k < T; k++) tailSum += err2[k];
  const tail50 = Math.sqrt(tailSum / (T - tailStart));
  const divergent = !finite || !Number.isFinite(tail50) || tail50 > DIVERGE_M;

  let rmse = null, p95 = null, max = null;
  if (finite) {
    rmse = Math.sqrt(sumAll / T);
    const sorted = Float64Array.from(err).sort();
    p95 = sorted[Math.max(Math.ceil(0.95 * T), 1) - 1];
    max = maxErr;
  }

  return {
    metrics: {
      rmse,
      p95,
      max,
      tail50: Number.isFinite(tail50) ? tail50 : null,
      divergent,
      finite,
    },
    err,
    err2,
  };
}

/** Extract position covariance blocks [P00, P01, P11] from flat [T*16] array (for 95% canvas ellipses). */
export function extractPpos(PFlat) {
  const T = PFlat.length >> 4;
  const out = new Array(T);
  for (let k = 0; k < T; k++) {
    const o = k * 16;
    const a = PFlat[o], b = PFlat[o + 1], c = PFlat[o + 5];
    out[k] = [
      Number.isFinite(a) ? a : null,
      Number.isFinite(b) ? b : null,
      Number.isFinite(c) ? c : null,
    ];
  }
  return out;
}

/** Convert a flat typed array into a nested 2-D array (mapping non-finite values to null for frontend rendering). */
export function flatTo2D(arr, cols) {
  const rows = arr.length / cols;
  const out = new Array(rows);
  for (let i = 0; i < rows; i++) {
    const row = new Array(cols);
    const off = i * cols;
    for (let j = 0; j < cols; j++) {
      const v = arr[off + j];
      row[j] = Number.isFinite(v) ? v : null;
    }
    out[i] = row;
  }
  return out;
}

export function finiteOrNull(arr) {
  const out = new Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = Number.isFinite(arr[i]) ? arr[i] : null;
  return out;
}
