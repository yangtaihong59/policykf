/**
 * 2-D constant-velocity (CV) tracking model and input normalization (mirrors
 * policykf.datagen.model.trackset and c/src/policykf_model.c).
 *
 * State x = [p_x, p_y, v_x, v_y]^T, measurement z = [p_x, p_y]^T.
 * Nominal defaults: q = 0.5, r = 100 (sigma_R = 10 m), T_s = 1 s,
 * P0 = diag(1e4, 1e4, 100, 100), x0 = [0, 0, 10, 10].
 */

export const TS = 1.0;
export const NOMINAL_Q = 0.5;
export const NOMINAL_R = 100.0;
export const SIGMA_R = Math.sqrt(NOMINAL_R); // 10 m

/** Construct the standard trackset() nominal CV model (all Float64Array, row-major). */
export function createTrackModel(q = NOMINAL_Q, r = NOMINAL_R, Ts = TS) {
  const F = new Float64Array([
    1, 0, Ts, 0,
    0, 1, 0, Ts,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  const H = new Float64Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
  ]);
  const q11 = q * Ts * Ts * Ts / 3;
  const q12 = q * Ts * Ts / 2;
  const q22 = q * Ts;
  const Q0 = new Float64Array([
    q11, 0, q12, 0,
    0, q11, 0, q12,
    q12, 0, q22, 0,
    0, q12, 0, q22,
  ]);
  const R0 = new Float64Array([
    r, 0,
    0, r,
  ]);
  const P0 = new Float64Array([
    1e4, 0, 0, 0,
    0, 1e4, 0, 0,
    0, 0, 100, 0,
    0, 0, 0, 100,
  ]);
  const x0 = new Float64Array([0, 0, 10, 10]);
  return { F, H, Q0, R0, P0, x0, Ts, q, r, nx: 4, nz: 2 };
}

/** Normalize a measurement sequence into compact Float64Array(2 * T) and step count T. */
export function normalizeZ(z) {
  if (z instanceof Float64Array) {
    return { zFlat: z, T: z.length >> 1 };
  }
  const T = z.length;
  const zFlat = new Float64Array(T * 2);
  for (let k = 0; k < T; k++) {
    zFlat[2 * k] = z[k][0];
    zFlat[2 * k + 1] = z[k][1];
  }
  return { zFlat, T };
}

/** Index fault events by time step: returns Map<t, Array<{dx, dy, scale}>>. */
export function indexFaults(faults) {
  if (!faults || faults.length === 0) return null;
  const map = new Map();
  for (const f of faults) {
    const t = f.t | 0;
    const item = {
      dx: Number(f.shift[0]),
      dy: Number(f.shift[1]),
      scale: Number(f.scale ?? 1.0),
    };
    if (!map.has(t)) map.set(t, [item]);
    else map.get(t).push(item);
  }
  return map;
}
