/**
 * Nominal Kalman filter (mirrors c/src/policykf_kf.c and policykf_bench.baselines.bayes_ref kf_nominal).
 */

import { indexFaults, normalizeZ } from '../model.js';
import { createKfTmp, kfMeasUpdate, kfTimeUpdate, symmetrize44 } from '../mat.js';

/**
 * Run the nominal KF on measurement sequence z.
 * @param {object} model  trackset() model
 * @param {Float64Array|Array} z  measurement sequence [T, 2] or flat length 2*T
 * @param {Float64Array|Array} x0Hat  initial state estimate [4]
 * @param {object} [opts]  { faults: [{ t, shift: [dx, dy], scale }] }
 */
export function runKF(model, z, x0Hat, opts = {}) {
  const { zFlat, T } = normalizeZ(z);
  const faultMap = indexFaults(opts.faults);

  const x = Float64Array.from(x0Hat);
  const P = new Float64Array(model.P0);
  const xk1k = new Float64Array(4);
  const Pk1k = new Float64Array(16);
  const FP = new Float64Array(16);
  const tmp = createKfTmp();

  const xs = new Float64Array(T * 4);
  const Ps = new Float64Array(T * 16);

  for (let k = 0; k < T; k++) {
    kfTimeUpdate(xk1k, Pk1k, x, P, model.F, model.Q0, FP);
    kfMeasUpdate(x, P, xk1k, Pk1k, model.H, model.R0, zFlat[2 * k], zFlat[2 * k + 1], tmp);
    symmetrize44(P);

    if (faultMap && faultMap.has(k)) {
      for (const ev of faultMap.get(k)) {
        if (ev.dx !== 0 || ev.dy !== 0 || ev.scale !== 1) {
          x[0] += ev.dx;
          x[1] += ev.dy;
          for (let i = 0; i < 16; i++) P[i] *= ev.scale;
        }
      }
    }

    xs.set(x, k * 4);
    Ps.set(P, k * 16);
  }

  return { x: xs, P: Ps };
}
