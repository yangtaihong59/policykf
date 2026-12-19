/**
 * ASTF (Huang et al.: KL adaptive Student-t filter new_stkf + match_1, author default parameters;
 * mirrors c/src/policykf_astf.c and policykf_bench/baselines/stkf.py).
 */

import { indexFaults, normalizeZ } from '../model.js';
import {
  matInv22, matMul24_24t, matMul24_44, matMul42_22, matMul42_42t,
  matMul44_24t, matMul44_44, matMul44_44t, matRdiv42_22, matRdiv44_44,
  matTrace44, matVec24, matVec42, matVec44, vecMat22, vecNorm4,
} from '../mat.js';

/** match_1: KL-match a Student-t scale matrix from dof v1 to dof v2. */
function match1(Sigma2, Sigma1, v1, v2, Nm, sigma1Buf, Sigma20, X44) {
  const c0 = ((v2 - 2) * v1) / ((v1 - 2) * v2);
  for (let i = 0; i < 16; i++) Sigma2[i] = c0 * Sigma1[i];
  const c1 = v1 / (v1 - 2);
  for (let i = 0; i < 16; i++) sigma1Buf[i] = c1 * Sigma1[i];

  for (let it = 1; it <= Nm; it++) {
    Sigma20.set(Sigma2);
    matRdiv44_44(X44, sigma1Buf, Sigma2);
    const tr = matTrace44(X44);
    const ci = ((v1 + tr) / (v1 + 4)) * ((v1 - 2) / v1);
    const sc = ci * (v2 + 4) / (v2 + tr);
    for (let i = 0; i < 16; i++) Sigma2[i] = sc * sigma1Buf[i];

    let same = true;
    for (let i = 0; i < 16; i++) {
      if (!(Sigma2[i] - Sigma20[i] === 0)) { same = false; break; }
    }
    if (same) break;
  }
}

/**
 * Run ASTF (new_stkf; default parameters: v=5, N=50, tau=0.15, lambda=0.15, Nm=100).
 */
export function runASTF(model, z, x0Hat, opts = {}) {
  const v = opts.v ?? 5.0;
  const N = opts.N ?? 50;
  const tau = opts.tau ?? 0.15;
  const lambda = opts.lambda ?? 0.15;
  const Nm = opts.Nm ?? 100;

  const { zFlat, T } = normalizeZ(z);
  const faultMap = indexFaults(opts.faults);

  const F = model.F, H = model.H, Q = model.Q0, R0 = model.R0;
  const x = Float64Array.from(x0Hat);
  const P = new Float64Array(model.P0);

  const xkk1 = new Float64Array(4);
  const PsBuf = new Float64Array(16);
  const FP = new Float64Array(16);
  const Pkk1 = new Float64Array(16);
  const Pkk1_0 = new Float64Array(16);
  const xkkI = new Float64Array(4);
  const dx = new Float64Array(4);
  const Ak = new Float64Array(16);
  const rVec = new Float64Array(2);
  const HP = new Float64Array(8);
  const HPH = new Float64Array(4);
  const Bk = new Float64Array(4);
  const R = new Float64Array(4);
  const zkk1 = new Float64Array(2);
  const HPk = new Float64Array(8);
  const Pzz = new Float64Array(4);
  const Pxz = new Float64Array(8);
  const W = new Float64Array(8);
  const nu = new Float64Array(2);
  const Wnu = new Float64Array(4);
  const Si = new Float64Array(4);
  const nuS = new Float64Array(2);
  const WS = new Float64Array(8);
  const WSW = new Float64Array(16);
  const Sigma2 = new Float64Array(16);
  const sigma1Buf = new Float64Array(16);
  const Sigma20 = new Float64Array(16);
  const X44 = new Float64Array(16);

  const xs = new Float64Array(T * 4);
  const Ps = new Float64Array(T * 16);

  const cs = (v - 2) / v;
  const finalSc = v / (v - 2);

  for (let k = 0; k < T; k++) {
    const z0 = zFlat[2 * k], z1 = zFlat[2 * k + 1];

    // Time update
    matVec44(xkk1, F, x);
    for (let i = 0; i < 16; i++) PsBuf[i] = cs * P[i];
    matMul44_44(FP, F, PsBuf);
    matMul44_44t(Pkk1, FP, F);
    for (let i = 0; i < 16; i++) {
      Pkk1[i] += Q[i];
      Pkk1_0[i] = Pkk1[i];
    }

    // Measurement update initialization
    x.set(xkk1);
    P.set(Pkk1);
    let vvv = v;

    for (let it = 1; it <= N; it++) {
      xkkI.set(x);

      const c1 = vvv / (vvv - 2);
      for (let i = 0; i < 4; i++) dx[i] = x[i] - xkk1[i];
      for (let i = 0; i < 4; i++)
        for (let j = 0; j < 4; j++) Ak[i * 4 + j] = c1 * P[i * 4 + j] + dx[i] * dx[j];

      matVec24(rVec, H, x);
      rVec[0] = z0 - rVec[0];
      rVec[1] = z1 - rVec[1];
      matMul24_44(HP, H, P);
      matMul24_24t(HPH, HP, H);
      for (let i = 0; i < 2; i++)
        for (let j = 0; j < 2; j++) Bk[i * 2 + j] = rVec[i] * rVec[j] + c1 * HPH[i * 2 + j];

      const c2 = (vvv - 2) / vvv;
      const ct = tau * c2;
      for (let i = 0; i < 16; i++) Pkk1[i] = (1 - tau) * Pkk1_0[i] + ct * Ak[i];
      const cl = lambda * c2;
      for (let i = 0; i < 4; i++) R[i] = (1 - lambda) * R0[i] + cl * Bk[i];

      // Student-t posterior
      matVec24(zkk1, H, xkk1);
      matMul24_44(HPk, H, Pkk1);
      matMul24_24t(Pzz, HPk, H);
      for (let i = 0; i < 4; i++) Pzz[i] += R[i];
      matMul44_24t(Pxz, Pkk1, H);
      matRdiv42_22(W, Pxz, Pzz);

      nu[0] = z0 - zkk1[0];
      nu[1] = z1 - zkk1[1];
      matVec42(Wnu, W, nu);
      for (let i = 0; i < 4; i++) x[i] = xkk1[i] + Wnu[i];

      matInv22(Si, Pzz);
      vecMat22(nuS, nu, Si);
      const deta2 = nuS[0] * nu[0] + nuS[1] * nu[1];

      matMul42_22(WS, W, Pzz);
      matMul42_42t(WSW, WS, W);
      const sc = (v + deta2) / (v + 2);
      for (let i = 0; i < 16; i++) P[i] = sc * (Pkk1[i] - WSW[i]);
      vvv = v + 2;

      for (let i = 0; i < 4; i++) dx[i] = x[i] - xkkI[i];
      const td = vecNorm4(dx) / vecNorm4(x);
      if (td <= 1e-16) break;
    }

    // KL matching
    match1(Sigma2, P, vvv, v, Nm, sigma1Buf, Sigma20, X44);
    for (let i = 0; i < 16; i++) P[i] = finalSc * Sigma2[i];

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
