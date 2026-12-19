/**
 * AORKF (Huang et al.: SSM adaptive robust KF, author default parameters; mirrors
 * c/src/policykf_aorkf.c and policykf_bench/baselines/aorkf.py).
 */

import { indexFaults, normalizeZ } from '../model.js';
import {
  createKfTmp, kfMeasUpdate, kfTimeUpdate,
  matMul24_24t, matMul24_44, matSolve22, matSolve44,
  matTrace22, matTrace44, matVec24, vecNorm4,
} from '../mat.js';

function funAp(gama1, gama2, sigma, v, flag) {
  let l1, l2;
  if (flag === 1) {
    l1 = Math.exp(0.5 * (4 - gama1) / (sigma * sigma));
    l2 = Math.exp(0.5 * (2 - gama2) / (sigma * sigma));
  } else if (flag === 2) {
    l1 = (v + 4) / (v + gama1);
    l2 = (v + 2) / (v + gama2);
  } else {
    l1 = Math.sqrt((v + 4) / (v + gama1));
    l2 = Math.sqrt((v + 2) / (v + gama2));
  }
  if (l1 < 1e-8) l1 += 1e-8;
  if (l2 < 1e-8) l2 += 1e-8;
  return [l1, l2];
}

/**
 * Run AORKF (default parameters: sigma=5, v=5, taoP=2, taoR=2, N=50, epsilon=1e-8, flag=3).
 */
export function runAORKF(model, z, x0Hat, opts = {}) {
  const sigma = opts.sigma ?? 5.0;
  const v = opts.v ?? 5.0;
  const taoP = opts.taoP ?? 2.0;
  const taoR = opts.taoR ?? 2.0;
  const N = opts.N ?? 50;
  const epsilon = opts.epsilon ?? 1e-8;
  const flag = opts.flag ?? 3;

  const { zFlat, T } = normalizeZ(z);
  const faultMap = indexFaults(opts.faults);

  const F = model.F, H = model.H, Q = model.Q0, R = model.R0;
  const x = Float64Array.from(x0Hat);
  const P = new Float64Array(model.P0);

  const xk1k = new Float64Array(4);
  const Pk1k = new Float64Array(16);
  const FP = new Float64Array(16);
  const xkkI = new Float64Array(4);
  const dx = new Float64Array(4);
  const Uk1k = new Float64Array(4);
  const Tk1k = new Float64Array(16);
  const EPk1k = new Float64Array(16);
  const ER = new Float64Array(4);
  const DPk1k = new Float64Array(16);
  const DR = new Float64Array(4);
  const Dk1 = new Float64Array(16);
  const Dk2 = new Float64Array(4);
  const rVec = new Float64Array(2);
  const HP = new Float64Array(8);
  const HPH = new Float64Array(4);
  const G1 = new Float64Array(16);
  const G2 = new Float64Array(4);
  const kfTmp = createKfTmp();

  const xs = new Float64Array(T * 4);
  const Ps = new Float64Array(T * 16);

  for (let k = 0; k < T; k++) {
    const z0 = zFlat[2 * k], z1 = zFlat[2 * k + 1];

    // Time update
    kfTimeUpdate(xk1k, Pk1k, x, P, F, Q, FP);

    // Measurement update initialization
    x.set(xk1k);
    P.set(Pk1k);
    let lamda1 = 1.0, lamda2 = 1.0;
    const uk1k = taoR, tk1k = taoP;
    for (let i = 0; i < 4; i++) {
      Uk1k[i] = taoR * R[i];
      ER[i] = R[i];
    }
    for (let i = 0; i < 16; i++) {
      Tk1k[i] = taoP * Pk1k[i];
      EPk1k[i] = Pk1k[i];
    }

    for (let it = 1; it <= N; it++) {
      xkkI.set(x);

      for (let i = 0; i < 16; i++) DPk1k[i] = EPk1k[i] / lamda1;
      for (let i = 0; i < 4; i++) DR[i] = ER[i] / lamda2;

      kfMeasUpdate(x, P, xk1k, DPk1k, H, DR, z0, z1, kfTmp);

      for (let i = 0; i < 4; i++) dx[i] = x[i] - xkkI[i];
      const td = vecNorm4(dx) / vecNorm4(x);
      if (td <= epsilon) break;

      // Dk1 = (xkk - xk1k)(xkk - xk1k)^T + Pkk
      for (let i = 0; i < 4; i++) dx[i] = x[i] - xk1k[i];
      for (let i = 0; i < 4; i++)
        for (let j = 0; j < 4; j++) Dk1[i * 4 + j] = dx[i] * dx[j] + P[i * 4 + j];

      // Dk2 = (z - H xkk)(z - H xkk)^T + H Pkk H^T
      matVec24(rVec, H, x);
      rVec[0] = z0 - rVec[0];
      rVec[1] = z1 - rVec[1];
      matMul24_44(HP, H, P);
      matMul24_24t(HPH, HP, H);
      for (let i = 0; i < 2; i++)
        for (let j = 0; j < 2; j++) Dk2[i * 2 + j] = rVec[i] * rVec[j] + HPH[i * 2 + j];

      // Inverse-Wishart posterior mean
      const tkk = tk1k + 0.5;
      const c1 = 0.5 * lamda1;
      for (let i = 0; i < 16; i++) EPk1k[i] = (Tk1k[i] + c1 * Dk1[i]) / tkk;
      const ukk = uk1k + 0.5;
      const c2 = 0.5 * lamda2;
      for (let i = 0; i < 4; i++) ER[i] = (Uk1k[i] + c2 * Dk2[i]) / ukk;

      // Similarity correction factors
      matSolve44(G1, EPk1k, Dk1);
      matSolve22(G2, ER, Dk2);
      [lamda1, lamda2] = funAp(matTrace44(G1), matTrace22(G2), sigma, v, flag);
    }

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
