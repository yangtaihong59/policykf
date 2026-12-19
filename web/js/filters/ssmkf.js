/**
 * SSMKF-S (Huang et al.: SSM separated iteration, author default parameters; mirrors
 * c/src/policykf_ssmkf.c and policykf_bench/baselines/ssmkf.py new_ssmkf_1_run).
 */

import { indexFaults, normalizeZ } from '../model.js';
import {
  createKfTmp, kfMeasUpdate, kfTimeUpdate,
  matMul24_24t, matMul24_44, matSolve22, matSolve44,
  matTrace22, matTrace44, matVec24,
} from '../mat.js';

function funLamda(gama, n, sigma, v, flag) {
  let lamda;
  if (flag === 1) lamda = Math.exp(0.5 * (n - gama) / (sigma * sigma));
  else if (flag === 2) lamda = (v + n) / (v + gama);
  else lamda = Math.sqrt((v + n) / (v + gama));
  if (lamda < 1e-8) lamda += 1e-8;
  return lamda;
}

/**
 * Run SSMKF-S (default parameters: sigma=11, v=5, N=50, flag=3).
 */
export function runSSMKFS(model, z, x0Hat, opts = {}) {
  const sigma = opts.sigma ?? 11.0;
  const v = opts.v ?? 5.0;
  const N = opts.N ?? 50;
  const flag = opts.flag ?? 3;

  const { zFlat, T } = normalizeZ(z);
  const faultMap = indexFaults(opts.faults);

  const F = model.F, H = model.H, Q = model.Q0, R = model.R0;
  const x = Float64Array.from(x0Hat);
  const P = new Float64Array(model.P0);

  const xk1k = new Float64Array(4);
  const Pk1k = new Float64Array(16);
  const FP = new Float64Array(16);
  const DPk1k = new Float64Array(16);
  const DR = new Float64Array(4);
  const dx = new Float64Array(4);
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

  function updateState(z0, z1, lamda1, lamda2) {
    for (let i = 0; i < 16; i++) DPk1k[i] = Pk1k[i] / lamda1;
    for (let i = 0; i < 4; i++) DR[i] = R[i] / lamda2;
    kfMeasUpdate(x, P, xk1k, DPk1k, H, DR, z0, z1, kfTmp);
  }

  for (let k = 0; k < T; k++) {
    const z0 = zFlat[2 * k], z1 = zFlat[2 * k + 1];

    kfTimeUpdate(xk1k, Pk1k, x, P, F, Q, FP);
    x.set(xk1k);
    P.set(Pk1k);
    let lamda1 = 1.0, lamda2 = 1.0;

    // Stage 1: fix lamda1=1 and iterate measurement-side lamda2
    for (let it = 1; it <= N; it++) {
      const lamda2i = lamda2;
      updateState(z0, z1, lamda1, lamda2);

      matVec24(rVec, H, x);
      rVec[0] = z0 - rVec[0];
      rVec[1] = z1 - rVec[1];
      matMul24_44(HP, H, P);
      matMul24_24t(HPH, HP, H);
      for (let i = 0; i < 2; i++)
        for (let j = 0; j < 2; j++) Dk2[i * 2 + j] = rVec[i] * rVec[j] + HPH[i * 2 + j];
      matSolve22(G2, R, Dk2);
      const gama2 = matTrace22(G2);
      lamda2 = funLamda(gama2, 2, sigma, v, flag);
      const td = Math.abs(lamda2 - lamda2i) / Math.abs(lamda2);
      if (td <= 1e-16) break;
    }

    // Stage 2: fix lamda2 and iterate process-side lamda1
    for (let it = 1; it <= N; it++) {
      const lamda1i = lamda1;
      updateState(z0, z1, lamda1, lamda2);

      for (let i = 0; i < 4; i++) dx[i] = x[i] - xk1k[i];
      for (let i = 0; i < 4; i++)
        for (let j = 0; j < 4; j++) Dk1[i * 4 + j] = dx[i] * dx[j] + P[i * 4 + j];
      matSolve44(G1, Pk1k, Dk1);
      const gama1 = matTrace44(G1);
      lamda1 = funLamda(gama1, 4, sigma, v, flag);
      const td = Math.abs(lamda1 - lamda1i) / Math.abs(lamda1);
      if (td <= 1e-16) break;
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
