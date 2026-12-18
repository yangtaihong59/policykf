/**
 * PolicyKF single-step and full-trajectory filtering (Float64, including the inference-time
 * per-channel influence cap guard; mirrors python/policykf/core/step.py, run.py, and
 * c/src/policykf_learned.c).
 *
 * Per-step flow: (1) predict (2) innovation & 23-D features (3) network forward
 * (4) actions & guard (5) analytic KF update (6) reported covariance.
 */

import { indexFaults, normalizeZ } from '../model.js';
import {
  chol22, kfTimeUpdate, matMul24_24t, matMul24_42, matMul24_44,
  matMul42_22, matMul42_42t, matMul44_24t, matVec24, matVec42, symmetrize44,
} from '../mat.js';
import { createNetWork, policykfNetForward } from './policykf_net.js';

const ALPHA_BLOCK = [0, 0, 1, 1];
const EMA_TAU = 20.0;

/** Validate preconditions for the inference-time guard (axis-decoupled CV, H = [I2 0], positive diagonal R0). */
function checkGuard(cap, model) {
  if (!(Number.isFinite(cap) && cap > 0 && Number.isFinite(cap * cap) && cap * cap > 0)) {
    throw new Error(`Invalid influenceCap: ${cap}`);
  }
  const { F, H, Q0, R0, P0 } = model;
  for (let i = 0; i < 2; i++) {
    if (!(Number.isFinite(R0[i * 2 + i]) && R0[i * 2 + i] > 0) || R0[i * 2 + (1 - i)] !== 0) {
      throw new Error('influenceCap requires a positive diagonal R0');
    }
    for (let j = 0; j < 4; j++) {
      if (H[i * 4 + j] !== (i === j ? 1 : 0)) {
        throw new Error('influenceCap requires H = [I2 0]');
      }
    }
  }
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      if ((i % 2) !== (j % 2)) {
        const idx = i * 4 + j;
        if (F[idx] !== 0 || Q0[idx] !== 0 || P0[idx] !== 0) {
          throw new Error('influenceCap requires x/y axis-decoupled F, Q0, and P0');
        }
      }
    }
  }
}

/** Compute reported covariance P_rep = Gamma^{1/2} P Gamma^{1/2} (excluded from recursion). */
function reportCov(PRep, P, logGamma) {
  const sg0 = Math.exp(0.5 * logGamma[0]);
  const sg1 = Math.exp(0.5 * logGamma[1]);
  const sg = [sg0, sg0, sg1, sg1];
  for (let i = 0; i < 4; i++) {
    const si = sg[i];
    const r = i * 4;
    for (let j = 0; j < 4; j++) PRep[r + j] = P[r + j] * si * sg[j];
  }
}

/**
 * Run PolicyKF (W16 / W32 / W64).
 * @param {object} net   network object returned by loadPolicyKFNet
 * @param {object} model trackset() model
 * @param {Float64Array|Array} z  measurement sequence [T, 2]
 * @param {Float64Array|Array} x0Hat initial state estimate [4]
 * @param {object} [opts] { influenceCap = 100, prefR0Scale = true, faults = [], recordActions = true }
 */
export function runPolicyKF(net, model, z, x0Hat, opts = {}) {
  const influenceCap = opts.influenceCap === undefined ? 100.0 : opts.influenceCap;
  const prefR0Scale = opts.prefR0Scale ?? true;
  const recordActions = opts.recordActions ?? true;
  const cap = influenceCap ? Number(influenceCap) : 0.0;
  if (cap !== 0.0) checkGuard(cap, model);

  const { zFlat, T } = normalizeZ(z);
  const faultMap = indexFaults(opts.faults);
  const F = model.F, H = model.H, Q0 = model.Q0, R0 = model.R0;

  // Compute P_ref_eff = P_ref * (r_scen / r_train)
  let prefScale = 1.0;
  if (prefR0Scale) {
    const rScen = R0[0];
    if (!(rScen > 0 && R0[3] === rScen && R0[1] === 0 && R0[2] === 0 && net.rTrain > 0)) {
      throw new Error('P_ref_eff requires positive isotropic R0 and net.rTrain');
    }
    prefScale = rScen / net.rTrain;
  }
  const pRefEff = new Float64Array(4);
  for (let i = 0; i < 4; i++) pRefEff[i] = net.pRef[i] * prefScale;
  const sigR = [Math.sqrt(R0[0]), Math.sqrt(R0[3])];

  // Recursive state
  const x = Float64Array.from(x0Hat);
  const P = new Float64Array(model.P0);
  const PRep = new Float64Array(model.P0);
  const h = new Float64Array(net.layers * net.hidden);
  const logS = new Float64Array(2);
  const b = new Float64Array(2);
  const ev = new Float64Array([2.0, 2.0, 0.01, 0.0]);
  const prevOut = new Float64Array(8);
  const zPrev = new Float64Array(2);
  let hasPrev = false;

  // Workspace buffers
  const QUsed = new Float64Array(16);
  const xk1k = new Float64Array(4);
  const Pk1k = new Float64Array(16);
  const FP = new Float64Array(16);
  const Hx = new Float64Array(2);
  const Hxp = new Float64Array(2);
  const nu = new Float64Array(2);
  const HP = new Float64Array(8);
  const S = new Float64Array(4);
  const dz = new Float64Array(2);
  const chol = new Float64Array(3);
  const nuW = new Float64Array(2);
  const feat = new Float64Array(23);
  const netWork = createNetWork(net);
  const logLam = new Float64Array(2);
  const logAlpha = new Float64Array(2);
  const PInfl = new Float64Array(16);
  const REff = new Float64Array(4);
  const zEff = new Float64Array(2);
  const PHt = new Float64Array(8);
  const Sk = new Float64Array(4);
  const K = new Float64Array(8);
  const innov = new Float64Array(2);
  const Kinn = new Float64Array(4);
  const KS = new Float64Array(8);
  const KSK = new Float64Array(16);

  // Output trajectories
  const xs = new Float64Array(T * 4);
  const Ps = new Float64Array(T * 16);
  const PReps = new Float64Array(T * 16);
  const lams = recordActions ? new Float64Array(T * 2) : null;
  const alphas = recordActions ? new Float64Array(T * 2) : null;
  const bs = recordActions ? new Float64Array(T * 2) : null;
  const ss = recordActions ? new Float64Array(T * 2) : null;
  const gammas = recordActions ? new Float64Array(T * 2) : null;
  const logGammas = recordActions ? new Float64Array(T * 2) : null;
  const guardChanged = recordActions ? new Uint8Array(T * 2) : null;

  const c2 = cap * cap;

  for (let k = 0; k < T; k++) {
    const z0 = zFlat[2 * k], z1 = zFlat[2 * k + 1];

    // (1) Time update
    const sQ = Math.exp(logS[0]);
    const sR = Math.exp(logS[1]);
    for (let i = 0; i < 16; i++) QUsed[i] = sQ * Q0[i];
    kfTimeUpdate(xk1k, Pk1k, x, P, F, QUsed, FP);

    // (2) Innovation, whitening, evidence, and 23-D features
    matVec24(Hx, H, xk1k);
    nu[0] = z0 - Hx[0];
    nu[1] = z1 - Hx[1];
    matMul24_44(HP, H, Pk1k);
    matMul24_24t(S, HP, H);
    for (let i = 0; i < 4; i++) S[i] += sR * R0[i];

    if (!hasPrev) {
      dz[0] = 0; dz[1] = 0;
    } else if (net.dzCompensated) {
      matVec24(Hxp, H, x);
      dz[0] = nu[0] - (zPrev[0] - Hxp[0]);
      dz[1] = nu[1] - (zPrev[1] - Hxp[1]);
    } else {
      dz[0] = z0 - zPrev[0];
      dz[1] = z1 - zPrev[1];
    }

    chol22(S, chol);
    nuW[0] = nu[0] / chol[0];
    nuW[1] = (nu[1] - nuW[0] * chol[1]) / chol[2];
    const d = nuW[0] * nuW[0] + nuW[1] * nuW[1];

    const exceed = d > net.evThreshold;
    ev[0] += (d - ev[0]) / 50.0;
    ev[1] += (d - ev[1]) / 200.0;
    ev[2] += ((exceed ? 1.0 : 0.0) - ev[2]) / 100.0;
    ev[3] = exceed ? 0.0 : ev[3] + 1.0;

    feat[0] = Math.asinh(nuW[0]);
    feat[1] = Math.asinh(nuW[1]);
    feat[2] = Math.log1p(d);
    feat[3] = Math.log(S[0] / R0[0]);
    feat[4] = Math.log(S[3] / R0[3]);
    feat[5] = Math.log(Pk1k[0] / pRefEff[0]);
    feat[6] = Math.log(Pk1k[5] / pRefEff[1]);
    feat[7] = Math.log(Pk1k[10] / pRefEff[2]);
    feat[8] = Math.log(Pk1k[15] / pRefEff[3]);
    for (let i = 0; i < 8; i++) feat[9 + i] = prevOut[i];
    feat[17] = dz[0] / sigR[0];
    feat[18] = dz[1] / sigR[1];
    feat[19] = Math.log1p(ev[0]);
    feat[20] = Math.log1p(ev[1]);
    feat[21] = ev[2];
    feat[22] = Math.log1p(ev[3]) / net.evLog1pTref;

    // (3) Network forward pass
    const out = policykfNetForward(net, feat, h, netWork);

    // (4) Action transforms
    for (let i = 0; i < 2; i++) {
      logLam[i] = out.logLam[i];
      logAlpha[i] = out.logAlpha[i];
      if (net.alphaFloorOne && logAlpha[i] < 0) logAlpha[i] = 0.0;
      logS[i] += (out.logS[i] - logS[i]) / EMA_TAU;
      b[i] += out.dbUnit[i] * sigR[i];
      if (net.biasClip > 0) {
        const bound = net.biasClip * sigR[i];
        if (b[i] < -bound) b[i] = -bound;
        else if (b[i] > bound) b[i] = bound;
      }
    }

    // Inflated predicted covariance P_infl = A^{1/2} P^- A^{1/2}
    const sa0 = Math.exp(0.5 * logAlpha[0]);
    const sa1 = Math.exp(0.5 * logAlpha[1]);
    const sa = [sa0, sa0, sa1, sa1];
    for (let i = 0; i < 4; i++) {
      const sai = sa[i];
      const r = i * 4;
      for (let j = 0; j < 4; j++) PInfl[r + j] = Pk1k[r + j] * sai * sa[j];
    }

    // Effective measurement covariance R_eff = D^{-1/2} (s_R R0) D^{-1/2}
    const isl0 = Math.exp(-0.5 * logLam[0]);
    const isl1 = Math.exp(-0.5 * logLam[1]);
    const isl = [isl0, isl1];
    const sRn = Math.exp(logS[1]);
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        REff[i * 2 + j] = sRn * R0[i * 2 + j] * isl[i] * isl[j];
      }
    }

    // Bias compensation z_eff = z - b
    zEff[0] = z0 - b[0];
    zEff[1] = z1 - b[1];

    // Inference-time per-channel influence cap guard
    let gc0 = 0, gc1 = 0;
    if (cap > 0.0) {
      for (let i = 0; i < 2; i++) {
        const a = PInfl[i * 4 + i];
        const rr = sRn * R0[i * 2 + i];
        const u = zEff[i] - xk1k[i];
        const u2 = u * u;
        if (u2 / (a + rr) > c2) {
          const target = u2 / c2 - a;
          const diagIdx = i * 2 + i;
          if (target > REff[diagIdx]) {
            REff[diagIdx] += target - REff[diagIdx];
            logLam[i] = Math.log(rr / target);
            if (i === 0) gc0 = 1; else gc1 = 1;
          }
        }
      }
    }

    // (5) Analytic KF update (Cholesky solve for K, P = P_infl - K Sk K^T, symmetrize, non-negative diag clamp)
    matMul44_24t(PHt, PInfl, H);
    matMul24_42(Sk, H, PHt);
    for (let i = 0; i < 4; i++) Sk[i] += REff[i];
    chol22(Sk, chol);
    const L00 = chol[0], L10 = chol[1], L11 = chol[2];
    for (let j = 0; j < 4; j++) {
      const y0 = PHt[j * 2] / L00;
      const y1 = (PHt[j * 2 + 1] - y0 * L10) / L11;
      const x1 = y1 / L11;
      const x0 = (y0 - x1 * L10) / L00;
      K[j * 2] = x0;
      K[j * 2 + 1] = x1;
    }

    innov[0] = zEff[0] - Hx[0];
    innov[1] = zEff[1] - Hx[1];
    matVec42(Kinn, K, innov);
    for (let i = 0; i < 4; i++) x[i] = xk1k[i] + Kinn[i];

    matMul42_22(KS, K, Sk);
    matMul42_42t(KSK, KS, K);
    for (let i = 0; i < 16; i++) P[i] = PInfl[i] - KSK[i];
    symmetrize44(P);
    for (let i = 0; i < 4; i++) {
      if (P[i * 4 + i] < 0) P[i * 4 + i] = 0;
    }

    // (6) Feedback state and reported covariance
    prevOut[0] = logLam[0]; prevOut[1] = logLam[1];
    prevOut[2] = logAlpha[0]; prevOut[3] = logAlpha[1];
    prevOut[4] = b[0] / sigR[0]; prevOut[5] = b[1] / sigR[1];
    prevOut[6] = logS[0]; prevOut[7] = logS[1];
    zPrev[0] = z0; zPrev[1] = z1;
    hasPrev = true;

    reportCov(PRep, P, out.logGamma);

    // Fault injection (EvalPush / E8: perturb only KF x and P and recompute P_rep; GRU, b, EMA, and feedback untouched)
    if (faultMap && faultMap.has(k)) {
      for (const evf of faultMap.get(k)) {
        if (evf.dx !== 0 || evf.dy !== 0 || evf.scale !== 1) {
          x[0] += evf.dx;
          x[1] += evf.dy;
          for (let i = 0; i < 16; i++) P[i] *= evf.scale;
          reportCov(PRep, P, out.logGamma);
        }
      }
    }

    xs.set(x, k * 4);
    Ps.set(P, k * 16);
    PReps.set(PRep, k * 16);
    if (recordActions) {
      lams[2 * k] = Math.exp(logLam[0]);
      lams[2 * k + 1] = Math.exp(logLam[1]);
      alphas[2 * k] = Math.exp(logAlpha[0]);
      alphas[2 * k + 1] = Math.exp(logAlpha[1]);
      bs[2 * k] = b[0];
      bs[2 * k + 1] = b[1];
      ss[2 * k] = Math.exp(logS[0]);
      ss[2 * k + 1] = Math.exp(logS[1]);
      logGammas[2 * k] = out.logGamma[0];
      logGammas[2 * k + 1] = out.logGamma[1];
      gammas[2 * k] = Math.exp(out.logGamma[0]);
      gammas[2 * k + 1] = Math.exp(out.logGamma[1]);
      guardChanged[2 * k] = gc0;
      guardChanged[2 * k + 1] = gc1;
    }
  }

  const res = { x: xs, P: Ps, P_rep: PReps };
  if (recordActions) {
    res.lam = lams;
    res.alpha = alphas;
    res.b = bs;
    res.s = ss;
    res.gamma = gammas;
    res.log_gamma = logGammas;
    res.guard_changed = guardChanged;
  }
  return res;
}
