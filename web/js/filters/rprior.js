/**
 * R-prior (static hyperparameter label bank x per-label GPB-L, default Kp=5, Kk=5, L=4;
 * mirrors demo/registry.py, demo/hooks.py, and python/policykf_bench/baselines/bayes_ref/kernels.py, prior.py).
 *
 * Implements the exact same mathematical algorithm as the reference (676 static hyperparameter labels x
 * 256 slots x 4 branches, pruning threshold pruneRel = 1e-16), using the following algebraically
 * equivalent speedups:
 *   1. Streaming per-label reduction: compute first/second moments and perform GPB-L slot merging
 *      immediately under each label's local log-evidence lse_s, needing only a 1024-candidate L2-resident
 *      workspace (~100 KB) instead of repeatedly streaming a 111 MB global candidate array; after all
 *      labels finish, combine global mixture moments via the law of total expectation/variance (parallel
 *      axis theorem) and apply global pruning.
 *   2. Compact 10-element upper-triangular storage for symmetric 4x4 covariances + shared process-branch
 *      prior P^- across bq=0/1 + unrolled standard CV transition matrix.
 *   3. Skip pruned labels, -Inf parent slots, and zero-weight branches; supports step-by-step execution
 *      with progress callbacks and cancellation (used in single-run N=1 mode).
 */

import { indexFaults, normalizeZ } from '../model.js';
import { buildGpbBank } from './gpb1.js';

const GPB_K = 4;
const GPB_LOG2PI = Math.log(2 * Math.PI);
const DEFAULT_PRUNE_REL = 1e-16;

// Upper-triangular 10-element index order: (0,0),(0,1),(0,2),(0,3),(1,1),(1,2),(1,3),(2,2),(2,3),(3,3)
const SYM10_TO_16 = [
  [0, 0], [0, 1], [0, 2], [0, 3],
  [1, 1], [1, 2], [1, 3],
  [2, 2], [2, 3],
  [3, 3],
];

/** Check whether F is the standard 2-D constant-velocity transition [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]. */
function detectCvDt(F) {
  const dt = F[2];
  if (
    F[0] === 1 && F[1] === 0 && F[3] === 0
    && F[4] === 0 && F[5] === 1 && F[6] === 0 && F[7] === dt
    && F[8] === 0 && F[9] === 0 && F[10] === 1 && F[11] === 0
    && F[12] === 0 && F[13] === 0 && F[14] === 0 && F[15] === 1
  ) {
    return dt;
  }
  return null;
}

/** Pack the 10-element upper triangle from a 4x4 row-major matrix. */
function packSym10(M, out, off = 0) {
  out[off] = M[0];
  out[off + 1] = M[1];
  out[off + 2] = M[2];
  out[off + 3] = M[3];
  out[off + 4] = M[5];
  out[off + 5] = M[6];
  out[off + 6] = M[7];
  out[off + 7] = M[10];
  out[off + 8] = M[11];
  out[off + 9] = M[15];
}

/** Unpack a 10-element upper triangle into a 4x4 row-major matrix. */
function unpackSym10(s, sOff, out, outOff) {
  const p00 = s[sOff], p01 = s[sOff + 1], p02 = s[sOff + 2], p03 = s[sOff + 3];
  const p11 = s[sOff + 4], p12 = s[sOff + 5], p13 = s[sOff + 6];
  const p22 = s[sOff + 7], p23 = s[sOff + 8];
  const p33 = s[sOff + 9];
  out[outOff] = p00; out[outOff + 1] = p01; out[outOff + 2] = p02; out[outOff + 3] = p03;
  out[outOff + 4] = p01; out[outOff + 5] = p11; out[outOff + 6] = p12; out[outOff + 7] = p13;
  out[outOff + 8] = p02; out[outOff + 9] = p12; out[outOff + 10] = p22; out[outOff + 11] = p23;
  out[outOff + 12] = p03; out[outOff + 13] = p13; out[outOff + 14] = p23; out[outOff + 15] = p33;
}

/** General 4x4 prediction: mp = F*m, Pp = F*P*F^T (both P and Pp stored as 10-element symmetric arrays). */
function predictGeneral(F, cm, mOff, cP, pOff, mp, Pp, FP) {
  const m0 = cm[mOff], m1 = cm[mOff + 1], m2 = cm[mOff + 2], m3 = cm[mOff + 3];
  mp[0] = F[0] * m0 + F[1] * m1 + F[2] * m2 + F[3] * m3;
  mp[1] = F[4] * m0 + F[5] * m1 + F[6] * m2 + F[7] * m3;
  mp[2] = F[8] * m0 + F[9] * m1 + F[10] * m2 + F[11] * m3;
  mp[3] = F[12] * m0 + F[13] * m1 + F[14] * m2 + F[15] * m3;

  const p00 = cP[pOff], p01 = cP[pOff + 1], p02 = cP[pOff + 2], p03 = cP[pOff + 3];
  const p11 = cP[pOff + 4], p12 = cP[pOff + 5], p13 = cP[pOff + 6];
  const p22 = cP[pOff + 7], p23 = cP[pOff + 8], p33 = cP[pOff + 9];

  for (let i = 0; i < 4; i++) {
    const f0 = F[i * 4], f1 = F[i * 4 + 1], f2 = F[i * 4 + 2], f3 = F[i * 4 + 3];
    const r = i * 4;
    FP[r] = f0 * p00 + f1 * p01 + f2 * p02 + f3 * p03;
    FP[r + 1] = f0 * p01 + f1 * p11 + f2 * p12 + f3 * p13;
    FP[r + 2] = f0 * p02 + f1 * p12 + f2 * p22 + f3 * p23;
    FP[r + 3] = f0 * p03 + f1 * p13 + f2 * p23 + f3 * p33;
  }
  let idx = 0;
  for (let i = 0; i < 4; i++) {
    const a0 = FP[i * 4], a1 = FP[i * 4 + 1], a2 = FP[i * 4 + 2], a3 = FP[i * 4 + 3];
    for (let j = i; j < 4; j++) {
      const r = j * 4;
      Pp[idx++] = a0 * F[r] + a1 * F[r + 1] + a2 * F[r + 2] + a3 * F[r + 3];
    }
  }
}

/**
 * Create a step-by-step R-prior runner for synchronous execution or chunked Web Worker execution
 * with progress updates and cancellation.
 *
 * @param {object} model  trackset() model (requires H = [I2 0])
 * @param {Float64Array|Array} z  measurement sequence [T, 2]
 * @param {Float64Array|Array} x0Hat  initial state estimate [4]
 * @param {object} [opts]  { Kp=5, Kk=5, L=4, pruneRel=1e-16, faults=[] }
 */
export function createRPriorRunner(model, z, x0Hat, opts = {}) {
  const Kp = opts.Kp ?? 5;
  const Kk = opts.Kk ?? 5;
  const L = opts.L ?? 4;
  const pruneRel = opts.pruneRel ?? DEFAULT_PRUNE_REL;
  const { zFlat, T } = normalizeZ(z);
  const faultMap = indexFaults(opts.faults);

  const bank = buildGpbBank(Kp, Kk);
  const S = bank.S;
  const C = GPB_K ** L;       // 256
  const C_MASK = C - 1;       // C is a power of 4, so bitwise AND equals % C
  const C_QUARTER = C >> 2;   // 64: each target slot receives at most 4 parent slots j = j0 + m*64 (m=0..3)
  const CK = C * GPB_K;       // 1024
  const SC = S * C;

  const F = model.F;
  const cvDt = detectCvDt(F);
  const Q10 = new Float64Array(10);
  packSym10(model.Q0, Q10);
  const q00 = Q10[0], q01 = Q10[1], q02 = Q10[2], q03 = Q10[3];
  const q11 = Q10[4], q12 = Q10[5], q13 = Q10[6];
  const q22 = Q10[7], q23 = Q10[8], q33 = Q10[9];
  const r00 = model.R0[0], r01 = model.R0[1], r10 = model.R0[2], r11 = model.R0[3];

  const P0_10 = new Float64Array(10);
  packSym10(model.P0, P0_10);

  // Global slot state (current step only, compact flat arrays; symmetric covariances stored in 10 elements)
  const cm = new Float64Array(SC * 4);
  const cP = new Float64Array(SC * 10);
  const clw = new Float64Array(SC);
  const alive = new Uint8Array(S);

  // Pre-record active branches per label to avoid repeated -Inf checks in the inner loop
  const labHasQ = new Uint8Array(S);
  const labHasR = new Uint8Array(S);
  for (let s = 0; s < S; s++) {
    const off = s * 4;
    labHasR[s] = bank.lp[off + 1] !== -Infinity ? 1 : 0;
    labHasQ[s] = bank.lp[off + 2] !== -Infinity ? 1 : 0;
  }

  clw.fill(-Infinity);
  for (let s = 0; s < S; s++) {
    const g = s * C;
    clw[g] = bank.lw0[s];
    const mOff = g * 4;
    cm[mOff] = x0Hat[0];
    cm[mOff + 1] = x0Hat[1];
    cm[mOff + 2] = x0Hat[2];
    cm[mOff + 3] = x0Hat[3];
    cP.set(P0_10, g * 10);
    alive[s] = 1;
  }

  // Per-label reusable workspace (~115 KB total, stays resident in L2 cache)
  const nm = new Float64Array(CK * 4);
  const nP = new Float64Array(CK * 10);
  const nlw = new Float64Array(CK);
  const activeCands = new Int32Array(CK);

  // Per-label first/second moments and log-evidence (length S = 676)
  const labLse = new Float64Array(S);
  const labX = new Float64Array(S * 4);
  const labP = new Float64Array(S * 10);

  // General prediction scratch buffers
  const mpBuf = new Float64Array(4);
  const PpBuf = new Float64Array(10);
  const FPBuf = new Float64Array(16);

  // Outputs
  const xs = new Float64Array(T * 4);
  const Ps = new Float64Array(T * 16);
  const outX = new Float64Array(4);
  const outP10 = new Float64Array(10);

  let step = 0;
  let failed = false;
  let aliveCount = S;

  function stepOnce() {
    if (step >= T) return false;
    const t = step;
    step++;

    if (failed) {
      xs.fill(NaN, t * 4, (t + 1) * 4);
      Ps.fill(NaN, t * 16, (t + 1) * 16);
      return step < T;
    }

    const z0 = zFlat[2 * t];
    const z1 = zFlat[2 * t + 1];

    // Combine fault events (same hook position as E8: applied to each posterior component after step lse and before moment merging)
    let hasFaultNow = false;
    let fDx = 0.0, fDy = 0.0, fScale = 1.0;
    if (faultMap && faultMap.has(t)) {
      for (const ev of faultMap.get(t)) {
        if (ev.dx !== 0 || ev.dy !== 0 || ev.scale !== 1) {
          hasFaultNow = true;
          fDx += ev.dx;
          fDy += ev.dy;
          fScale *= ev.scale;
        }
      }
    }

    let globalMaxLse = -Infinity;

    // ---- Per-label expansion, local normalization, local moments, and GPB-L slot merging ----
    for (let s = 0; s < S; s++) {
      if (!alive[s]) {
        labLse[s] = -Infinity;
        continue;
      }

      const labOff = s * 4;
      const hasQ = labHasQ[s];
      const hasR = labHasR[s];
      const g0 = s * C;
      const sq0 = bank.sq[labOff];
      const sr0 = bank.sr[labOff];
      const lp0 = bank.lp[labOff];
      const sr1 = bank.sr[labOff + 1];
      const lp1 = bank.lp[labOff + 1];
      const sq2 = bank.sq[labOff + 2];
      const lp2 = bank.lp[labOff + 2];
      const lp3 = bank.lp[labOff + 3];

      let nAct = 0;
      let mxS = -Infinity;
      nlw.fill(-Infinity);

      for (let j = 0; j < C; j++) {
        const g = g0 + j;
        const glw = clw[g];
        if (glw === -Infinity) continue;

        const mOff = g * 4;
        const pOff = g * 10;

        // Time prediction mp = F*m, Pp = F*P*F^T
        let mp0, mp1, mp2, mp3;
        let pp00, pp01, pp02, pp03, pp11, pp12, pp13, pp22, pp23, pp33;
        if (cvDt !== null) {
          const dt = cvDt;
          mp2 = cm[mOff + 2];
          mp3 = cm[mOff + 3];
          mp0 = cm[mOff] + dt * mp2;
          mp1 = cm[mOff + 1] + dt * mp3;

          const a00 = cP[pOff], a01 = cP[pOff + 1], a02 = cP[pOff + 2], a03 = cP[pOff + 3];
          const a11 = cP[pOff + 4], a12 = cP[pOff + 5], a13 = cP[pOff + 6];
          pp22 = cP[pOff + 7];
          pp23 = cP[pOff + 8];
          pp33 = cP[pOff + 9];
          pp02 = a02 + dt * pp22;
          pp03 = a03 + dt * pp23;
          pp12 = a12 + dt * pp23;
          pp13 = a13 + dt * pp33;
          pp00 = a00 + dt * (a02 + pp02);
          pp01 = a01 + dt * (a03 + pp12);
          pp11 = a11 + dt * (a13 + pp13);
        } else {
          predictGeneral(F, cm, mOff, cP, pOff, mpBuf, PpBuf, FPBuf);
          mp0 = mpBuf[0]; mp1 = mpBuf[1]; mp2 = mpBuf[2]; mp3 = mpBuf[3];
          pp00 = PpBuf[0]; pp01 = PpBuf[1]; pp02 = PpBuf[2]; pp03 = PpBuf[3];
          pp11 = PpBuf[4]; pp12 = PpBuf[5]; pp13 = PpBuf[6];
          pp22 = PpBuf[7]; pp23 = PpBuf[8]; pp33 = PpBuf[9];
        }

        const y0 = z0 - mp0;
        const y1 = z1 - mp1;
        const cBase = j * GPB_K;

        // Expand over process branch bq in {0, 1}, sharing Pk = Pp + sq*Q0
        const bqEnd = hasQ ? 2 : 1;
        const brEnd = hasR ? 2 : 1;
        for (let bq = 0; bq < bqEnd; bq++) {
          const sq = bq === 0 ? sq0 : sq2;
          const pk00 = pp00 + sq * q00;
          const pk01 = pp01 + sq * q01;
          const pk02 = pp02 + sq * q02;
          const pk03 = pp03 + sq * q03;
          const pk11 = pp11 + sq * q11;
          const pk12 = pp12 + sq * q12;
          const pk13 = pp13 + sq * q13;
          const pk22 = pp22 + sq * q22;
          const pk23 = pp23 + sq * q23;
          const pk33 = pp33 + sq * q33;

          for (let br = 0; br < brEnd; br++) {
            const k = (bq << 1) | br;
            const lpk = k === 0 ? lp0 : k === 1 ? lp1 : k === 2 ? lp2 : lp3;
            const sr = br === 0 ? sr0 : sr1;

            const s00 = pk00 + sr * r00;
            const s01 = pk01 + sr * r01;
            const s10 = pk01 + sr * r10;
            const s11 = pk11 + sr * r11;
            const det = s00 * s11 - s01 * s10;
            if (!(det > 0) || !(s00 > 0)) continue;

            const invDet = 1.0 / det;
            const i00 = s11 * invDet;
            const i01 = -s01 * invDet;
            const i10 = -s10 * invDet;
            const i11 = s00 * invDet;
            const quad = y0 * (i00 * y0 + i01 * y1) + y1 * (i10 * y0 + i11 * y1);
            const ll = -0.5 * quad - 0.5 * Math.log(det) - GPB_LOG2PI;

            const c = cBase + k;
            const lw = glw + lpk + ll;
            nlw[c] = lw;
            activeCands[nAct++] = c;
            if (lw > mxS) mxS = lw;

            // Gain K = P^- H^T S^{-1} (4x2); write posterior mean and 10-element symmetric covariance directly
            const k00 = pk00 * i00 + pk01 * i10;
            const k01 = pk00 * i01 + pk01 * i11;
            const k10 = pk01 * i00 + pk11 * i10;
            const k11 = pk01 * i01 + pk11 * i11;
            const k20 = pk02 * i00 + pk12 * i10;
            const k21 = pk02 * i01 + pk12 * i11;
            const k30 = pk03 * i00 + pk13 * i10;
            const k31 = pk03 * i01 + pk13 * i11;

            const nmOff = c * 4;
            nm[nmOff] = mp0 + k00 * y0 + k01 * y1;
            nm[nmOff + 1] = mp1 + k10 * y0 + k11 * y1;
            nm[nmOff + 2] = mp2 + k20 * y0 + k21 * y1;
            nm[nmOff + 3] = mp3 + k30 * y0 + k31 * y1;

            const nPOff = c * 10;
            nP[nPOff] = pk00 - (k00 * pk00 + k01 * pk01);
            nP[nPOff + 1] = pk01 - (k00 * pk01 + k01 * pk11);
            nP[nPOff + 2] = pk02 - (k00 * pk02 + k01 * pk12);
            nP[nPOff + 3] = pk03 - (k00 * pk03 + k01 * pk13);
            nP[nPOff + 4] = pk11 - (k10 * pk01 + k11 * pk11);
            nP[nPOff + 5] = pk12 - (k10 * pk02 + k11 * pk12);
            nP[nPOff + 6] = pk13 - (k10 * pk03 + k11 * pk13);
            nP[nPOff + 7] = pk22 - (k20 * pk02 + k21 * pk12);
            nP[nPOff + 8] = pk23 - (k20 * pk03 + k21 * pk13);
            nP[nPOff + 9] = pk33 - (k30 * pk03 + k31 * pk13);
          }
        }
      }

      if (nAct === 0 || mxS === -Infinity) {
        labLse[s] = -Infinity;
        alive[s] = 0;
        clw.fill(-Infinity, g0, g0 + C);
        continue;
      }

      // Label local log-evidence lse_s and local normalized weights (overwrites nlw[c] in-place)
      let ssum = 0.0;
      for (let i = 0; i < nAct; i++) {
        const c = activeCands[i];
        const e = Math.exp(nlw[c] - mxS);
        nlw[c] = e;
        ssum += e;
      }
      const lseS = mxS + Math.log(ssum);
      labLse[s] = lseS;
      if (lseS > globalMaxLse) globalMaxLse = lseS;

      // Fault injection (applied only to active posterior components)
      if (hasFaultNow) {
        for (let i = 0; i < nAct; i++) {
          const c = activeCands[i];
          const nmOff = c * 4;
          nm[nmOff] += fDx;
          nm[nmOff + 1] += fDy;
          if (fScale !== 1.0) {
            const pOff = c * 10;
            for (let q = 0; q < 10; q++) nP[pOff + q] *= fScale;
          }
        }
      }

      // Label local first/second moments (w = e / ssum)
      const invSum = 1.0 / ssum;
      let lx0 = 0, lx1 = 0, lx2 = 0, lx3 = 0;
      for (let i = 0; i < nAct; i++) {
        const c = activeCands[i];
        const w = nlw[c] * invSum;
        if (w === 0) continue;
        const mOff = c * 4;
        lx0 += w * nm[mOff];
        lx1 += w * nm[mOff + 1];
        lx2 += w * nm[mOff + 2];
        lx3 += w * nm[mOff + 3];
      }
      const lxOff = s * 4;
      labX[lxOff] = lx0;
      labX[lxOff + 1] = lx1;
      labX[lxOff + 2] = lx2;
      labX[lxOff + 3] = lx3;

      let lp00 = 0, lp01 = 0, lp02 = 0, lp03 = 0;
      let lp11 = 0, lp12 = 0, lp13 = 0;
      let lp22 = 0, lp23 = 0, lp33 = 0;
      for (let i = 0; i < nAct; i++) {
        const c = activeCands[i];
        const w = nlw[c] * invSum;
        if (w === 0) continue;
        const mOff = c * 4;
        const pOff = c * 10;
        const d0 = nm[mOff] - lx0;
        const d1 = nm[mOff + 1] - lx1;
        const d2 = nm[mOff + 2] - lx2;
        const d3 = nm[mOff + 3] - lx3;
        lp00 += w * (nP[pOff] + d0 * d0);
        lp01 += w * (nP[pOff + 1] + d0 * d1);
        lp02 += w * (nP[pOff + 2] + d0 * d2);
        lp03 += w * (nP[pOff + 3] + d0 * d3);
        lp11 += w * (nP[pOff + 4] + d1 * d1);
        lp12 += w * (nP[pOff + 5] + d1 * d2);
        lp13 += w * (nP[pOff + 6] + d1 * d3);
        lp22 += w * (nP[pOff + 7] + d2 * d2);
        lp23 += w * (nP[pOff + 8] + d2 * d3);
        lp33 += w * (nP[pOff + 9] + d3 * d3);
      }
      const lpOff = s * 10;
      labP[lpOff] = lp00; labP[lpOff + 1] = lp01; labP[lpOff + 2] = lp02; labP[lpOff + 3] = lp03;
      labP[lpOff + 4] = lp11; labP[lpOff + 5] = lp12; labP[lpOff + 6] = lp13;
      labP[lpOff + 7] = lp22; labP[lpOff + 8] = lp23; labP[lpOff + 9] = lp33;

      // GPB-L slot merging: target slot d only receives c = ((d >> 2) + m * C_QUARTER) * 4 + (d & 3) (m = 0..3).
      // Using local weights e_c = exp(nlw_c - mxS), the exp(mxS - lse) factor cancels exactly in mean and covariance;
      // clw[g0 + d] temporarily stores log(aw_d / ssum), then shifts by (lseS - globalLse) once globalLse is known.
      for (let d = 0; d < C; d++) {
        const g = g0 + d;
        const k = d & 3;
        const j0 = d >> 2;
        const c0 = (j0 << 2) | k;
        const c1 = ((j0 + C_QUARTER) << 2) | k;
        const c2 = ((j0 + (C_QUARTER << 1)) << 2) | k;
        const c3 = ((j0 + C_QUARTER * 3) << 2) | k;

        const e0 = nlw[c0] > 0 ? nlw[c0] : 0;
        const e1 = nlw[c1] > 0 ? nlw[c1] : 0;
        const e2 = nlw[c2] > 0 ? nlw[c2] : 0;
        const e3 = nlw[c3] > 0 ? nlw[c3] : 0;
        const aw = e0 + e1 + e2 + e3;
        if (aw === 0) {
          clw[g] = -Infinity;
          continue;
        }
        clw[g] = Math.log(aw * invSum);

        const dmOff = g * 4;
        const dpOff = g * 10;

        // Fast path when only one source is non-zero (no division or outer product)
        const nSrc = (e0 > 0 ? 1 : 0) + (e1 > 0 ? 1 : 0) + (e2 > 0 ? 1 : 0) + (e3 > 0 ? 1 : 0);
        if (nSrc === 1) {
          const cs = e0 > 0 ? c0 : e1 > 0 ? c1 : e2 > 0 ? c2 : c3;
          const smOff = cs * 4;
          const spOff = cs * 10;
          cm[dmOff] = nm[smOff];
          cm[dmOff + 1] = nm[smOff + 1];
          cm[dmOff + 2] = nm[smOff + 2];
          cm[dmOff + 3] = nm[smOff + 3];
          for (let q = 0; q < 10; q++) cP[dpOff + q] = nP[spOff + q];
          continue;
        }

        const invAw = 1.0 / aw;
        let mx0 = 0, mx1 = 0, mx2 = 0, mx3 = 0;
        if (e0 > 0) {
          const o = c0 * 4;
          mx0 += e0 * nm[o]; mx1 += e0 * nm[o + 1]; mx2 += e0 * nm[o + 2]; mx3 += e0 * nm[o + 3];
        }
        if (e1 > 0) {
          const o = c1 * 4;
          mx0 += e1 * nm[o]; mx1 += e1 * nm[o + 1]; mx2 += e1 * nm[o + 2]; mx3 += e1 * nm[o + 3];
        }
        if (e2 > 0) {
          const o = c2 * 4;
          mx0 += e2 * nm[o]; mx1 += e2 * nm[o + 1]; mx2 += e2 * nm[o + 2]; mx3 += e2 * nm[o + 3];
        }
        if (e3 > 0) {
          const o = c3 * 4;
          mx0 += e3 * nm[o]; mx1 += e3 * nm[o + 1]; mx2 += e3 * nm[o + 2]; mx3 += e3 * nm[o + 3];
        }
        mx0 *= invAw; mx1 *= invAw; mx2 *= invAw; mx3 *= invAw;
        cm[dmOff] = mx0; cm[dmOff + 1] = mx1; cm[dmOff + 2] = mx2; cm[dmOff + 3] = mx3;

        let mp00 = 0, mp01 = 0, mp02 = 0, mp03 = 0;
        let mp11 = 0, mp12 = 0, mp13 = 0;
        let mp22 = 0, mp23 = 0, mp33 = 0;

        for (let m = 0; m < 4; m++) {
          const em = m === 0 ? e0 : m === 1 ? e1 : m === 2 ? e2 : e3;
          if (em === 0) continue;
          const cc = m === 0 ? c0 : m === 1 ? c1 : m === 2 ? c2 : c3;
          const w = em * invAw;
          const mo = cc * 4;
          const po = cc * 10;
          const d0 = nm[mo] - mx0;
          const d1 = nm[mo + 1] - mx1;
          const d2 = nm[mo + 2] - mx2;
          const d3 = nm[mo + 3] - mx3;
          mp00 += w * (nP[po] + d0 * d0);
          mp01 += w * (nP[po + 1] + d0 * d1);
          mp02 += w * (nP[po + 2] + d0 * d2);
          mp03 += w * (nP[po + 3] + d0 * d3);
          mp11 += w * (nP[po + 4] + d1 * d1);
          mp12 += w * (nP[po + 5] + d1 * d2);
          mp13 += w * (nP[po + 6] + d1 * d3);
          mp22 += w * (nP[po + 7] + d2 * d2);
          mp23 += w * (nP[po + 8] + d2 * d3);
          mp33 += w * (nP[po + 9] + d3 * d3);
        }
        cP[dpOff] = mp00; cP[dpOff + 1] = mp01; cP[dpOff + 2] = mp02; cP[dpOff + 3] = mp03;
        cP[dpOff + 4] = mp11; cP[dpOff + 5] = mp12; cP[dpOff + 6] = mp13;
        cP[dpOff + 7] = mp22; cP[dpOff + 8] = mp23; cP[dpOff + 9] = mp33;
      }
    }

    // ---- Global log-evidence lse = log sum_s exp(lse_s) ----
    let globalLse = -Infinity;
    if (globalMaxLse !== -Infinity) {
      let gs = 0.0;
      for (let s = 0; s < S; s++) {
        if (alive[s] && labLse[s] !== -Infinity) gs += Math.exp(labLse[s] - globalMaxLse);
      }
      globalLse = globalMaxLse + Math.log(gs);
    }
    if (globalLse === -Infinity || !Number.isFinite(globalLse)) {
      failed = true;
      xs.fill(NaN, t * 4, (t + 1) * 4);
      Ps.fill(NaN, t * 16, (t + 1) * 16);
      return step < T;
    }

    // ---- Global mixture moments (parallel-axis merge over 676 labels) + label pruning + global slot-weight shift ----
    let wsum = 0.0;
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const ws = Math.exp(labLse[s] - globalLse);
      wsum += ws;
    }
    const invWsum = 1.0 / wsum;

    outX.fill(0);
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const w = Math.exp(labLse[s] - globalLse) * invWsum;
      if (w === 0) continue;
      const o = s * 4;
      outX[0] += w * labX[o];
      outX[1] += w * labX[o + 1];
      outX[2] += w * labX[o + 2];
      outX[3] += w * labX[o + 3];
    }

    outP10.fill(0);
    let nAliveNow = 0;
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const rawW = Math.exp(labLse[s] - globalLse);
      const w = rawW * invWsum;
      if (w > 0) {
        const mo = s * 4;
        const po = s * 10;
        const d0 = labX[mo] - outX[0];
        const d1 = labX[mo + 1] - outX[1];
        const d2 = labX[mo + 2] - outX[2];
        const d3 = labX[mo + 3] - outX[3];
        outP10[0] += w * (labP[po] + d0 * d0);
        outP10[1] += w * (labP[po + 1] + d0 * d1);
        outP10[2] += w * (labP[po + 2] + d0 * d2);
        outP10[3] += w * (labP[po + 3] + d0 * d3);
        outP10[4] += w * (labP[po + 4] + d1 * d1);
        outP10[5] += w * (labP[po + 5] + d1 * d2);
        outP10[6] += w * (labP[po + 6] + d1 * d3);
        outP10[7] += w * (labP[po + 7] + d2 * d2);
        outP10[8] += w * (labP[po + 8] + d2 * d3);
        outP10[9] += w * (labP[po + 9] + d3 * d3);
      }

      const g0 = s * C;
      if (rawW < pruneRel) {
        alive[s] = 0;
        clw.fill(-Infinity, g0, g0 + C);
      } else {
        nAliveNow++;
        const shift = labLse[s] - globalLse;
        for (let r = 0; r < C; r++) {
          const g = g0 + r;
          const v = clw[g];
          if (v !== -Infinity) {
            const nv = v + shift;
            clw[g] = nv < -745.0 ? -Infinity : nv;
          }
        }
      }
    }
    aliveCount = nAliveNow;

    xs.set(outX, t * 4);
    unpackSym10(outP10, 0, Ps, t * 16);
    return step < T;
  }

  return {
    T,
    stepOnce,
    get step() { return step; },
    get aliveCount() { return aliveCount; },
    result() { return { x: xs, P: Ps }; },
  };
}

/**
 * Synchronously run R-prior (default Kp=5, Kk=5, L=4, pruneRel=1e-16).
 */
export function runRPrior(model, z, x0Hat, opts = {}) {
  const runner = createRPriorRunner(model, z, x0Hat, opts);
  while (runner.stepOnce()) { /* advance until completion */ }
  return runner.result();
}

export { SYM10_TO_16 };
