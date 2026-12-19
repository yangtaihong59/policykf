/**
 * GPB1 (static hyperparameter bank x per-label GPB-L, default p3k3 L1; mirrors
 * c/src/policykf_gpb.c and policykf_bench/baselines/bayes_ref/kernels.py, prior.py).
 *
 * The label bank is constructed under the balanced_persistence prior: p ~ U[0.01, 0.20],
 * kappa ~ logU[50, 2000], using Gauss-Legendre quadrature nodes; each label has 4 branches
 * (process/measurement contamination on/off), with pruning threshold pruneRel = 1e-16.
 */

import { indexFaults, normalizeZ } from '../model.js';
import { matMul44_44, matMul44_44t, matVec44 } from '../mat.js';

const GPB_K = 4;
const GPB_LOG2PI = Math.log(2 * Math.PI);
const DEFAULT_PRUNE_REL = 1e-16;

/** n-point Gauss-Legendre nodes (ascending) and weights on [-1, 1]. */
function gaussLegendre(n) {
  const x = new Float64Array(n);
  const w = new Float64Array(n);
  const half = (n + 1) >> 1;
  for (let i = 0; i < half; i++) {
    let z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5));
    let pp = 1;
    for (let it = 0; it < 100; it++) {
      let p1 = 1, p2 = 0;
      for (let j = 1; j <= n; j++) {
        const p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1);
      const z1 = z;
      z = z1 - p1 / pp;
      if (Math.abs(z - z1) <= 1e-16) break;
    }
    if (2 * i + 1 === n) z = 0;
    x[i] = -z;
    x[n - 1 - i] = z;
    const wi = 2 / ((1 - z * z) * pp * pp);
    w[i] = wi;
    w[n - 1 - i] = wi;
  }
  return { x, w };
}

/** K-point quadrature nodes and normalized log-weights on [lo, hi]. */
function quadNodes(K, lo, hi) {
  const { x, w } = gaussLegendre(K);
  let wsum = 0;
  for (let i = 0; i < K; i++) wsum += w[i];
  const node = new Float64Array(K);
  const logw = new Float64Array(K);
  for (let i = 0; i < K; i++) {
    node[i] = 0.5 * (hi - lo) * x[i] + 0.5 * (hi + lo);
    logw[i] = Math.log(w[i] / wsum);
  }
  return { node, logw };
}

const _bankCache = new Map();

/** Build the static hyperparameter label bank matching prior.build_bank (cached by (Kp, Kk)). */
export function buildGpbBank(Kp = 3, Kk = 3) {
  const key = `${Kp},${Kk}`;
  if (_bankCache.has(key)) return _bankCache.get(key);

  const share = [0.20, 0.05, 0.05, 0.05];
  const hasProc = [0, 0, 1, 1];
  const hasMeas = [0, 1, 0, 1];
  const { node: pn, logw: pw } = quadNodes(Kp, 0.01, 0.20);
  const { node: knLog, logw: kw } = quadNodes(Kk, Math.log(50.0), Math.log(2000.0));
  const kn = new Float64Array(Kk);
  for (let j = 0; j < Kk; j++) kn[j] = Math.exp(knLog[j]);

  let ssum = 0;
  for (let c = 0; c < 4; c++) ssum += share[c];
  const cw = share.map((v) => Math.log(v / ssum));

  const a = Kp * Kk;
  const S = (a + 1) * (a + 1);
  const sq = new Float64Array(S * 4);
  const sr = new Float64Array(S * 4);
  const lp = new Float64Array(S * 4);
  const lw0 = new Float64Array(S);

  let s = 0;
  for (let c = 0; c < 4; c++) {
    const nq = hasProc[c] ? a : 1;
    const nr = hasMeas[c] ? a : 1;
    for (let iq = 0; iq < nq; iq++) {
      for (let ir = 0; ir < nr; ir++) {
        const pq = hasProc[c] ? pn[(iq / Kk) | 0] : 0.0;
        const kq = hasProc[c] ? kn[iq % Kk] : 1.0;
        const wq = hasProc[c] ? pw[(iq / Kk) | 0] + kw[iq % Kk] : 0.0;
        const pr = hasMeas[c] ? pn[(ir / Kk) | 0] : 0.0;
        const kr = hasMeas[c] ? kn[ir % Kk] : 1.0;
        const wr = hasMeas[c] ? pw[(ir / Kk) | 0] + kw[ir % Kk] : 0.0;
        const base = s * 4;
        for (let bq = 0; bq < 2; bq++) {
          for (let br = 0; br < 2; br++) {
            const k = 2 * bq + br;
            sq[base + k] = bq ? kq : 1.0;
            sr[base + k] = br ? kr : 1.0;
            lp[base + k] = (bq ? Math.log(pq) : Math.log1p(-pq))
              + (br ? Math.log(pr) : Math.log1p(-pr));
          }
        }
        lw0[s] = cw[c] + wq + wr;
        s++;
      }
    }
  }
  const bank = { S, sq, sr, lp, lw0 };
  _bankCache.set(key, bank);
  return bank;
}

/**
 * Run GPB1 (default Kp=3, Kk=3, L=1).
 * @param {object} model  trackset() model (requires H = [I2 0])
 * @param {Float64Array|Array} z  measurement sequence [T, 2]
 * @param {Float64Array|Array} x0Hat  initial state estimate [4]
 * @param {object} [opts]  { Kp=3, Kk=3, L=1, pruneRel=1e-16, faults=[] }
 */
export function runGPB1(model, z, x0Hat, opts = {}) {
  const Kp = opts.Kp ?? 3;
  const Kk = opts.Kk ?? 3;
  const L = opts.L ?? 1;
  const pruneRel = opts.pruneRel ?? DEFAULT_PRUNE_REL;
  const { zFlat, T } = normalizeZ(z);
  const faultMap = indexFaults(opts.faults);

  const bank = buildGpbBank(Kp, Kk);
  const S = bank.S;
  const C = GPB_K ** L;
  const SC = S * C;
  const CK = C * GPB_K;
  const SCK = SC * GPB_K;

  const F = model.F;
  const Q = model.Q0;
  const R = model.R0;

  // Active slot states and candidate states (compact flat arrays to avoid object allocations)
  const cm = new Float64Array(SC * 4);
  const cP = new Float64Array(SC * 16);
  const clw = new Float64Array(SC);
  const aw = new Float64Array(SC);
  const alive = new Uint8Array(S);
  const nm = new Float64Array(SCK * 4);
  const nP = new Float64Array(SCK * 16);
  const nlw = new Float64Array(SCK);

  clw.fill(-Infinity);
  for (let s = 0; s < S; s++) {
    const g = s * C;
    clw[g] = bank.lw0[s];
    const mOff = g * 4;
    const pOff = g * 16;
    for (let i = 0; i < 4; i++) cm[mOff + i] = x0Hat[i];
    for (let i = 0; i < 16; i++) cP[pOff + i] = model.P0[i];
    alive[s] = 1;
  }

  // Scratch buffers
  const mBuf = new Float64Array(4);
  const PBuf = new Float64Array(16);
  const FP = new Float64Array(16);
  const mp = new Float64Array(4);
  const Pp = new Float64Array(16);
  const Pk = new Float64Array(16);
  const outX = new Float64Array(4);
  const outP = new Float64Array(16);

  const xs = new Float64Array(T * 4);
  const Ps = new Float64Array(T * 16);
  let failed = false;

  for (let step = 0; step < T; step++) {
    if (failed) {
      xs.fill(NaN, step * 4, (step + 1) * 4);
      Ps.fill(NaN, step * 16, (step + 1) * 16);
      continue;
    }

    const z0 = zFlat[2 * step];
    const z1 = zFlat[2 * step + 1];

    // 1. Expand surviving parent slots and run branch updates
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const labOff = s * 4;
      for (let j = 0; j < C; j++) {
        const g = s * C + j;
        const cBase = g * GPB_K;
        nlw[cBase] = -Infinity;
        nlw[cBase + 1] = -Infinity;
        nlw[cBase + 2] = -Infinity;
        nlw[cBase + 3] = -Infinity;
        const glw = clw[g];
        if (glw === -Infinity) continue;

        // Predict mp = F*m, Pp = F*P*F^T
        const mOff = g * 4;
        const pOff = g * 16;
        for (let i = 0; i < 4; i++) mBuf[i] = cm[mOff + i];
        for (let i = 0; i < 16; i++) PBuf[i] = cP[pOff + i];
        matVec44(mp, F, mBuf);
        matMul44_44(FP, F, PBuf);
        matMul44_44t(Pp, FP, F);

        const y0 = z0 - mp[0];
        const y1 = z1 - mp[1];

        for (let k = 0; k < GPB_K; k++) {
          const lpk = bank.lp[labOff + k];
          if (lpk === -Infinity) continue;

          const sqk = bank.sq[labOff + k];
          const srk = bank.sr[labOff + k];
          for (let i = 0; i < 16; i++) Pk[i] = Pp[i] + sqk * Q[i];

          const s00 = Pk[0] + srk * R[0];
          const s01 = Pk[1] + srk * R[1];
          const s10 = Pk[4] + srk * R[2];
          const s11 = Pk[5] + srk * R[3];
          const det = s00 * s11 - s01 * s10;
          if (!(det > 0) || !(s00 > 0)) {
            nlw[cBase + k] = -Infinity;
            continue;
          }

          const i00 = s11 / det;
          const i01 = -s01 / det;
          const i10 = -s10 / det;
          const i11 = s00 / det;
          const quad = y0 * (i00 * y0 + i01 * y1) + y1 * (i10 * y0 + i11 * y1);
          const ll = -0.5 * quad - 0.5 * Math.log(det) - GPB_LOG2PI;

          const c = cBase + k;
          const nmOff = c * 4;
          const nPOff = c * 16;
          for (let a = 0; a < 4; a++) {
            const pkA0 = Pk[a * 4];
            const pkA1 = Pk[a * 4 + 1];
            const k0 = pkA0 * i00 + pkA1 * i10;
            const k1 = pkA0 * i01 + pkA1 * i11;
            nm[nmOff + a] = mp[a] + k0 * y0 + k1 * y1;
            const rowOff = nPOff + a * 4;
            for (let b = 0; b < 4; b++) {
              nP[rowOff + b] = Pk[a * 4 + b] - (k0 * Pk[b] + k1 * Pk[4 + b]);
            }
          }
          // Symmetrize
          for (let a = 0; a < 4; a++) {
            for (let b = a + 1; b < 4; b++) {
              const avg = 0.5 * (nP[nPOff + a * 4 + b] + nP[nPOff + b * 4 + a]);
              nP[nPOff + a * 4 + b] = avg;
              nP[nPOff + b * 4 + a] = avg;
            }
          }
          nlw[c] = glw + lpk + ll;
        }
      }
    }

    // 2. Step log-evidence lse = log sum exp(nlw)
    let mx = -Infinity;
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const c0 = s * CK;
      for (let c = c0; c < c0 + CK; c++) {
        if (nlw[c] > mx) mx = nlw[c];
      }
    }
    let lse = -Infinity;
    if (mx !== -Infinity) {
      let ssum = 0;
      for (let s = 0; s < S; s++) {
        if (!alive[s]) continue;
        const c0 = s * CK;
        for (let c = c0; c < c0 + CK; c++) {
          ssum += Math.exp(nlw[c] - mx);
        }
      }
      lse = mx + Math.log(ssum);
    }
    if (lse === -Infinity || !Number.isFinite(lse)) {
      failed = true;
      xs.fill(NaN, step * 4, (step + 1) * 4);
      Ps.fill(NaN, step * 16, (step + 1) * 16);
      continue;
    }

    // Fault injection (E8 hook: apply identical shift and scaling to every posterior component after lse and before moment merging)
    if (faultMap && faultMap.has(step)) {
      for (const ev of faultMap.get(step)) {
        if (ev.dx !== 0 || ev.dy !== 0 || ev.scale !== 1) {
          for (let s = 0; s < S; s++) {
            if (!alive[s]) continue;
            const c0 = s * CK;
            for (let c = c0; c < c0 + CK; c++) {
              nm[c * 4] += ev.dx;
              nm[c * 4 + 1] += ev.dy;
              const pOff = c * 16;
              for (let i = 0; i < 16; i++) nP[pOff + i] *= ev.scale;
            }
          }
        }
      }
    }

    // 3. Store normalized candidate weights e = exp(nlw - lse) in-place in nlw
    let wsum = 0;
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const c0 = s * CK;
      for (let c = c0; c < c0 + CK; c++) {
        const e = Math.exp(nlw[c] - lse);
        nlw[c] = e;
        wsum += e;
      }
    }

    // 4. Mixture moments (output mean and covariance)
    outX.fill(0);
    outP.fill(0);
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const c0 = s * CK;
      for (let c = c0; c < c0 + CK; c++) {
        const w = nlw[c] / wsum;
        if (w === 0) continue;
        const mOff = c * 4;
        outX[0] += w * nm[mOff];
        outX[1] += w * nm[mOff + 1];
        outX[2] += w * nm[mOff + 2];
        outX[3] += w * nm[mOff + 3];
      }
    }
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const c0 = s * CK;
      for (let c = c0; c < c0 + CK; c++) {
        const w = nlw[c] / wsum;
        if (w === 0) continue;
        const mOff = c * 4;
        const pOff = c * 16;
        const d0 = nm[mOff] - outX[0];
        const d1 = nm[mOff + 1] - outX[1];
        const d2 = nm[mOff + 2] - outX[2];
        const d3 = nm[mOff + 3] - outX[3];
        const dv = [d0, d1, d2, d3];
        for (let a = 0; a < 4; a++) {
          const da = dv[a];
          const rOff = a * 4;
          for (let b = 0; b < 4; b++) {
            outP[rOff + b] += w * (nP[pOff + rOff + b] + da * dv[b]);
          }
        }
      }
    }

    xs.set(outX, step * 4);
    Ps.set(outP, step * 16);

    // 5 & 6. GPB-L slot merging and label pruning
    for (let s = 0; s < S; s++) {
      if (!alive[s]) continue;
      const g0 = s * C;
      for (let r = 0; r < C; r++) {
        const g = g0 + r;
        aw[g] = 0;
        clw[g] = -Infinity;
        cm.fill(0, g * 4, g * 4 + 4);
        cP.fill(0, g * 16, g * 16 + 16);
      }
      for (let j = 0; j < C; j++) {
        for (let k = 0; k < GPB_K; k++) {
          const c = (g0 + j) * GPB_K + k;
          const e = nlw[c];
          if (e === 0) continue;
          const d = g0 + ((j * GPB_K + k) % C);
          aw[d] += e;
          const dOff = d * 4;
          const cOff = c * 4;
          cm[dOff] += e * nm[cOff];
          cm[dOff + 1] += e * nm[cOff + 1];
          cm[dOff + 2] += e * nm[cOff + 2];
          cm[dOff + 3] += e * nm[cOff + 3];
        }
      }
      for (let r = 0; r < C; r++) {
        const g = g0 + r;
        const awg = aw[g];
        if (awg > 0) {
          const mOff = g * 4;
          cm[mOff] /= awg;
          cm[mOff + 1] /= awg;
          cm[mOff + 2] /= awg;
          cm[mOff + 3] /= awg;
        }
      }
      for (let j = 0; j < C; j++) {
        for (let k = 0; k < GPB_K; k++) {
          const c = (g0 + j) * GPB_K + k;
          const e = nlw[c];
          if (e === 0) continue;
          const d = g0 + ((j * GPB_K + k) % C);
          const dmOff = d * 4;
          const cmOff = c * 4;
          const dpOff = d * 16;
          const cpOff = c * 16;
          const d0 = nm[cmOff] - cm[dmOff];
          const d1 = nm[cmOff + 1] - cm[dmOff + 1];
          const d2 = nm[cmOff + 2] - cm[dmOff + 2];
          const d3 = nm[cmOff + 3] - cm[dmOff + 3];
          const dv = [d0, d1, d2, d3];
          for (let a = 0; a < 4; a++) {
            const da = dv[a];
            const rOff = a * 4;
            for (let b = 0; b < 4; b++) {
              cP[dpOff + rOff + b] += e * (nP[cpOff + rOff + b] + da * dv[b]);
            }
          }
        }
      }
      let tot = 0;
      for (let r = 0; r < C; r++) {
        const g = g0 + r;
        const awg = aw[g];
        if (awg > 0) {
          const pOff = g * 16;
          for (let i = 0; i < 16; i++) cP[pOff + i] /= awg;
          for (let a = 0; a < 4; a++) {
            for (let b = a + 1; b < 4; b++) {
              const v = 0.5 * (cP[pOff + a * 4 + b] + cP[pOff + b * 4 + a]);
              cP[pOff + a * 4 + b] = v;
              cP[pOff + b * 4 + a] = v;
            }
          }
          clw[g] = Math.log(awg);
        }
        tot += awg;
      }
      if (tot < pruneRel) {
        alive[s] = 0;
        for (let r = 0; r < C; r++) clw[g0 + r] = -Infinity;
      }
    }
  }

  return { x: xs, P: Ps };
}
