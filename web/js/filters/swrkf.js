/**
 * SWRKF (Huang et al.: sliding-window variational robust KF, author default parameters; mirrors
 * c/src/policykf_swrkf.c and policykf_bench/baselines/swrkf.py).
 */

import { indexFaults, normalizeZ } from '../model.js';
import {
  createKfTmp, kfMeasUpdate, kfTimeUpdate,
  matMul24_24t, matMul24_44, matMul44_44, matMul44_44t,
  matRdiv22_22, matRdiv44_44, matTrace22, matTrace44,
  matVec24, matVec44, symmetrize44, vecNorm4,
} from '../mat.js';

const DEFAULT_ROU = 1.0 - Math.exp(-4.0); // 0.9816843611112658

/**
 * Run SWRKF (default parameters: N=2, L=10, rou=1-exp(-4), omega=5, nu=5, taoQ=5, taoR=5, epsilon=1e-8).
 */
export function runSWRKF(model, z, x0Hat, opts = {}) {
  const N = opts.N ?? 2;
  const L = opts.L ?? 10;
  const rou = opts.rou ?? DEFAULT_ROU;
  const omega = opts.omega ?? 5.0;
  const nu = opts.nu ?? 5.0;
  const taoQ = opts.taoQ ?? 5.0;
  const taoR = opts.taoR ?? 5.0;
  const epsilon = opts.epsilon ?? 1e-8;

  const { zFlat, T } = normalizeZ(z);
  const faultMap = indexFaults(opts.faults);

  const F = model.F, H = model.H;
  const x = Float64Array.from(x0Hat);
  const P = new Float64Array(model.P0);
  const Q = new Float64Array(model.Q0);
  const R = new Float64Array(model.R0);

  // Sliding-window history (keeps at most L entries)
  const xkkA = Array.from({ length: L + 1 }, () => new Float64Array(4));
  const PkkA = Array.from({ length: L + 1 }, () => new Float64Array(16));
  const ykkA = new Float64Array(L + 1);
  const YkkA = Array.from({ length: L + 1 }, () => new Float64Array(16));
  const ukkA = new Float64Array(L + 1);
  const UkkA = Array.from({ length: L + 1 }, () => new Float64Array(4));
  let nA = 1;
  xkkA[0].set(x);
  PkkA[0].set(P);
  ykkA[0] = taoQ;
  for (let i = 0; i < 16; i++) YkkA[0][i] = taoQ * model.Q0[i];
  ukkA[0] = taoR;
  for (let i = 0; i < 4; i++) UkkA[0][i] = taoR * model.R0[i];

  const zA = new Float64Array(L * 2);
  const ksi = new Float64Array(L);
  const lambda = new Float64Array(L);
  let nzWin = 0;
  let nw = 0;

  // Workspace buffers
  const xkA = Array.from({ length: L + 1 }, () => new Float64Array(4));
  const PkA = Array.from({ length: L + 1 }, () => new Float64Array(16));
  const Qm = Array.from({ length: L }, () => new Float64Array(16));
  const Rm = Array.from({ length: L }, () => new Float64Array(4));
  const FQA = Array.from({ length: L }, () => new Float64Array(16));
  const FRA = Array.from({ length: L }, () => new Float64Array(4));

  const xk1k = new Float64Array(4);
  const Pk1k = new Float64Array(16);
  const FP = new Float64Array(16);
  const xkkI = new Float64Array(4);
  const dx = new Float64Array(4);
  const Yk1k = new Float64Array(16);
  const Uk1k = new Float64Array(4);
  const Ykk = new Float64Array(16);
  const Ukk = new Float64Array(4);

  const xkN = new Float64Array(4);
  const PkN = new Float64Array(16);
  const Ak = new Float64Array(16);
  const Bk = new Float64Array(4);
  const xkk1 = new Float64Array(4);
  const Pkk1 = new Float64Array(16);
  const PF = new Float64Array(16);
  const Gk1 = new Float64Array(16);
  const dxs = new Float64Array(4);
  const Gdx = new Float64Array(4);
  const xk1N = new Float64Array(4);
  const Dp = new Float64Array(16);
  const GD = new Float64Array(16);
  const GDG = new Float64Array(16);
  const Pk1N = new Float64Array(16);
  const Pk1kN = new Float64Array(16);
  const FPk = new Float64Array(16);
  const FPs = new Float64Array(16);
  const FPF = new Float64Array(16);
  const Fx = new Float64Array(4);
  const err = new Float64Array(4);
  const rVec = new Float64Array(2);
  const HP = new Float64Array(8);
  const HPH = new Float64Array(4);
  const X44 = new Float64Array(16);
  const X22 = new Float64Array(4);
  const kfTmp = createKfTmp();

  const xs = new Float64Array(T * 4);
  const Ps = new Float64Array(T * 16);

  const alphaConst = 0.5 * (omega + 4);
  const aNuConst = 0.5 * (nu + 2);

  for (let step = 0; step < T; step++) {
    const t = step + 1;
    const z0 = zFlat[2 * step], z1 = zFlat[2 * step + 1];

    // Maintain measurement window zA and scale windows ksi, lambda
    if (t <= L) {
      zA[2 * nzWin] = z0;
      zA[2 * nzWin + 1] = z1;
      nzWin++;
      ksi[nw] = 1.0;
      lambda[nw] = 1.0;
      nw++;
    } else {
      for (let k = 0; k < L - 1; k++) {
        zA[2 * k] = zA[2 * (k + 1)];
        zA[2 * k + 1] = zA[2 * (k + 1) + 1];
        ksi[k] = ksi[k + 1];
        lambda[k] = lambda[k + 1];
      }
      zA[2 * (L - 1)] = z0;
      zA[2 * (L - 1) + 1] = z1;
      ksi[L - 1] = 1.0;
      lambda[L - 1] = 1.0;
    }
    const M = t <= L ? t : L;

    const rM = Math.pow(rou, M);
    const yk1k = rM * ykkA[0];
    const uk1k = rM * ukkA[0];
    for (let i = 0; i < 16; i++) Yk1k[i] = rM * YkkA[0][i];
    for (let i = 0; i < 4; i++) Uk1k[i] = rM * UkkA[0][i];

    xkA[0].set(xkkA[0]);
    PkA[0].set(PkkA[0]);
    x.fill(0);
    P.set(PkkA[0]);
    let ykk = yk1k;
    let ukk = uk1k;
    Ykk.set(Yk1k);
    Ukk.set(Uk1k);

    for (let it = 1; it <= N; it++) {
      xkkI.set(x);

      // Forward M-step KF
      for (let k = 0; k < M; k++) {
        const ks = ksi[k];
        const lb = lambda[k];
        const qmk = Qm[k];
        const rmk = Rm[k];
        for (let i = 0; i < 16; i++) qmk[i] = Q[i] / ks;
        kfTimeUpdate(xk1k, Pk1k, xkA[k], PkA[k], F, qmk, FP);
        for (let i = 0; i < 4; i++) rmk[i] = R[i] / lb;
        kfMeasUpdate(xkA[k + 1], PkA[k + 1], xk1k, Pk1k, H, rmk, zA[2 * k], zA[2 * k + 1], kfTmp);
        symmetrize44(PkA[k + 1]);
      }
      x.set(xkA[M]);
      P.set(PkA[M]);

      // Backward RTS smoother and noise second moments
      xkN.set(xkA[M]);
      PkN.set(PkA[M]);
      Ak.fill(0);
      Bk.fill(0);

      for (let j = M - 1; j >= 0; j--) {
        kfTimeUpdate(xkk1, Pkk1, xkA[j], PkA[j], F, Qm[j], FP);
        matMul44_44t(PF, PkA[j], F);
        matRdiv44_44(Gk1, PF, Pkk1);

        for (let a = 0; a < 4; a++) dxs[a] = xkN[a] - xkk1[a];
        matVec44(Gdx, Gk1, dxs);
        for (let a = 0; a < 4; a++) xk1N[a] = xkA[j][a] + Gdx[a];

        for (let i = 0; i < 16; i++) Dp[i] = PkN[i] - Pkk1[i];
        matMul44_44(GD, Gk1, Dp);
        matMul44_44t(GDG, GD, Gk1);
        for (let i = 0; i < 16; i++) Pk1N[i] = PkA[j][i] + GDG[i];

        matMul44_44(Pk1kN, Gk1, PkN);
        matMul44_44(FPk, F, Pk1kN);
        matMul44_44(FPs, F, Pk1N);
        matMul44_44t(FPF, FPs, F);
        matVec44(Fx, F, xk1N);
        for (let a = 0; a < 4; a++) err[a] = xkN[a] - Fx[a];
        const fq = FQA[j];
        const ksj = ksi[j];
        for (let a = 0; a < 4; a++) {
          for (let b = 0; b < 4; b++) {
            const idx = a * 4 + b;
            const v = PkN[idx] - FPk[b * 4 + a] - FPk[idx] + FPF[idx] + err[a] * err[b];
            fq[idx] = v;
            Ak[idx] += v * ksj;
          }
        }

        matVec24(rVec, H, xkN);
        rVec[0] = zA[2 * j] - rVec[0];
        rVec[1] = zA[2 * j + 1] - rVec[1];
        matMul24_44(HP, H, PkN);
        matMul24_24t(HPH, HP, H);
        const fr = FRA[j];
        const lbj = lambda[j];
        for (let a = 0; a < 2; a++) {
          for (let b = 0; b < 2; b++) {
            const idx = a * 2 + b;
            const v = rVec[a] * rVec[b] + HPH[idx];
            fr[idx] = v;
            Bk[idx] += v * lbj;
          }
        }

        xkN.set(xk1N);
        PkN.set(Pk1N);
      }

      // Convergence criterion (requires it >= 2)
      for (let i = 0; i < 4; i++) dx[i] = x[i] - xkkI[i];
      const td = vecNorm4(dx) / vecNorm4(x);
      if (it >= 2 && td <= epsilon) break;

      // Student-t scales ksi, lambda
      for (let j = 0; j < M; j++) {
        matRdiv44_44(X44, FQA[j], Q);
        const beta = 0.5 * (omega + matTrace44(X44));
        matRdiv22_22(X22, FRA[j], R);
        const bNu = 0.5 * (nu + matTrace22(X22));
        const ks = alphaConst / beta;
        const lb = aNuConst / bNu;
        ksi[j] = ks < 1e-16 ? 1e-16 : ks;
        lambda[j] = lb < 1e-16 ? 1e-16 : lb;
      }

      // Inverse-Wishart update for Q, R
      ykk = yk1k + M;
      ukk = uk1k + M;
      for (let i = 0; i < 16; i++) {
        Ykk[i] = Yk1k[i] + Ak[i];
        Q[i] = Ykk[i] / ykk;
      }
      for (let i = 0; i < 4; i++) {
        Ukk[i] = Uk1k[i] + Bk[i];
        R[i] = Ukk[i] / ukk;
      }
      symmetrize44(Q);
      const rOff = 0.5 * (R[1] + R[2]);
      R[1] = rOff; R[2] = rOff;
    }

    // Push to sliding-window history (drop oldest entry when t >= L)
    if (t >= L) {
      for (let k = 0; k < nA - 1; k++) {
        xkkA[k].set(xkkA[k + 1]);
        PkkA[k].set(PkkA[k + 1]);
        ykkA[k] = ykkA[k + 1];
        YkkA[k].set(YkkA[k + 1]);
        ukkA[k] = ukkA[k + 1];
        UkkA[k].set(UkkA[k + 1]);
      }
      nA--;
    }
    xkkA[nA].set(x);
    PkkA[nA].set(P);
    ykkA[nA] = ykk;
    YkkA[nA].set(Ykk);
    ukkA[nA] = ukk;
    UkkA[nA].set(Ukk);
    nA++;

    // Fault injection (E8 hook: perturb current estimate and covariance, and sync back to the tail of the window)
    if (faultMap && faultMap.has(step)) {
      for (const ev of faultMap.get(step)) {
        if (ev.dx !== 0 || ev.dy !== 0 || ev.scale !== 1) {
          x[0] += ev.dx;
          x[1] += ev.dy;
          for (let i = 0; i < 16; i++) P[i] *= ev.scale;
          xkkA[nA - 1].set(x);
          PkkA[nA - 1].set(P);
        }
      }
    }

    xs.set(x, step * 4);
    Ps.set(P, step * 16);
  }

  return { x: xs, P: Ps };
}
