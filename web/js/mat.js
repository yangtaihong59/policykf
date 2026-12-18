/**
 * Fixed-size small-matrix Float64 operations (row-major; mirrors c/include/policykf_mat.h and c/src/policykf_kf.c).
 *
 * Conventions:
 *   - 4x4 matrices are Float64Array(16); 2x4 or 4x2 are length 8; 2x2 are length 4;
 *   - Linear solves and inverses use partial-pivoting LU (matching LAPACK dgetf2/dgetrs); on an
 *     exact zero pivot, fall back to filling +Inf (or Inf*B) matching the NumPy port's singular behavior;
 *   - Output arrays must not alias input arrays.
 */

/* ===================== Matrix-vector multiplication ===================== */

/** y[4] = A[4×4] · x[4] */
export function matVec44(y, A, x) {
  for (let i = 0; i < 4; i++) {
    const r = i * 4;
    y[i] = A[r] * x[0] + A[r + 1] * x[1] + A[r + 2] * x[2] + A[r + 3] * x[3];
  }
}

/** y[2] = H[2×4] · x[4] */
export function matVec24(y, H, x) {
  y[0] = H[0] * x[0] + H[1] * x[1] + H[2] * x[2] + H[3] * x[3];
  y[1] = H[4] * x[0] + H[5] * x[1] + H[6] * x[2] + H[7] * x[3];
}

/** y[4] = K[4×2] · v[2] */
export function matVec42(y, K, v) {
  const v0 = v[0], v1 = v[1];
  for (let i = 0; i < 4; i++) {
    y[i] = K[i * 2] * v0 + K[i * 2 + 1] * v1;
  }
}

/** y[2] = v[2]^T · A[2×2] */
export function vecMat22(y, v, A) {
  const v0 = v[0], v1 = v[1];
  y[0] = v0 * A[0] + v1 * A[2];
  y[1] = v0 * A[1] + v1 * A[3];
}

/** ||x||_2 (4-D) */
export function vecNorm4(x) {
  return Math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
}

/* ===================== Matrix-matrix multiplication ===================== */

/** C[4×4] = A[4×4] · B[4×4] */
export function matMul44_44(C, A, B) {
  for (let i = 0; i < 4; i++) {
    const r = i * 4;
    const a0 = A[r], a1 = A[r + 1], a2 = A[r + 2], a3 = A[r + 3];
    for (let j = 0; j < 4; j++) {
      C[r + j] = a0 * B[j] + a1 * B[4 + j] + a2 * B[8 + j] + a3 * B[12 + j];
    }
  }
}

/** C[4×4] = A[4×4] · B[4×4]^T */
export function matMul44_44t(C, A, B) {
  for (let i = 0; i < 4; i++) {
    const ra = i * 4;
    const a0 = A[ra], a1 = A[ra + 1], a2 = A[ra + 2], a3 = A[ra + 3];
    for (let j = 0; j < 4; j++) {
      const rb = j * 4;
      C[ra + j] = a0 * B[rb] + a1 * B[rb + 1] + a2 * B[rb + 2] + a3 * B[rb + 3];
    }
  }
}

/** C[2×4] = H[2×4] · P[4×4] */
export function matMul24_44(C, H, P) {
  for (let i = 0; i < 2; i++) {
    const r = i * 4;
    const h0 = H[r], h1 = H[r + 1], h2 = H[r + 2], h3 = H[r + 3];
    for (let j = 0; j < 4; j++) {
      C[r + j] = h0 * P[j] + h1 * P[4 + j] + h2 * P[8 + j] + h3 * P[12 + j];
    }
  }
}

/** S[2×2] = A[2×4] · H[2×4]^T */
export function matMul24_24t(S, A, H) {
  for (let i = 0; i < 2; i++) {
    const ra = i * 4;
    for (let j = 0; j < 2; j++) {
      const rh = j * 4;
      S[i * 2 + j] = A[ra] * H[rh] + A[ra + 1] * H[rh + 1] + A[ra + 2] * H[rh + 2] + A[ra + 3] * H[rh + 3];
    }
  }
}

/** S[2×2] = A[2×4] · B[4×2] */
export function matMul24_42(S, A, B) {
  for (let i = 0; i < 2; i++) {
    const ra = i * 4;
    for (let j = 0; j < 2; j++) {
      S[i * 2 + j] = A[ra] * B[j] + A[ra + 1] * B[2 + j] + A[ra + 2] * B[4 + j] + A[ra + 3] * B[6 + j];
    }
  }
}

/** C[4×2] = P[4×4] · H[2×4]^T */
export function matMul44_24t(C, P, H) {
  for (let i = 0; i < 4; i++) {
    const rp = i * 4;
    for (let j = 0; j < 2; j++) {
      const rh = j * 4;
      C[i * 2 + j] = P[rp] * H[rh] + P[rp + 1] * H[rh + 1] + P[rp + 2] * H[rh + 2] + P[rp + 3] * H[rh + 3];
    }
  }
}

/** C[4×4] = K[4×2] · H[2×4] */
export function matMul42_24(C, K, H) {
  for (let i = 0; i < 4; i++) {
    const k0 = K[i * 2], k1 = K[i * 2 + 1];
    const r = i * 4;
    for (let j = 0; j < 4; j++) {
      C[r + j] = k0 * H[j] + k1 * H[4 + j];
    }
  }
}

/** C[4×2] = K[4×2] · S[2×2] */
export function matMul42_22(C, K, S) {
  const s00 = S[0], s01 = S[1], s10 = S[2], s11 = S[3];
  for (let i = 0; i < 4; i++) {
    const k0 = K[i * 2], k1 = K[i * 2 + 1];
    C[i * 2] = k0 * s00 + k1 * s10;
    C[i * 2 + 1] = k0 * s01 + k1 * s11;
  }
}

/** C[4×4] = A[4×2] · B[4×2]^T */
export function matMul42_42t(C, A, B) {
  for (let i = 0; i < 4; i++) {
    const a0 = A[i * 2], a1 = A[i * 2 + 1];
    const r = i * 4;
    for (let j = 0; j < 4; j++) {
      C[r + j] = a0 * B[j * 2] + a1 * B[j * 2 + 1];
    }
  }
}

/** Trace */
export function matTrace44(A) { return A[0] + A[5] + A[10] + A[15]; }
export function matTrace22(A) { return A[0] + A[3]; }

/** In-place 4x4 symmetrization */
export function symmetrize44(P) {
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      const v = 0.5 * (P[i * 4 + j] + P[j * 4 + i]);
      P[i * 4 + j] = v;
      P[j * 4 + i] = v;
    }
  }
}

/* ===================== Partial-pivoting LU (n <= 4) ===================== */

// Module-level reusable scratch buffers (synchronous single-threaded; avoids hot-loop allocations)
const _lu = new Float64Array(16);
const _piv = new Int32Array(4);
const _col = new Float64Array(4);
const _aTmp = new Float64Array(16);
const _bTmp = new Float64Array(16);
const _xTmp = new Float64Array(16);

function luFactor(n, a, piv) {
  let info = 0;
  for (let k = 0; k < n; k++) {
    let p = k;
    let best = Math.abs(a[k * 4 + k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(a[i * 4 + k]);
      if (v > best) { best = v; p = i; }
    }
    piv[k] = p;
    if (a[p * 4 + k] === 0) {
      if (info === 0) info = k + 1;
      continue;
    }
    if (p !== k) {
      for (let j = 0; j < n; j++) {
        const tmp = a[k * 4 + j];
        a[k * 4 + j] = a[p * 4 + j];
        a[p * 4 + j] = tmp;
      }
    }
    const rp = 1.0 / a[k * 4 + k];
    for (let i = k + 1; i < n; i++) {
      const lik = a[i * 4 + k] * rp;
      a[i * 4 + k] = lik;
      for (let j = k + 1; j < n; j++) {
        a[i * 4 + j] -= lik * a[k * 4 + j];
      }
    }
  }
  return info;
}

function luSolveVec(n, lu, piv, b) {
  for (let k = 0; k < n; k++) {
    const p = piv[k];
    if (p !== k) {
      const tmp = b[k]; b[k] = b[p]; b[p] = tmp;
    }
  }
  for (let k = 0; k < n; k++) {
    const bk = b[k];
    for (let i = k + 1; i < n; i++) b[i] -= bk * lu[i * 4 + k];
  }
  for (let k = n - 1; k >= 0; k--) {
    const bk = b[k] / lu[k * 4 + k];
    b[k] = bk;
    for (let i = 0; i < k; i++) b[i] -= bk * lu[i * 4 + k];
  }
}

function luSolve(n, nrhs, X, A, B) {
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) _lu[i * 4 + j] = A[i * 4 + j];
  const info = luFactor(n, _lu, _piv);
  if (info !== 0) {
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < nrhs; j++) {
        let s = 0;
        for (let k = 0; k < n; k++) s += Infinity * B[k * 4 + j];
        X[i * 4 + j] = s;
      }
    }
    return info;
  }
  for (let j = 0; j < nrhs; j++) {
    for (let i = 0; i < n; i++) _col[i] = B[i * 4 + j];
    luSolveVec(n, _lu, _piv, _col);
    for (let i = 0; i < n; i++) X[i * 4 + j] = _col[i];
  }
  return 0;
}

function luInverse(n, X, A) {
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) _lu[i * 4 + j] = A[i * 4 + j];
  const info = luFactor(n, _lu, _piv);
  if (info !== 0) {
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) X[i * 4 + j] = Infinity;
    return info;
  }
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) _col[i] = i === j ? 1.0 : 0.0;
    luSolveVec(n, _lu, _piv, _col);
    for (let i = 0; i < n; i++) X[i * 4 + j] = _col[i];
  }
  return 0;
}

/** X[4×4] = A[4×4]⁻¹ · B[4×4] */
export function matSolve44(X, A, B) {
  return luSolve(4, 4, X, A, B);
}

/** X[2×2] = A[2×2]⁻¹ · B[2×2] */
export function matSolve22(X, A, B) {
  _aTmp[0] = A[0]; _aTmp[1] = A[1]; _aTmp[4] = A[2]; _aTmp[5] = A[3];
  _bTmp[0] = B[0]; _bTmp[1] = B[1]; _bTmp[4] = B[2]; _bTmp[5] = B[3];
  const info = luSolve(2, 2, _xTmp, _aTmp, _bTmp);
  X[0] = _xTmp[0]; X[1] = _xTmp[1]; X[2] = _xTmp[4]; X[3] = _xTmp[5];
  return info;
}

/** X[2×2] = A[2×2]⁻¹ */
export function matInv22(X, A) {
  _aTmp[0] = A[0]; _aTmp[1] = A[1]; _aTmp[4] = A[2]; _aTmp[5] = A[3];
  const info = luInverse(2, _xTmp, _aTmp);
  X[0] = _xTmp[0]; X[1] = _xTmp[1]; X[2] = _xTmp[4]; X[3] = _xTmp[5];
  return info;
}

/** X[4x2] = A[4x2] * S[2x2]^{-1} (computed as (S^T \ A^T)^T) */
export function matRdiv42_22(X, A, S) {
  _aTmp[0] = S[0]; _aTmp[1] = S[2]; _aTmp[4] = S[1]; _aTmp[5] = S[3];
  for (let i = 0; i < 2; i++)
    for (let j = 0; j < 4; j++) _bTmp[i * 4 + j] = A[j * 2 + i];
  const info = luSolve(2, 4, _xTmp, _aTmp, _bTmp);
  for (let i = 0; i < 4; i++) {
    X[i * 2] = _xTmp[i];
    X[i * 2 + 1] = _xTmp[4 + i];
  }
  return info;
}

/** X[2×2] = A[2×2] · B[2×2]⁻¹ */
export function matRdiv22_22(X, A, B) {
  _aTmp[0] = B[0]; _aTmp[1] = B[2]; _aTmp[4] = B[1]; _aTmp[5] = B[3];
  _bTmp[0] = A[0]; _bTmp[1] = A[2]; _bTmp[4] = A[1]; _bTmp[5] = A[3];
  const info = luSolve(2, 2, _xTmp, _aTmp, _bTmp);
  X[0] = _xTmp[0]; X[1] = _xTmp[4]; X[2] = _xTmp[1]; X[3] = _xTmp[5];
  return info;
}

/** X[4×4] = A[4×4] · B[4×4]⁻¹ */
export function matRdiv44_44(X, A, B) {
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++) {
      _aTmp[i * 4 + j] = B[j * 4 + i];
      _bTmp[i * 4 + j] = A[j * 4 + i];
    }
  const info = luSolve(4, 4, _xTmp, _aTmp, _bTmp);
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++) X[i * 4 + j] = _xTmp[j * 4 + i];
  return info;
}

/* ===================== Cholesky factorization ===================== */

/** Lower-triangular Cholesky factor of a 2x2 SPD matrix (symmetrized first); writes [L00, L10, L11]. */
export function chol22(A, out) {
  const a10 = 0.5 * (A[2] + A[1]);
  const L00 = Math.sqrt(A[0]);
  const L10 = a10 * (1.0 / L00);
  const L11 = Math.sqrt(A[3] - L10 * L10);
  out[0] = L00; out[1] = L10; out[2] = L11;
}

/** Lower-triangular Cholesky factor of an n x n SPD matrix (used for sampling Q0, R0, P0 in scenario generation). */
export function cholDense(A, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 0)) : s / L[j * n + j];
    }
  }
  return L;
}

/* ===================== Shared KF time-update and measurement-update primitives ===================== */

/** xk1k = F·x, Pk1k = F·P·F^T + Q */
export function kfTimeUpdate(xk1k, Pk1k, x, P, F, Q, FP) {
  matVec44(xk1k, F, x);
  matMul44_44(FP, F, P);
  matMul44_44t(Pk1k, FP, F);
  for (let i = 0; i < 16; i++) Pk1k[i] += Q[i];
}

export function createKfTmp() {
  return {
    zk1k: new Float64Array(2),
    HP: new Float64Array(8),
    Pzz: new Float64Array(4),
    Pxz: new Float64Array(8),
    K: new Float64Array(8),
    nu: new Float64Array(2),
    Knu: new Float64Array(4),
    KH: new Float64Array(16),
    KHP: new Float64Array(16),
  };
}

/** Standard KF measurement update (mirrors kf.m and policykf_kf.c) */
export function kfMeasUpdate(x, P, xk1k, Pk1k, H, R, z0, z1, t) {
  matVec24(t.zk1k, H, xk1k);
  matMul24_44(t.HP, H, Pk1k);
  matMul24_24t(t.Pzz, t.HP, H);
  for (let i = 0; i < 4; i++) t.Pzz[i] += R[i];
  matMul44_24t(t.Pxz, Pk1k, H);
  matRdiv42_22(t.K, t.Pxz, t.Pzz);
  t.nu[0] = z0 - t.zk1k[0];
  t.nu[1] = z1 - t.zk1k[1];
  matVec42(t.Knu, t.K, t.nu);
  for (let i = 0; i < 4; i++) x[i] = xk1k[i] + t.Knu[i];
  matMul42_24(t.KH, t.K, H);
  matMul44_44(t.KHP, t.KH, Pk1k);
  for (let i = 0; i < 16; i++) P[i] = Pk1k[i] - t.KHP[i];
}
