/*
 * policykf_mat.h -- Fixed-size small matrix library (row-major, static inline)
 *
 * Provides only short-named linear algebra ops (multiply, solve, invert); element-wise
 * addition, subtraction, scaling, and symmetrization are written inline as explicit loops
 * inside each filter. Function suffixes indicate operand shapes, with 't' denoting transpose
 * of the second operand:
 *     mat_mul_44_24t(C, P, H)   C = P*H^T     (4x4 times (2x4)^T -> 4x2)
 *     mat_rdiv_42_22(K, A, S)   K = A*S^-1    (MATLAB A/S, i.e., A*inv(S))
 *     mat_solve_44(X, A, B)     X = A^-1*B    (MATLAB A\B, i.e., inv(A)*B)
 * Output arrays must not alias inputs.
 *
 * Solves and inversions use partial-pivoting LU (LAPACK dgetf2/dgetrs semantics: pick first
 * row with largest absolute value in column, eliminate using reciprocal pivot). On an exact
 * zero pivot, matches reference failure handling: Python falls back to inv(A) (all +Inf)
 * multiplied by the RHS, so we likewise return Inf(n x n)*B (yielding NaN where terms are
 * zero or opposite-signed) and return a non-zero status.
 *
 * MAC counting (-DPOLICYKF_MAC_COUNT instrumented build): D(a,b,c)=abc, dot product of length k
 * counts k; LU factorization counts q(q-1)(2q-1)/6 and each RHS counts q(q-1), matching the CLU
 * convention in complexity.md. Used only to verify operation counts; undefined in timing builds.
 */
#ifndef POLICYKF_MAT_H
#define POLICYKF_MAT_H

#include "policykf_real.h"

#ifdef POLICYKF_MAC_COUNT
extern unsigned long long policykf_mac_counter;   /* Instrumented build only: global MAC counter */
#define POLICYKF_MAC(n) (policykf_mac_counter += (unsigned long long)(n))
#else
#define POLICYKF_MAC(n) ((void)0)
#endif

/* ===================== Matrix-vector products ===================== */

/* y = A*x, A is 4x4.
 * Matrix/vector parameters use pointer / pointer-to-row form (*M)[N] (identical C99 ABI to
 * M[K][N]) so GCC 12+ SLP vectorization CSEing &arr to &arr[0][0] does not trigger false
 * -Wstringop-overflow diagnostics on the implicit array-parameter access attribute. */
static inline void mat_vec_44(real_t *y, const real_t (*A)[4], const real_t *x)
{
    int i, k;
    for (i = 0; i < 4; i++) {
        real_t s = 0;
        for (k = 0; k < 4; k++)
            s += A[i][k] * x[k];
        y[i] = s;
    }
    POLICYKF_MAC(16);
}

/* y = H*x, H is 2x4 */
static inline void mat_vec_24(real_t *y, const real_t (*H)[4], const real_t *x)
{
    int i, k;
    for (i = 0; i < 2; i++) {
        real_t s = 0;
        for (k = 0; k < 4; k++)
            s += H[i][k] * x[k];
        y[i] = s;
    }
    POLICYKF_MAC(8);
}

/* y = K*v, K is 4x2 */
static inline void mat_vec_42(real_t *y, const real_t (*K)[2], const real_t *v)
{
    int i;
    for (i = 0; i < 4; i++)
        y[i] = K[i][0] * v[0] + K[i][1] * v[1];
    POLICYKF_MAC(8);
}

/* y = v^T * A (row vector times 2x2) */
static inline void vec_mat_22(real_t *y, const real_t *v, const real_t (*A)[2])
{
    int j;
    for (j = 0; j < 2; j++)
        y[j] = v[0] * A[0][j] + v[1] * A[1][j];
    POLICYKF_MAC(4);
}

/* ||x||_2, 4-D (dot product of length 4) */
static inline real_t vec_norm4(const real_t *x)
{
    real_t s = 0;
    int i;
    for (i = 0; i < 4; i++)
        s += x[i] * x[i];
    POLICYKF_MAC(4);
    return real_sqrt(s);
}

/* ===================== Matrix-matrix products ===================== */

/* C = A*B, 4x4 * 4x4 */
static inline void mat_mul_44_44(real_t (*C)[4], const real_t (*A)[4], const real_t (*B)[4])
{
    int i, j, k;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++) {
            real_t s = 0;
            for (k = 0; k < 4; k++)
                s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
    POLICYKF_MAC(64);
}

/* C = A*B^T, 4x4 * (4x4)^T */
static inline void mat_mul_44_44t(real_t (*C)[4], const real_t (*A)[4], const real_t (*B)[4])
{
    int i, j, k;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++) {
            real_t s = 0;
            for (k = 0; k < 4; k++)
                s += A[i][k] * B[j][k];
            C[i][j] = s;
        }
    POLICYKF_MAC(64);
}

/* C = H*P, 2x4 * 4x4 -> 2x4 */
static inline void mat_mul_24_44(real_t (*C)[4], const real_t (*H)[4], const real_t (*P)[4])
{
    int i, j, k;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++) {
            real_t s = 0;
            for (k = 0; k < 4; k++)
                s += H[i][k] * P[k][j];
            C[i][j] = s;
        }
    POLICYKF_MAC(32);
}

/* S = A*H^T, 2x4 * (2x4)^T -> 2x2 */
static inline void mat_mul_24_24t(real_t (*S)[2], const real_t (*A)[4], const real_t (*H)[4])
{
    int i, j, k;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++) {
            real_t s = 0;
            for (k = 0; k < 4; k++)
                s += A[i][k] * H[j][k];
            S[i][j] = s;
        }
    POLICYKF_MAC(16);
}

/* S = A*B, 2x4 * 4x2 -> 2x2 */
static inline void mat_mul_24_42(real_t (*S)[2], const real_t (*A)[4], const real_t (*B)[2])
{
    int i, j, k;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++) {
            real_t s = 0;
            for (k = 0; k < 4; k++)
                s += A[i][k] * B[k][j];
            S[i][j] = s;
        }
    POLICYKF_MAC(16);
}

/* C = P*H^T, 4x4 * (2x4)^T -> 4x2 */
static inline void mat_mul_44_24t(real_t (*C)[2], const real_t (*P)[4], const real_t (*H)[4])
{
    int i, j, k;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 2; j++) {
            real_t s = 0;
            for (k = 0; k < 4; k++)
                s += P[i][k] * H[j][k];
            C[i][j] = s;
        }
    POLICYKF_MAC(32);
}

/* C = K*H, 4x2 * 2x4 -> 4x4 */
static inline void mat_mul_42_24(real_t (*C)[4], const real_t (*K)[2], const real_t (*H)[4])
{
    int i, j;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            C[i][j] = K[i][0] * H[0][j] + K[i][1] * H[1][j];
    POLICYKF_MAC(32);
}

/* C = K*S, 4x2 * 2x2 -> 4x2 */
static inline void mat_mul_42_22(real_t (*C)[2], const real_t (*K)[2], const real_t (*S)[2])
{
    int i, j;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 2; j++)
            C[i][j] = K[i][0] * S[0][j] + K[i][1] * S[1][j];
    POLICYKF_MAC(16);
}

/* C = A*B^T, 4x2 * (4x2)^T -> 4x4 */
static inline void mat_mul_42_42t(real_t (*C)[4], const real_t (*A)[2], const real_t (*B)[2])
{
    int i, j;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            C[i][j] = A[i][0] * B[j][0] + A[i][1] * B[j][1];
    POLICYKF_MAC(32);
}

/* Trace */
static inline real_t mat_trace_44(const real_t (*A)[4])
{
    return A[0][0] + A[1][1] + A[2][2] + A[3][3];
}

static inline real_t mat_trace_22(const real_t (*A)[2])
{
    return A[0][0] + A[1][1];
}

/* ===================== Partial-pivoting LU ===================== */

/*
 * In-place LU factorization of n x n (n <= 4, stored in top-left of 4x4 array): a = P*L*U,
 * unit lower triangular L in strict lower triangle, U in upper triangle, piv[k] records the row
 * swapped at step k. Returns 0 on success, or k+1 if the k-th pivot is exactly zero.
 */
static inline int lu_factor(int n, real_t (*a)[4], int *piv)
{
    int i, j, k, p, info = 0;
    for (k = 0; k < n; k++) {
        /* Pivot selection: first row in column k with maximum |a| (matches idamax; NaN is not selected) */
        p = k;
        for (i = k + 1; i < n; i++)
            if (real_fabs(a[i][k]) > real_fabs(a[p][k]))
                p = i;
        piv[k] = p;
        if (a[p][k] == 0) {
            if (info == 0)
                info = k + 1;
            continue;
        }
        if (p != k)
            for (j = 0; j < n; j++) {
                real_t tmp = a[k][j];
                a[k][j] = a[p][j];
                a[p][j] = tmp;
            }
        /* Elimination: l_ik = a_ik*(1/a_kk), a_ij -= l_ik*a_kj */
        {
            real_t rp = (real_t)1 / a[k][k];
            for (i = k + 1; i < n; i++) {
                a[i][k] *= rp;
                for (j = k + 1; j < n; j++)
                    a[i][j] -= a[i][k] * a[k][j];
            }
        }
    }
    POLICYKF_MAC(n * (n - 1) * (2 * n - 1) / 6);
    return info;
}

/* Solve A*x = b using lu_factor output (single RHS, overwritten in place; matches LAPACK dtrsm order) */
static inline void lu_solve_vec(int n, const real_t (*lu)[4], const int *piv, real_t *b)
{
    int i, k;
    for (k = 0; k < n; k++)                 /* Row swaps */
        if (piv[k] != k) {
            real_t tmp = b[k];
            b[k] = b[piv[k]];
            b[piv[k]] = tmp;
        }
    for (k = 0; k < n; k++)                 /* L y = b */
        for (i = k + 1; i < n; i++)
            b[i] -= b[k] * lu[i][k];
    for (k = n - 1; k >= 0; k--) {          /* U x = y */
        b[k] /= lu[k][k];
        for (i = 0; i < k; i++)
            b[i] -= b[k] * lu[i][k];
    }
    POLICYKF_MAC(n * (n - 1));
}

/* Singular fallback: X = Inf(n x n)*B, matching reference inv(A) (all +Inf) @ B element-wise */
static inline void lu_singular_fill(int n, int nrhs, real_t (*X)[4], const real_t (*B)[4])
{
    int i, j, k;
    for (i = 0; i < n; i++)
        for (j = 0; j < nrhs; j++) {
            real_t s = 0;
            for (k = 0; k < n; k++)
                s += REAL_INF * B[k][j];
            X[i][j] = s;
        }
}

/*
 * X = A^-1 * B: A is n x n, B is n x nrhs (both in top-left of 4x4 arrays).
 * Returns 0 or the singularity code from lu_factor. Fixed-size solvers below delegate here.
 */
static inline int lu_solve(int n, int nrhs, real_t (*X)[4], const real_t (*A)[4],
                           const real_t (*B)[4])
{
    real_t lu[4][4], col[4];
    int piv[4], i, j, info;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            lu[i][j] = A[i][j];
    info = lu_factor(n, lu, piv);
    if (info != 0) {
        lu_singular_fill(n, nrhs, X, B);
        return info;
    }
    for (j = 0; j < nrhs; j++) {
        for (i = 0; i < n; i++)
            col[i] = B[i][j];
        lu_solve_vec(n, lu, piv, col);
        for (i = 0; i < n; i++)
            X[i][j] = col[i];
    }
    return 0;
}

/* X = A^-1 (n x n); on singularity returns all +Inf, matching reference */
static inline int lu_inverse(int n, real_t (*X)[4], const real_t (*A)[4])
{
    real_t lu[4][4], col[4];
    int piv[4], i, j, info;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            lu[i][j] = A[i][j];
    info = lu_factor(n, lu, piv);
    if (info != 0) {
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++)
                X[i][j] = REAL_INF;
        return info;
    }
    for (j = 0; j < n; j++) {
        for (i = 0; i < n; i++)
            col[i] = (i == j) ? (real_t)1 : (real_t)0;
        lu_solve_vec(n, lu, piv, col);
        for (i = 0; i < n; i++)
            X[i][j] = col[i];
    }
    return 0;
}

/* X = A^-1 * B, 4x4 (MATLAB inv(A)*B, Python solve(A, B)) */
static inline int mat_solve_44(real_t (*X)[4], const real_t (*A)[4], const real_t (*B)[4])
{
    return lu_solve(4, 4, X, A, B);
}

/* X = A^-1 * B, 2x2 */
static inline int mat_solve_22(real_t (*X)[2], const real_t (*A)[2], const real_t (*B)[2])
{
    real_t a[4][4], b[4][4], x[4][4];
    int i, j, info;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++) {
            a[i][j] = A[i][j];
            b[i][j] = B[i][j];
        }
    info = lu_solve(2, 2, x, a, b);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            X[i][j] = x[i][j];
    return info;
}

/* X = A^-1, 4x4 (MATLAB inv) */
static inline int mat_inv_44(real_t (*X)[4], const real_t (*A)[4])
{
    return lu_inverse(4, X, A);
}

/* X = A^-1, 2x2 */
static inline int mat_inv_22(real_t (*X)[2], const real_t (*A)[2])
{
    real_t a[4][4], x[4][4];
    int i, j, info;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            a[i][j] = A[i][j];
    info = lu_inverse(2, x, a);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            X[i][j] = x[i][j];
    return info;
}

/* X = A * S^-1 (4x2 right-divided by 2x2), computed as (S^T \ A^T)^T matching Python mrdivide */
static inline int mat_rdiv_42_22(real_t (*X)[2], const real_t (*A)[2], const real_t (*S)[2])
{
    real_t st[4][4], at[4][4], xt[4][4];
    int i, j, info;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            st[i][j] = S[j][i];
    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++)
            at[i][j] = A[j][i];
    info = lu_solve(2, 4, xt, st, at);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 2; j++)
            X[i][j] = xt[j][i];
    return info;
}

/* X = A * B^-1 (2x2), computed as (B^T \ A^T)^T */
static inline int mat_rdiv_22_22(real_t (*X)[2], const real_t (*A)[2], const real_t (*B)[2])
{
    real_t bt[4][4], at[4][4], xt[4][4];
    int i, j, info;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++) {
            bt[i][j] = B[j][i];
            at[i][j] = A[j][i];
        }
    info = lu_solve(2, 2, xt, bt, at);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            X[i][j] = xt[j][i];
    return info;
}

/* X = A * B^-1 (4x4), computed as (B^T \ A^T)^T */
static inline int mat_rdiv_44_44(real_t (*X)[4], const real_t (*A)[4], const real_t (*B)[4])
{
    real_t bt[4][4], at[4][4], xt[4][4];
    int i, j, info;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++) {
            bt[i][j] = B[j][i];
            at[i][j] = A[j][i];
        }
    info = lu_solve(4, 4, xt, bt, at);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            X[i][j] = xt[j][i];
    return info;
}

#endif /* POLICYKF_MAT_H */
