/*
 * policykf_kf.h -- Basic Kalman filter steps and nominal KF
 *
 * Equations match the author's kf.m (identical across paper repositories):
 *     xk1k = F*xkk;            Pk1k = F*Pkk*F' + Q;
 *     Pzzk1k = H*Pk1k*H' + R;  Pxzk1k = Pk1k*H';  Kk = Pxzk1k*inv(Pzzk1k);
 *     xkk = xk1k + Kk*(z - H*xk1k);  Pkk = Pk1k - Kk*H*Pk1k;
 * Corresponds to kf() in policykf_bench/baselines/kf.py. kf_time_update and kf_meas_update are also
 * reused by AORKF, SSMKF-S, SWRKF, and RSTKF (whose measurement updates are kf.m with modified P- and R).
 */
#ifndef POLICYKF_KF_H
#define POLICYKF_KF_H

#include <stddef.h>
#include "policykf_model.h"

/* Scratch buffers for measurement update (embedded in each filter's workspace) */
typedef struct {
    real_t zk1k[2];     /* Predicted measurement H*x- */
    real_t nu[2];       /* Innovation z - H*x- */
    real_t HP[2][4];    /* H*P- */
    real_t Pzz[2][2];   /* Innovation covariance H*P-*H^T + R */
    real_t Pxz[4][2];   /* Cross-covariance P-*H^T */
    real_t K[4][2];     /* Kalman gain Pxz*Pzz^-1 */
    real_t Knu[4];      /* K*nu */
    real_t KH[4][4];    /* K*H */
    real_t KHP[4][4];   /* K*H*P- */
} kf_tmp_t;

/* Time update: xk1k = F*x, Pk1k = F*P*F^T + Q (FP is scratch for F*P).
 * Pointer / pointer-to-row parameter form matches C99 array-parameter ABI while avoiding
 * GCC 12+ -Wstringop-overflow false positives when SLP vectorization CSEs &arr to &arr[0][0]. */
void kf_time_update(real_t *xk1k, real_t (*Pk1k)[4], const real_t *x, const real_t (*P)[4],
                    const real_t (*F)[4], const real_t (*Q)[4], real_t (*FP)[4]);

/* Measurement update: Pzz = H*P-*H^T + R, Pxz = P-*H^T, K = Pxz/Pzz,
 *                     x = x- + K*(z - H*x-), P = P- - K*H*P- */
void kf_meas_update(real_t *x, real_t (*P)[4], const real_t *xk1k, const real_t (*Pk1k)[4],
                    const real_t (*H)[4], const real_t (*R)[2], const real_t *z, kf_tmp_t *t);

/* Check whether all entries of x and P are finite */
int kf_all_finite(const real_t *x, const real_t (*P)[4]);

/* ---------------------------- Nominal KF ---------------------------- */

typedef struct {
    cv_model_t m;       /* Nominal Q0/R0 without adaptation */
} kf_cfg_t;

typedef struct {
    const kf_cfg_t *cfg;
    real_t x[4];        /* Posterior estimate x_{k|k} */
    real_t P[4][4];     /* Posterior covariance P_{k|k} */
    long k;             /* Number of measurement steps processed */
} kf_state_t;

typedef struct {
    real_t xk1k[4];     /* One-step prediction */
    real_t Pk1k[4][4];
    real_t FP[4][4];
    kf_tmp_t t;
} kf_work_t;

size_t kf_work_bytes(const kf_cfg_t *cfg);
int kf_init(const kf_cfg_t *cfg, kf_state_t *st, void *work);
int kf_step(kf_state_t *st, const real_t z[2], void *work);

#endif /* POLICYKF_KF_H */
