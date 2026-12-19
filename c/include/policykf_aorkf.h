/*
 * policykf_aorkf.h -- Adaptive outlier-robust KF based on statistical similarity (AORKF)
 *
 * Reference: policykf_bench/baselines/aorkf.py (aorkf_update, fun_ap), originally aorkf.m / fun_ap.m
 * (M. Bai, Y. Huang, Y. Zhang, J. Chambers, IEEE TAC; demo code by Mingming Bai).
 * Author defaults (main.m): sigma=5, v=5, tau_P=tau_R=2, N=50, epsilon=1e-8, flag=3.
 */
#ifndef POLICYKF_AORKF_H
#define POLICYKF_AORKF_H

#include <stddef.h>
#include "policykf_kf.h"

typedef struct {
    cv_model_t m;
    real_t sigma;       /* Exponential similarity scale for flag=1 */
    real_t v;           /* Degrees of freedom for flag=2/3 */
    real_t tao_P;       /* Inverse-Wishart prior strength for predicted covariance */
    real_t tao_R;       /* Inverse-Wishart prior strength for measurement covariance */
    int N;              /* Maximum fixed-point iterations */
    real_t epsilon;     /* Convergence threshold ||x - x_i|| / ||x|| <= epsilon */
    int flag;           /* Similarity function: 1 exp / 2 log / 3 sqrt */
} aorkf_cfg_t;

typedef struct {
    const aorkf_cfg_t *cfg;
    real_t x[4];        /* Posterior estimate */
    real_t P[4][4];     /* Posterior covariance */
    long k;
    /* Per-step diagnostics */
    real_t lamda1, lamda2;  /* Correction factors at exit */
    int n_iter;             /* Iterations executed (1..N) */
    int converged;          /* 1 if exited upon meeting convergence criterion at iteration n_iter */
} aorkf_state_t;

typedef struct {
    real_t xk1k[4], Pk1k[4][4], FP[4][4];
    real_t E_Pk1k[4][4], E_R[2][2];     /* Inverse-Wishart posterior means E[P-], E[R] */
    real_t Tk1k[4][4], Uk1k[2][2];      /* Inverse-Wishart prior scales */
    real_t D_Pk1k[4][4], D_R[2][2];     /* Modified P-/lambda1, R/lambda2 */
    real_t xkk_i[4], dx[4], r[2];
    real_t Dk1[4][4], Dk2[2][2], HP[2][4], HPH[2][2];
    real_t G1[4][4], G2[2][2];          /* Linear solve results for gamma */
    kf_tmp_t t;
} aorkf_work_t;

void   aorkf_default(aorkf_cfg_t *cfg, const cv_model_t *m);
size_t aorkf_work_bytes(const aorkf_cfg_t *cfg);
int    aorkf_init(const aorkf_cfg_t *cfg, aorkf_state_t *st, void *work);
int    aorkf_step(aorkf_state_t *st, const real_t z[2], void *work);

#endif /* POLICYKF_AORKF_H */
