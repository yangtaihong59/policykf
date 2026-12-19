/*
 * policykf_swrkf.h -- Sliding-window variational Student-t robust KF (SWRKF, swrkf.m)
 *
 * Reference: policykf_bench/baselines/swrkf.py (swrkf, swrkf_shift, win=None path of swrkf_iterate),
 * originally swrkf.m (Y. Huang et al., "A Sliding Window Variational Outlier-Robust Kalman Filter
 * based on Student's t Noise Modelling").
 * Each step runs up to N iterations over a window of length M = min(t, L): forward M-step KF ->
 * backward RTS smoothing accumulating noise second moments -> Student-t scales xi_j, lambda_j ->
 * inverse-Wishart update of Q, R. Convergence check activates starting from iteration 2.
 * Output is the end-of-window estimate from the final forward filter pass.
 * Author defaults (main.m): N=2, L=10, rho=1-exp(-4), omega=nu=5, tau_Q=tau_R=5, epsilon=1e-8.
 */
#ifndef POLICYKF_SWRKF_H
#define POLICYKF_SWRKF_H

#include <stddef.h>
#include "policykf_kf.h"

#ifndef SWRKF_LMAX
#define SWRKF_LMAX 10       /* Compile-time maximum window length; author default L=10 */
#endif

typedef struct {
    cv_model_t m;
    int N;              /* Maximum iterations per step */
    int L;              /* Window length (<= SWRKF_LMAX) */
    real_t rou;         /* Inverse-Wishart forgetting factor rho */
    real_t omega;       /* Process-noise Student-t degrees of freedom omega */
    real_t nu;          /* Measurement-noise Student-t degrees of freedom nu */
    real_t tao_Q;       /* Initial inverse-Wishart DOF for Q */
    real_t tao_R;       /* Initial inverse-Wishart DOF for R */
    real_t epsilon;     /* Convergence threshold */
} swrkf_cfg_t;

typedef struct {
    const swrkf_cfg_t *cfg;
    real_t x[4];                        /* Output for current step (end-of-window forward filter estimate) */
    real_t P[4][4];
    long t;                             /* Steps processed (MATLAB t starts at 1) */
    /* Window storage: filtered estimates and inverse-Wishart parameters for k-M..k-1 (nA entries) */
    int nA;
    real_t xkk_A[SWRKF_LMAX][4];
    real_t Pkk_A[SWRKF_LMAX][4][4];
    real_t ykk_A[SWRKF_LMAX];
    real_t Ykk_A[SWRKF_LMAX][4][4];
    real_t ukk_A[SWRKF_LMAX];
    real_t Ukk_A[SWRKF_LMAX][2][2];
    /* Current noise covariance estimates */
    real_t Q[4][4];
    real_t R[2][2];
    /* Window Student-t scales and measurements for k-M+1..k (nw entries) */
    int nw;
    real_t ksi[SWRKF_LMAX];
    real_t lambda[SWRKF_LMAX];
    int nz;
    real_t zA[SWRKF_LMAX][2];
    /* Per-step diagnostics */
    int M;              /* Active window length */
    int n_iter;         /* Iterations executed */
    int converged;      /* 1 if exited upon meeting convergence criterion at iteration n_iter */
} swrkf_state_t;

typedef struct {
    real_t xkA[SWRKF_LMAX + 1][4];      /* Forward pass: window start + M steps */
    real_t PkA[SWRKF_LMAX + 1][4][4];
    real_t Qm[SWRKF_LMAX][4][4];        /* Q/xi_k */
    real_t Rm[SWRKF_LMAX][2][2];        /* R/lambda_k */
    real_t FQA[SWRKF_LMAX][4][4];       /* Process noise second moments F_{Q,j} */
    real_t FRA[SWRKF_LMAX][2][2];       /* Measurement noise second moments F_{R,j} */
    real_t xk1k[4], Pk1k[4][4], FP[4][4];
    real_t xkk_i[4], dx[4];
    /* Backward smoothing temporaries */
    real_t xkN[4], PkN[4][4], xkk_1[4], Pkk_1[4][4], PF[4][4], Gk_1[4][4];
    real_t dxs[4], Gdx[4], xk_1N[4], Dp[4][4], GD[4][4], GDG[4][4], Pk_1N[4][4];
    real_t Pk_1kN[4][4], FPk[4][4], FPs[4][4], FPF[4][4], Fx[4], e[4];
    real_t r[2], HP[2][4], HPH[2][2];
    real_t Ak[4][4], Bk[2][2], X44[4][4], X22[2][2];
    real_t Yk1k[4][4], Uk1k[2][2];      /* Discounted inverse-Wishart priors */
    real_t Ykk[4][4], Ukk[2][2];
    kf_tmp_t t;
} swrkf_work_t;

void   swrkf_default(swrkf_cfg_t *cfg, const cv_model_t *m);
size_t swrkf_work_bytes(const swrkf_cfg_t *cfg);
int    swrkf_init(const swrkf_cfg_t *cfg, swrkf_state_t *st, void *work);
int    swrkf_step(swrkf_state_t *st, const real_t z[2], void *work);

#endif /* POLICYKF_SWRKF_H */
