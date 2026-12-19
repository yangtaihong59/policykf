/*
 * policykf_ssmkf.h -- Statistical-similarity robust KF, separated-iteration variant (SSMKF-S, new_ssmkf_1.m)
 *
 * Reference: policykf_bench/baselines/ssmkf.py (new_ssmkf_1_update, fun_lamda, _update), originally
 * new_ssmkf_1.m (Y. Huang, Y. Zhang, Y. Zhao, J. Chambers, "A Novel Outlier-Robust Kalman
 * Filtering Framework based on Statistical Similarity Measure").
 * First holds lambda1=1 and iterates measurement-side lambda2, then holds lambda2 and iterates
 * process-side lambda1; each phase stops when |delta_lambda|/|lambda| <= 1e-16.
 * Author defaults (main_1.m): sigma=11, flag=3 (sqrt), v=5, N=50.
 */
#ifndef POLICYKF_SSMKF_H
#define POLICYKF_SSMKF_H

#include <stddef.h>
#include "policykf_kf.h"

typedef struct {
    cv_model_t m;
    real_t sigma;       /* Exponential similarity scale for flag=1 */
    real_t v;           /* Degrees of freedom for flag=2/3 */
    int N;              /* Maximum iterations per phase */
    int flag;           /* 1 exp / 2 log / 3 sqrt */
} ssmkf_s_cfg_t;

typedef struct {
    const ssmkf_s_cfg_t *cfg;
    real_t x[4];
    real_t P[4][4];
    long k;
    /* Per-step diagnostics */
    real_t lamda1, lamda2;
    int n_iter_R;       /* Iterations in phase 1 (measurement side) */
    int n_iter_Q;       /* Iterations in phase 2 (process side) */
    int conv_R, conv_Q; /* Whether each phase met its convergence criterion */
} ssmkf_s_state_t;

typedef struct {
    real_t xk1k[4], Pk1k[4][4], FP[4][4];
    real_t D_Pk1k[4][4], D_R[2][2];
    real_t dx[4], r[2];
    real_t Dk1[4][4], Dk2[2][2], HP[2][4], HPH[2][2];
    real_t G1[4][4], G2[2][2];
    kf_tmp_t t;
} ssmkf_s_work_t;

void   ssmkf_s_default(ssmkf_s_cfg_t *cfg, const cv_model_t *m);
size_t ssmkf_s_work_bytes(const ssmkf_s_cfg_t *cfg);
int    ssmkf_s_init(const ssmkf_s_cfg_t *cfg, ssmkf_s_state_t *st, void *work);
int    ssmkf_s_step(ssmkf_s_state_t *st, const real_t z[2], void *work);

#endif /* POLICYKF_SSMKF_H */
