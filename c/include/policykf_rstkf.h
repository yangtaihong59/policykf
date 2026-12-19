/*
 * policykf_rstkf.h -- Robust Student-t KF (RSTKF, apivbkf_1.m)
 *
 * Reference: apivbkf_1 / apivbkf_1_update in policykf_bench/baselines/stkf.py, originally apivbkf_1.m
 * (comparison method in the KL-divergence paper directory). Variational iteration with an
 * inverse-Wishart prior on P- and Student-t scale variables xi, lambda.
 * Author defaults (main.m): N=50, v1=v2=5, tao=4.
 */
#ifndef POLICYKF_RSTKF_H
#define POLICYKF_RSTKF_H

#include <stddef.h>
#include "policykf_kf.h"

typedef struct {
    cv_model_t m;
    int N;              /* Maximum iterations */
    real_t v1;          /* Process-side Student-t degrees of freedom */
    real_t v2;          /* Measurement-side Student-t degrees of freedom */
    real_t tao;         /* Inverse-Wishart prior strength for P- */
} rstkf_cfg_t;

typedef struct {
    const rstkf_cfg_t *cfg;
    real_t x[4];
    real_t P[4][4];
    long k;
    /* Per-step diagnostics */
    real_t E_kasai, E_lamda;
    int n_iter;
    int converged;
} rstkf_state_t;

typedef struct {
    real_t xk1k[4], Pk1k[4][4], FP[4][4];
    real_t T0[4][4], E_i_Pk1k[4][4], Tk1k[4][4], iT[4][4];
    real_t D_Pk1k[4][4], iE[4][4], D_R[2][2];
    real_t xkk_i[4], dx[4], r[2], HP[2][4], HPH[2][2];
    real_t Dk1[4][4], Dk2[2][2], DE[4][4], G2[2][2];
    kf_tmp_t t;
} rstkf_work_t;

void   rstkf_default(rstkf_cfg_t *cfg, const cv_model_t *m);
size_t rstkf_work_bytes(const rstkf_cfg_t *cfg);
int    rstkf_init(const rstkf_cfg_t *cfg, rstkf_state_t *st, void *work);
int    rstkf_step(rstkf_state_t *st, const real_t z[2], void *work);

#endif /* POLICYKF_RSTKF_H */
