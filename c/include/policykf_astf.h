/*
 * policykf_astf.h -- KL-divergence-minimization adaptive Student-t filter (ASTF, new_stkf.m + match_1.m)
 *
 * Reference: policykf_bench/baselines/stkf.py (new_stkf, new_stkf_update, match_1), originally new_stkf.m /
 * match_1.m (Y. Huang, Y. Zhang, Y. Zhao, J. Chambers et al., "A Novel Kullback-Leibler Divergence
 * Minimization-Based Adaptive Student's t-Filter").
 * Author defaults (main.m): v=5, N=50, tau=lambda=0.15; KL matching up to 100 iterations.
 *
 * Known numerical behavior (see tests/matlab_compare notes): the original covariance recursion
 * neither symmetrizes nor enforces positive definiteness, so rounding errors grow over time;
 * step-wise differences across implementations (MATLAB/Octave/NumPy/C) grow on long trajectories.
 * FP32 build is unsupported: with -DPOLICYKF_REAL_FLOAT, astf_init returns POLICYKF_ECONFIG
 * (some inputs produce non-finite values in FP32; see c/README.md section 8).
 */
#ifndef POLICYKF_ASTF_H
#define POLICYKF_ASTF_H

#include <stddef.h>
#include "policykf_kf.h"

typedef struct {
    cv_model_t m;
    real_t v;           /* Student-t degrees of freedom */
    int N;              /* Maximum iterations */
    real_t tau;         /* Adaptive weight for P- */
    real_t lambda;      /* Adaptive weight for R (original parameter name: lambda) */
    int Nm;             /* Maximum iterations for match_1 (fixed at 100 in original code) */
} astf_cfg_t;

typedef struct {
    const astf_cfg_t *cfg;
    real_t x[4];
    real_t P[4][4];
    long k;
    /* Per-step diagnostics */
    int n_iter;         /* Main iteration count */
    int converged;      /* Whether main iteration met convergence criterion */
    int n_match;        /* Actual iterations in match_1 (stops at exact fixed point, at most Nm) */
} astf_state_t;

typedef struct {
    real_t xkk1[4], Pkk1[4][4], Pkk1_0[4][4], Ps[4][4], FP[4][4];
    real_t R[2][2];
    real_t xkk_i[4], dx[4], r[2], HP[2][4], HPH[2][2];
    real_t Ak[4][4], Bk[2][2];
    real_t zkk1[2], nu[2], HPk[2][4], Pzz[2][2], Pxz[4][2], W[4][2], Wnu[4];
    real_t Si[2][2], nuS[2], WS[4][2], WSW[4][4];
    real_t Sigma2[4][4], Sigma20[4][4], sigma1[4][4], X44[4][4];
} astf_work_t;

void   astf_default(astf_cfg_t *cfg, const cv_model_t *m);
size_t astf_work_bytes(const astf_cfg_t *cfg);
int    astf_init(const astf_cfg_t *cfg, astf_state_t *st, void *work);
int    astf_step(astf_state_t *st, const real_t z[2], void *work);

#endif /* POLICYKF_ASTF_H */
