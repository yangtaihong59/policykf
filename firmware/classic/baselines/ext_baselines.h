/* Extended baseline family: fixed 4-state / 2-measurement, self-contained state; no per-step allocation. Parameters follow original author names.
 * Corresponds to the public MATLAB implementations of YH07/09/12/17/20.
 * Original algorithms: Y. Huang et al.; fixed-dimension C port for MCU timing benchmarks. */
#ifndef POLICYKF_EXT_H
#define POLICYKF_EXT_H
#include "policykf_kf.h"
#include "policykf_mat.h"
enum {
    E_SSMKF = 0,
    E_MORKF,
    E_IVBKF,
    E_VBAKF_PR,
    E_SWVAKF,
    E_HUBER,
    E_RST07,
    E_RSTFIX,
    E_RSTADAPT,
    E_STKF,
    E_MIXSTKF,
    E_ST_GHSST,
    E_SL_GHSST,
    E_VG_GHSST,
    E_ST_GHVG,
    E_SL_GHVG,
    E_VG_GHVG,
    E_COUNT
};
#define EXT_WIN 8
/* SWVAKF formal configuration uses L=5, storing up to L+1 forward posteriors. */
typedef struct {
    cv_model_t m;
    int kind, N, flag, L;
    real_t sigma, v, v1, v2, tao, tao_P, tao_R, rou, gama, w, tao1, tao2, beta2, sigma2, a, b, c, d, pik,
        u0, alpha0;
} ext_cfg_t;
typedef struct {
    const ext_cfg_t *cfg;
    real_t x[4], P[4][4];
    long k;
    int n_iter, converged, window;
    real_t lamda1, lamda2;
    /* Bias and Wishart parameters for IVBKF; VBAKF-PR and mixture also use u/U as Wishart parameters. */
    real_t bias[2], bias_cov[2][2], u, U[2][2];
    real_t alpha[12];
    /* SWVAKF forward posterior window and Q/R sufficient statistics. */
    real_t xs[EXT_WIN][4], Ps[EXT_WIN][4][4], zs[EXT_WIN][2];
    real_t y, Y[4][4], Q[4][4], R[2][2];
} ext_state_t;
/* Shared prediction and measurement temporaries; algorithm-local matrices live on the stack with no writable globals. */
typedef struct {
    real_t xp[4], Pn[4][4], FP[4][4];
    kf_tmp_t kf;
} ext_work_t;
void ext_default(ext_cfg_t *c, const cv_model_t *m, int kind);
int ext_init(const ext_cfg_t *c, ext_state_t *s, void *work);
int ext_step(ext_state_t *s, const real_t z[2], void *work);
void ext_ssmkf(ext_state_t *s, const real_t z[2], ext_work_t *w);
void ext_multi(ext_state_t *s, const real_t z[2], ext_work_t *w);
void ext_ivbkf(ext_state_t *s, const real_t z[2], ext_work_t *w);
void ext_vbakf_pr(ext_state_t *s, const real_t z[2], ext_work_t *w);
void ext_swvakf(ext_state_t *s, const real_t z[2], ext_work_t *w);
void ext_native_rstkf(ext_state_t *s, const real_t z[2], ext_work_t *w);
void ext_native_stkf(ext_state_t *s, const real_t z[2], ext_work_t *w);
void ext_mixture_stkf(ext_state_t *s, const real_t z[2], ext_work_t *w);
void ext_gsm(ext_state_t *s, const real_t z[2], ext_work_t *w);
real_t ext_psi(real_t x);
/* Ak = P + (x-xp)(x-xp)', Bk = HPH' + (z-Hx)(z-Hx)'. */
static inline void ext_moments(real_t A[4][4], real_t B[2][2], const ext_state_t *s, const real_t xp[4],
                               const real_t z[2])
{
    real_t dx[4], r[2], HP[2][4];
    int i, j;
    mat_vec_24(r, s->cfg->m.H, s->x);
    mat_mul_24_44(HP, s->cfg->m.H, s->P);
    mat_mul_24_24t(B, HP, s->cfg->m.H);
    for (i = 0; i < 4; i++)
        dx[i] = s->x[i] - xp[i];
    for (i = 0; i < 2; i++)
        r[i] = z[i] - r[i];
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            A[i][j] = s->P[i][j] + dx[i] * dx[j];
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            B[i][j] += r[i] * r[j];
    POLICYKF_MAC(20);
}
static inline real_t ext_trace44(const real_t A[4][4], const real_t B[4][4])
{
    real_t v = 0;
    int i, j;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            v += A[i][j] * B[j][i];
    POLICYKF_MAC(16);
    return v;
}
static inline real_t ext_trace22(const real_t A[2][2], const real_t B[2][2])
{
    real_t v = 0;
    int i, j;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            v += A[i][j] * B[j][i];
    POLICYKF_MAC(4);
    return v;
}
static inline real_t ext_dist(const real_t x[4], const real_t last[4])
{
    real_t d[4];
    int i;
    for (i = 0; i < 4; i++)
        d[i] = x[i] - last[i];
    return vec_norm4(d) / vec_norm4(x);
}
#endif
