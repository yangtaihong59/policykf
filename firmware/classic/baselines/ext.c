#include "ext_baselines.h"
#include <string.h>
void ext_default(ext_cfg_t *c, const cv_model_t *m, int kind)
{
    memset(c, 0, sizeof(*c));
    c->m = *m;
    c->kind = kind;
    c->N = 50;
    c->sigma = 11;
    c->v = 5;
    c->flag = 3;
    c->rou = 1 - real_exp(-4);
    c->gama = (real_t)1.345;
    c->tao_P = 3;
    c->tao_R = 3;
    c->v1 = 5;
    c->v2 = 5;
    c->tao = 5;
    c->L = 5;
    c->w = 5;
    c->tao1 = 5;
    c->tao2 = 5;
    c->beta2 = 2;
    c->sigma2 = (real_t).01;
    c->a = 5;
    c->b = 1;
    c->c = 5;
    c->d = 1;
    c->pik = 5;
    c->u0 = 7;
    c->alpha0 = 1;
    if (kind == E_MORKF)
        c->sigma = 15;
    if (kind == E_VBAKF_PR)
        c->N = 10;
    if (kind == E_RST07 || kind == E_RSTFIX || kind == E_RSTADAPT || kind >= E_ST_GHSST)
        c->N = 10;
    if (kind == E_STKF) {
        c->N = 20;
        c->tao_P = 5;
        c->tao_R = 5;
    }
    if (kind == E_MIXSTKF) {
        c->N = 20;
        c->rou = 1 - real_exp(-5);
    }
    if (kind == E_SL_GHSST || kind == E_SL_GHVG)
        c->w = 1;
    if (kind == E_VG_GHSST || kind == E_VG_GHVG)
        c->w = (real_t).5;
}
int ext_init(const ext_cfg_t *c, ext_state_t *s, void *work)
{
    int i, j;
    (void)work;
    memset(s, 0, sizeof(*s));
    s->cfg = c;
    if (c->N < 1 || c->L + 1 > EXT_WIN)
        return POLICYKF_ECONFIG;
    for (i = 0; i < 4; i++) {
        s->x[i] = c->m.x0[i];
        for (j = 0; j < 4; j++) {
            s->P[i][j] = c->m.P0[i][j];
            s->Q[i][j] = c->m.Q[i][j];
        }
    }
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++) {
            s->R[i][j] = c->m.R[i][j];
            s->bias_cov[i][j] = (i == j) ? 100 : 0;
        }
    if (c->kind == E_IVBKF)
        s->u = 5;
    if (c->kind == E_VBAKF_PR)
        s->u = 3 + c->tao_R;
    if (c->kind == E_MIXSTKF)
        s->u = c->u0;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            s->U[i][j] = (c->kind == E_VBAKF_PR ? c->tao_R : s->u) * c->m.R[i][j];
    for (i = 0; i < 12; i++)
        s->alpha[i] = c->alpha0;
    return POLICYKF_OK;
}
int ext_step(ext_state_t *s, const real_t z[2], void *work)
{
    ext_work_t *w = work;
    const cv_model_t *m = &s->cfg->m;
    if (s->cfg->kind == E_SWVAKF)
        kf_time_update(w->xp, w->Pn, s->x, s->P, m->F, s->Q, w->FP);
    else
        kf_time_update(w->xp, w->Pn, s->x, s->P, m->F, m->Q, w->FP);
    s->n_iter = 0;
    s->converged = 0;
    switch (s->cfg->kind) {
    case E_SSMKF:
        ext_ssmkf(s, z, w);
        break;
    case E_MORKF:
    case E_HUBER:
        ext_multi(s, z, w);
        break;
    case E_IVBKF:
        ext_ivbkf(s, z, w);
        break;
    case E_VBAKF_PR:
        ext_vbakf_pr(s, z, w);
        break;
    case E_SWVAKF:
        ext_swvakf(s, z, w);
        break;
    case E_RST07:
    case E_RSTFIX:
    case E_RSTADAPT:
        ext_native_rstkf(s, z, w);
        break;
    case E_STKF:
        ext_native_stkf(s, z, w);
        break;
    case E_MIXSTKF:
        ext_mixture_stkf(s, z, w);
        break;
    default:
        ext_gsm(s, z, w);
        break;
    }
    s->k++;
    return kf_all_finite(s->x, s->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}
/* Digamma for positive arguments: recurrence up to 16, then Bernoulli asymptotic series; verified against Octave/scipy.
 * Returns NaN for non-positive arguments without modifying VB degrees of freedom. */
real_t ext_psi(real_t x)
{
    real_t y = 0, r, r2;
    if (!(x > 0))
        return (real_t)NAN;
    while (x < 16) {
        y -= 1 / x;
        x += 1;
    }
    r = 1 / x;
    r2 = r * r;
    return y + real_log(x) - r / 2 -
           r2 * ((real_t)1 / 12 -
                 r2 * ((real_t)1 / 120 -
                       r2 * ((real_t)1 / 252 - r2 * ((real_t)1 / 240 - r2 * (real_t)1 / 132))));
}
