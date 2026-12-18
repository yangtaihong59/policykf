/* YH07 apivbkf.m / YH09 apivbkf.m, ivbkf.m: update scale first, then state, with no early exit. */
#include "ext_baselines.h"
void ext_native_rstkf(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t A[4][4], B[2][2], T0[4][4], iP[4][4], iR[2][2], T[4][4], Dp[4][4], Dr[2][2], tmp[4][4], k, l;
    int i, j, it, adaptive = c->kind != E_RSTFIX;
    for (i = 0; i < 4; i++) {
        s->x[i] = w->xp[i];
        for (j = 0; j < 4; j++) {
            s->P[i][j] = w->Pn[i][j];
            T0[i][j] = c->tao * w->Pn[i][j];
        }
    }
    if (adaptive) {
        mat_inv_44(iP, T0);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                iP[i][j] *= c->tao;
    } else
        mat_inv_44(iP, w->Pn);
    mat_inv_22(iR, m->R);
    for (it = 0; it < c->N; it++) {
        ext_moments(A, B, s, w->xp, z);
        k = (c->v1 + 4) / (c->v1 + ext_trace44(A, iP));
        l = (c->v2 + 2) / (c->v2 + ext_trace22(B, iR));
        if (adaptive) {
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    T[i][j] = T0[i][j] + k * A[i][j];
            mat_inv_44(iP, T);
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    iP[i][j] *= c->tao + 1;
            mat_inv_44(tmp, iP);
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    Dp[i][j] = tmp[i][j] / k;
        } else
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    Dp[i][j] = w->Pn[i][j] / k;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                Dr[i][j] = m->R[i][j] / l;
        kf_meas_update(s->x, s->P, w->xp, Dp, m->H, Dr, z, &w->kf);
    }
    s->n_iter = c->N;
}
