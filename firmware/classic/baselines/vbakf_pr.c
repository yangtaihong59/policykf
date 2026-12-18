/* YH20 aprivbkf.m; default parameters N=10, tao_P=3, tao_R=3. */
#include "ext_baselines.h"
void ext_vbakf_pr(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t A[4][4], B[2][2], T0[4][4], U0[2][2], T[4][4], ip[4][4], ir[2][2], Dp[4][4], Dr[2][2], u0;
    int i, j, it;
    u0 = c->rou * (s->u - 3) + 3;
    for (i = 0; i < 4; i++) {
        s->x[i] = w->xp[i];
        for (j = 0; j < 4; j++) {
            s->P[i][j] = w->Pn[i][j];
            T0[i][j] = c->tao_P * w->Pn[i][j];
        }
    }
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            U0[i][j] = c->rou * s->U[i][j];
    for (it = 0; it < c->N; it++) {
        ext_moments(A, B, s, w->xp, z);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                T[i][j] = T0[i][j] + A[i][j];
        mat_inv_44(ip, T);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                ip[i][j] *= c->tao_P + 1;
        s->u = u0 + 1;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                s->U[i][j] = U0[i][j] + B[i][j];
        mat_inv_22(ir, s->U);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                ir[i][j] *= s->u - 3;
        mat_inv_44(Dp, ip);
        mat_inv_22(Dr, ir);
        kf_meas_update(s->x, s->P, w->xp, Dp, m->H, Dr, z, &w->kf);
    }
    s->n_iter = c->N;
}
