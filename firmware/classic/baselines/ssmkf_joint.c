/* SSMKF: ported from original author ssmkf_1.m. */
#include "ext_baselines.h"
static real_t lamda(real_t g, real_t n, const ext_cfg_t *c)
{
    real_t l;
    if (c->flag == 1)
        l = real_exp((real_t).5 * (n - g) / (c->sigma * c->sigma));
    else if (c->flag == 2)
        l = (c->v + n) / (c->v + g);
    else
        l = real_sqrt((c->v + n) / (c->v + g));
    if (l < (real_t)1e-8)
        l += (real_t)1e-8;
    return l;
}
void ext_ssmkf(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t A[4][4], B[2][2], G[4][4], g[2][2], Dp[4][4], Dr[2][2], last[4], l1 = 1, l2 = 1;
    int i, j, it;
    for (i = 0; i < 4; i++)
        s->x[i] = w->xp[i];
    for (it = 0; it < c->N; it++) {
        for (i = 0; i < 4; i++) {
            last[i] = s->x[i];
            for (j = 0; j < 4; j++)
                Dp[i][j] = w->Pn[i][j] / l1;
        }
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                Dr[i][j] = m->R[i][j] / l2;
        kf_meas_update(s->x, s->P, w->xp, Dp, m->H, Dr, z, &w->kf);
        s->n_iter = it + 1;
        if (ext_dist(s->x, last) <= (real_t)1e-16) {
            s->converged = 1;
            break;
        }
        ext_moments(A, B, s, w->xp, z);
        mat_solve_44(G, w->Pn, A);
        mat_solve_22(g, m->R, B);
        l1 = lamda(mat_trace_44(G), 4, c);
        l2 = lamda(mat_trace_22(g), 2, c);
    }
    s->lamda1 = l1;
    s->lamda2 = l2;
}
