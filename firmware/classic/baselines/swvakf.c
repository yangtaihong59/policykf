/* YH17 new_aprivbkf.m: run forward KF with current Q/R, then update next-step Q/R from L-window RTS statistics. */
#include "ext_baselines.h"
void ext_swvakf(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t xn[4], Pn[4][4], xp[4], Pp[4][4], FP[4][4], G[4][4], PF[4][4], xx[4], Ps[4][4], D[4][4],
        GD[4][4], GDt[4][4], cross[4][4], Fc[4][4], Fs[4][4], Fsf[4][4], fx[4], e[4], r[2], HP[2][4],
        HPH[2][2], A[4][4] = {{0}}, B[2][2];
    int i, j, k, t = (int)s->k + 1, M, n;
    kf_meas_update(s->x, s->P, w->xp, w->Pn, m->H, s->R, z, &w->kf);
    n = s->window;
    if (n == c->L + 1) {
        for (k = 0; k < n - 1; k++) {
            for (i = 0; i < 4; i++) {
                s->xs[k][i] = s->xs[k + 1][i];
                for (j = 0; j < 4; j++)
                    s->Ps[k][i][j] = s->Ps[k + 1][i][j];
            }
            for (i = 0; i < 2; i++)
                s->zs[k][i] = s->zs[k + 1][i];
        }
        n--;
    }
    for (i = 0; i < 4; i++) {
        s->xs[n][i] = s->x[i];
        for (j = 0; j < 4; j++)
            s->Ps[n][i][j] = s->P[i][j];
    }
    for (i = 0; i < 2; i++)
        s->zs[n][i] = z[i];
    s->window = n + 1;
    s->n_iter = 1;
    if (t < 2)
        return;
    M = t <= c->L + 1 ? t - 1 : c->L;
    for (i = 0; i < 4; i++) {
        xn[i] = s->x[i];
        for (j = 0; j < 4; j++)
            Pn[i][j] = s->P[i][j];
    }
    mat_vec_24(r, m->H, xn);
    mat_mul_24_44(HP, m->H, Pn);
    mat_mul_24_24t(B, HP, m->H);
    for (i = 0; i < 2; i++)
        r[i] = z[i] - r[i];
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            B[i][j] += r[i] * r[j];
    POLICYKF_MAC(4);
    for (k = M - 1; k >= 0; k--) {
        kf_time_update(xp, Pp, s->xs[k], s->Ps[k], m->F, s->Q, FP);
        mat_mul_44_44t(PF, s->Ps[k], m->F);
        mat_rdiv_44_44(G, PF, Pp);
        for (i = 0; i < 4; i++)
            e[i] = xn[i] - xp[i];
        mat_vec_44(xx, G, e);
        for (i = 0; i < 4; i++)
            xx[i] += s->xs[k][i];
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                D[i][j] = Pp[i][j] - Pn[i][j];
        mat_mul_44_44(GD, G, D);
        mat_mul_44_44t(GDt, GD, G);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                Ps[i][j] = s->Ps[k][i][j] - GDt[i][j];
        /* F_Q=Pn-(F*cross)'-F*cross+F*Ps*F'+(xn-F*xx)(...)' */
        mat_mul_44_44(cross, G, Pn);
        mat_mul_44_44(Fc, m->F, cross);
        mat_mul_44_44(Fs, m->F, Ps);
        mat_mul_44_44t(Fsf, Fs, m->F);
        mat_vec_44(fx, m->F, xx);
        for (i = 0; i < 4; i++)
            e[i] = xn[i] - fx[i];
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                A[i][j] += Pn[i][j] - Fc[j][i] - Fc[i][j] + Fsf[i][j] + e[i] * e[j];
        POLICYKF_MAC(16);
        mat_vec_24(r, m->H, xx);
        mat_mul_24_44(HP, m->H, Ps);
        mat_mul_24_24t(HPH, HP, m->H);
        for (i = 0; i < 2; i++)
            r[i] = s->zs[k][i] - r[i];
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                B[i][j] += r[i] * r[j] + HPH[i][j];
        POLICYKF_MAC(4);
        for (i = 0; i < 4; i++) {
            xn[i] = xx[i];
            for (j = 0; j < 4; j++)
                Pn[i][j] = Ps[i][j];
        }
    }
    s->y = c->rou * s->y + M;
    s->u = c->rou * s->u + M + 1;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++) {
            s->Y[i][j] = c->rou * s->Y[i][j] + A[i][j];
            s->Q[i][j] = s->Y[i][j] / s->y;
        }
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++) {
            s->U[i][j] = c->rou * s->U[i][j] + B[i][j];
            s->R[i][j] = s->U[i][j] / s->u;
        }
}
