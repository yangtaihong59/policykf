/* MORKF: ssmkf_2.m; Huber-KF: in-repo whitened regression IRLS (not the full author HKF reference code). */
#include "ext_baselines.h"
/* utchol.m: reverse Cholesky, upper-triangular S such that S*S' = P; preserves original non-PD branch. */
static void utchol4(real_t S[4][4], const real_t P[4][4])
{
    int i, j, k;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            S[i][j] = 0;
    for (j = 3; j >= 0; j--)
        for (i = j; i >= 0; i--) {
            real_t sig = P[i][j];
            for (k = j + 1; k < 4; k++)
                sig -= S[i][k] * S[j][k];
            POLICYKF_MAC(3 - j);
            if (i == j)
                S[i][j] = real_sqrt(sig > 0 ? sig : 0);
            else
                S[i][j] = S[j][j] == 0 ? 0 : sig / S[j][j];
        }
}
static void utchol2(real_t S[2][2], const real_t P[2][2])
{
    real_t a;
    S[1][0] = 0;
    S[1][1] = real_sqrt(P[1][1] > 0 ? P[1][1] : 0);
    S[0][1] = S[1][1] == 0 ? 0 : P[0][1] / S[1][1];
    a = P[0][0] - S[0][1] * S[0][1];
    POLICYKF_MAC(1);
    S[0][0] = real_sqrt(a > 0 ? a : 0);
}
static real_t weight(real_t e, const ext_cfg_t *c)
{
    real_t p;
    if (c->kind == E_HUBER) {
        e = real_fabs(e);
        return e < c->gama ? 1 : c->gama / e;
    }
    if (c->flag == 1)
        p = real_exp((real_t).5 * (1 - e) / (c->sigma * c->sigma));
    else if (c->flag == 2)
        p = (c->v + 1) / (c->v + e);
    else
        p = real_sqrt((c->v + 1) / (c->v + e));
    if (p < (real_t)1e-8)
        p += (real_t)1e-8;
    return p;
}
void ext_multi(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t S[4][4], SR[2][2], iS[4][4], iSR[2][2], px[4] = {1, 1, 1, 1}, pz[2] = {1, 1}, Dp[4][4], Dr[2][2],
                                                   last[4], A[4][4], B[2][2], G[4][4], GG[4][4], g[2][2],
                                                   gg[2][2], dx[4], r[2], cx[4], cz[2];
    int i, j, k, it;
    utchol4(S, w->Pn);
    utchol2(SR, m->R);
    mat_inv_44(iS, S);
    mat_inv_22(iSR, SR);
    for (i = 0; i < 4; i++)
        s->x[i] = w->xp[i];
    for (it = 0; it < c->N; it++) {
        /* S*(S'/Pu); recompute covariance each iteration without accumulating weights. */
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++) {
                Dp[i][j] = 0;
                for (k = 0; k < 4; k++)
                    Dp[i][j] += S[i][k] * (S[j][k] / px[k]);
            }
        POLICYKF_MAC(64);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++) {
                Dr[i][j] = 0;
                for (k = 0; k < 2; k++)
                    Dr[i][j] += SR[i][k] * (SR[j][k] / pz[k]);
            }
        POLICYKF_MAC(8);
        for (i = 0; i < 4; i++)
            last[i] = s->x[i];
        kf_meas_update(s->x, s->P, w->xp, Dp, m->H, Dr, z, &w->kf);
        s->n_iter = it + 1;
        if (ext_dist(s->x, last) <= (real_t)1e-16) {
            s->converged = 1;
            break;
        }
        if (c->kind == E_HUBER) {
            for (i = 0; i < 4; i++)
                dx[i] = s->x[i] - w->xp[i];
            mat_vec_44(cx, iS, dx);
            mat_vec_24(r, m->H, s->x);
            for (i = 0; i < 2; i++)
                r[i] = z[i] - r[i];
            for (i = 0; i < 2; i++)
                cz[i] = iSR[i][0] * r[0] + iSR[i][1] * r[1];
            POLICYKF_MAC(4);
        } else {
            ext_moments(A, B, s, w->xp, z);
            mat_mul_44_44(G, iS, A);
            mat_mul_44_44t(GG, G, iS);
            for (i = 0; i < 4; i++)
                cx[i] = GG[i][i];
            for (i = 0; i < 2; i++)
                for (j = 0; j < 2; j++)
                    g[i][j] = iSR[i][0] * B[0][j] + iSR[i][1] * B[1][j];
            POLICYKF_MAC(8);
            for (i = 0; i < 2; i++)
                for (j = 0; j < 2; j++)
                    gg[i][j] = g[i][0] * iSR[j][0] + g[i][1] * iSR[j][1];
            POLICYKF_MAC(8);
            for (i = 0; i < 2; i++)
                cz[i] = gg[i][i];
        }
        for (i = 0; i < 4; i++)
            px[i] = weight(cx[i], c);
        for (i = 0; i < 2; i++)
            pz[i] = weight(cz[i], c);
    }
}
