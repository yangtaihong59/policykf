/* YH12 apivbstf.m: 12 fixed Q components, original beta normalization; keep logsumexp and 1e-17 threshold unchanged. */
#include "ext_baselines.h"
static real_t logdet4(const real_t A[4][4])
{
    real_t a[4][4], det = 1;
    int i, j, piv[4];
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            a[i][j] = A[i][j];
    lu_factor(4, a, piv);
    for (i = 0; i < 4; i++) {
        det *= a[i][i];
        if (piv[i] != i)
            det = -det;
    }
    return real_log(det);
}
void ext_mixture_stkf(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t Tk[12][4][4], al0[12], el[12], elog[12], bet[12], ld[12], T[4][4], ip[4][4], ir[2][2], Dp[4][4],
        Dr[2][2], A[4][4], B[2][2], U0[2][2], u0, sum, ga = 1, eta = 1, last[4], q, Ep[4][4];
    int i, j, k, it;
    sum = 0;
    u0 = c->rou * s->u;
    for (k = 0; k < 12; k++) {
        al0[k] = c->rou * s->alpha[k];
        sum += al0[k];
        q = k == 0 ? 1 : 5 * k;
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                Tk[k][i][j] = c->pik * (w->Pn[i][j] + (q - 1) * m->Q[i][j]);
        ld[k] = logdet4(Tk[k]);
    }
    for (k = 0; k < 12; k++) {
        el[k] = al0[k] / sum;
        elog[k] = ext_psi(al0[k]) - ext_psi(sum);
    }
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++) {
            Ep[i][j] = 0;
            for (k = 0; k < 12; k++)
                Ep[i][j] += el[k] * Tk[k][i][j] / c->pik;
        }
    POLICYKF_MAC(192);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            U0[i][j] = c->rou * s->U[i][j];
    for (i = 0; i < 4; i++) {
        s->x[i] = w->xp[i];
        last[i] = w->xp[i];
        for (j = 0; j < 4; j++)
            s->P[i][j] = Ep[i][j];
    }
    for (it = 0; it < c->N; it++) {
        ext_moments(A, B, s, w->xp, z);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++) {
                T[i][j] = 0;
                for (k = 0; k < 12; k++)
                    T[i][j] += el[k] * Tk[k][i][j];
                T[i][j] += ga * A[i][j];
            }
        POLICYKF_MAC(192);
        mat_inv_44(ip, T);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                ip[i][j] *= c->pik + 1;
        s->u = u0 + 1;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                s->U[i][j] = U0[i][j] + eta * B[i][j];
        mat_inv_22(ir, s->U);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                ir[i][j] *= s->u;
        mat_inv_44(Dp, ip);
        mat_inv_22(Dr, ir);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                Dp[i][j] /= ga;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                Dr[i][j] /= eta;
        kf_meas_update(s->x, s->P, w->xp, Dp, m->H, Dr, z, &w->kf);
        ga = (4 + c->v1) / (ext_trace44(A, ip) + c->v1);
        eta = (2 + c->v2) / (ext_trace22(B, ir) + c->v2);
        sum = 0;
        for (k = 0; k < 12; k++) {
            bet[k] = real_exp((real_t).5 * c->pik * ld[k] - (real_t).5 * ext_trace44(Tk[k], ip) + elog[k]);
            sum += bet[k];
        }
        for (k = 0; k < 12; k++) {
            el[k] = bet[k] / sum;
            s->alpha[k] = el[k] + al0[k];
        }
        sum = 0;
        for (k = 0; k < 12; k++)
            sum += s->alpha[k];
        for (k = 0; k < 12; k++)
            elog[k] = ext_psi(s->alpha[k]) - ext_psi(sum);
        s->n_iter = it + 1;
        if (ext_dist(s->x, last) < (real_t)1e-17) {
            s->converged = 1;
            break;
        }
        for (i = 0; i < 4; i++)
            last[i] = s->x[i];
    }
}
