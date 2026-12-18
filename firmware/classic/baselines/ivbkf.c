/* IVBKF bias-adaptive filter: ported from original MATLAB implementation; retains previous bias/U on convergence exit. */
#include "ext_baselines.h"
void ext_ivbkf(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t u0[2], U0[2][2], t0, T0[2][2], eta[2], Pe[2][2],
        lam = 1, ir[2][2], ER[2][2], Dr[2][2], r[2], HP[2][4], HPH[2][2], A[2][2], last[4], W[2][2],
        V[2][2], dU[2][2], e[2], ee[2][2], G[2][2], beta, du[2];
    int i, j, it;
    t0 = c->rou * s->u;
    for (i = 0; i < 2; i++) {
        u0[i] = s->bias[i];
        eta[i] = u0[i];
        for (j = 0; j < 2; j++) {
            U0[i][j] = s->bias_cov[i][j] / c->rou;
            Pe[i][j] = U0[i][j];
            T0[i][j] = c->rou * s->U[i][j];
        }
    }
    for (i = 0; i < 4; i++) {
        s->x[i] = w->xp[i];
        for (j = 0; j < 4; j++)
            s->P[i][j] = w->Pn[i][j];
    }
    for (it = 0; it < c->N; it++) {
        /* Ak = (z - Hx - E_eta)(...)' + HPH' + P_eta; update t/T first */
        mat_vec_24(r, m->H, s->x);
        mat_mul_24_44(HP, m->H, s->P);
        mat_mul_24_24t(HPH, HP, m->H);
        for (i = 0; i < 2; i++)
            r[i] = z[i] - r[i] - eta[i];
        s->u = t0 + 1;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++) {
                A[i][j] = r[i] * r[j] + HPH[i][j] + Pe[i][j];
                s->U[i][j] = T0[i][j] + lam * A[i][j];
            }
        POLICYKF_MAC(4); /* r*r outer product; lam*A is scaling */
        mat_inv_22(ir, s->U);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                ir[i][j] *= s->u;
        mat_inv_22(Dr, ir);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                Dr[i][j] /= lam;
        for (i = 0; i < 4; i++)
            last[i] = s->x[i];
        for (i = 0; i < 2; i++)
            r[i] = z[i] - eta[i];
        kf_meas_update(s->x, s->P, w->xp, w->Pn, m->H, Dr, r, &w->kf);
        s->n_iter = it + 1;
        if (ext_dist(s->x, last) <= (real_t)1e-16) {
            s->converged = 1;
            break;
        }
        /* E_R = inv(E_inv_R); W = Uprior / (Uprior + E_R); update bias only when not yet converged */
        mat_inv_22(ER, ir);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                V[i][j] = U0[i][j] + ER[i][j];
        mat_rdiv_22_22(W, U0, V);
        mat_vec_24(e, m->H, s->x);
        for (i = 0; i < 2; i++)
            e[i] = z[i] - e[i] - u0[i];
        for (i = 0; i < 2; i++) {
            du[i] = 0;
            for (j = 0; j < 2; j++)
                du[i] += W[i][j] * e[j];
            s->bias[i] = u0[i] + du[i];
        }
        POLICYKF_MAC(4);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++) {
                dU[i][j] = W[i][0] * U0[0][j] + W[i][1] * U0[1][j];
                s->bias_cov[i][j] = U0[i][j] - dU[i][j];
            }
        POLICYKF_MAC(8);
        mat_mul_24_44(HP, m->H, s->P);
        mat_mul_24_24t(HPH, HP, m->H);
        mat_rdiv_22_22(G, HPH, ER);
        beta = c->v + mat_trace_22(G);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                ee[i][j] = e[i] * e[j];
        POLICYKF_MAC(4);
        mat_rdiv_22_22(G, ee, V);
        beta += mat_trace_22(G);
        for (i = 0; i < 2; i++) {
            eta[i] = s->bias[i];
            for (j = 0; j < 2; j++)
                Pe[i][j] = s->bias_cov[i][j] / lam;
        }
        lam = (c->v + 2) / beta;
    }
    s->lamda2 = lam;
}
