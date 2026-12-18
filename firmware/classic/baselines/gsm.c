/* YH07 six ikf_* reference algorithms. The scenario fixes beta1_0=0 and sigma1=0, so the process skewness mean is identically 0.
 * Preserves the original lambda subtraction formula, fixed N, and scale/skewness update order without stabilization substitutions. */
#include "ext_baselines.h"
void ext_gsm(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t Tk[4][4], Uk[2][2], iS[4][4], iR[2][2], Dp[4][4], Dr[2][2], A[4][4], B[2][2], Ebb[2][2], beta[2],
        Pb[2][2], W[2][2], V[2][2], iv[2][2], T[4][4], U[2][2], bk[2], r[2], zc[2], HP[2][4], HPH[2][2], e1,
        e2, e3, kas = 1, lam = 1, b = c->beta2, si = c->sigma2, eta, du;
    int i, j, it, process = (c->kind - E_ST_GHSST) % 3, ghsst = c->kind <= E_VG_GHSST;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            Tk[i][j] = c->tao1 * w->Pn[i][j];
    for (i = 0; i < 2; i++) {
        beta[i] = b;
        for (j = 0; j < 2; j++) {
            Uk[i][j] = c->tao2 * m->R[i][j];
            Ebb[i][j] = (i == j ? si : 0) + b * b;
        }
    }
    POLICYKF_MAC(4);
    mat_inv_44(iS, Tk);
    mat_inv_22(iR, Uk);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            iS[i][j] *= c->tao1;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            iR[i][j] *= c->tao2;
    for (it = 0; it < c->N; it++) {
        mat_inv_44(Dp, iS);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                Dp[i][j] /= kas;
        mat_inv_22(Dr, iR);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                Dr[i][j] /= 1 / lam;
        for (i = 0; i < 2; i++)
            zc[i] = z[i] - lam * beta[i];
        kf_meas_update(s->x, s->P, w->xp, Dp, m->H, Dr, zc, &w->kf);
        ext_moments(A, B, s, w->xp, z);
        e1 = ext_trace44(A, iS);
        e2 = ext_trace22(B, iR);
        e3 = ext_trace22(Ebb, iR);
        if (process == 0)
            kas = (4 + c->w - 2) / (e1 + c->w);
        else if (process == 1) {
            if (4 + 2 * c->w - 2 < e1)
                kas = (4 + 2 * c->w - 2) / e1;
        } else {
            eta = 4 - c->w - 2;
            kas = (eta + real_sqrt(eta * eta + 4 * c->w * e1)) / (2 * e1);
        }
        if (ghsst) {
            eta = 2 + c->v + 2;
            lam = (-eta + real_sqrt(eta * eta + 4 * e3 * (e2 + c->v))) / (2 * e3);
        } else {
            eta = 2 - c->v + 2;
            lam = (-eta + real_sqrt(eta * eta + 4 * e2 * (e3 + c->v))) / (2 * (e3 + c->v));
        }
        /* Conditional update of beta2 and its covariance using current lamda and previous E_inv_R. */
        mat_inv_22(Dr, iR);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++) {
                Dr[i][j] /= 1 / lam;
                V[i][j] = Dr[i][j] + (i == j ? si * lam * lam : 0);
            }
        mat_inv_22(iv, V);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                W[i][j] = si * lam * iv[i][j];
        mat_vec_24(bk, m->H, s->x);
        for (i = 0; i < 2; i++) {
            bk[i] = z[i] - bk[i];
            r[i] = bk[i] - lam * b;
        }
        for (i = 0; i < 2; i++) {
            du = W[i][0] * r[0] + W[i][1] * r[1];
            beta[i] = b + du;
        }
        POLICYKF_MAC(4);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++) {
                Pb[i][j] = (i == j ? si : 0) - si * lam * W[i][j];
                Ebb[i][j] = Pb[i][j] + beta[i] * beta[j];
            }
        POLICYKF_MAC(4); /* Count outer product only; elementwise scaling not counted */
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                T[i][j] = Tk[i][j] + kas * A[i][j];
        /* Dk=(HPH'+(bk-lam*beta)(...)'+lam^2*Pbeta)/lam */
        for (i = 0; i < 2; i++)
            r[i] = bk[i] - lam * beta[i];
        mat_mul_24_44(HP, m->H, s->P);
        mat_mul_24_24t(HPH, HP, m->H);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                U[i][j] = Uk[i][j] + (HPH[i][j] + r[i] * r[j] + lam * lam * Pb[i][j]) / lam;
        POLICYKF_MAC(4); /* Count outer product only; elementwise scaling not counted */
        mat_inv_44(iS, T);
        mat_inv_22(iR, U);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                iS[i][j] *= c->tao1 + 1;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                iR[i][j] *= c->tao2 + 1;
    }
    s->n_iter = c->N;
}
