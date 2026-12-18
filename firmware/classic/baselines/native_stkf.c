/* YH12 aprwvivbkf.m; preserves original behavior where distinct E_i_R / E_i_Rk names prevent R distribution recursion. */
#include "ext_baselines.h"
void ext_native_stkf(ext_state_t *s, const real_t z[2], ext_work_t *w)
{
    const ext_cfg_t *c = s->cfg;
    const cv_model_t *m = &c->m;
    real_t iP[4][4], iR[2][2], U0[4][4], D[4][4], Dp[4][4], Dr[2][2], A[4][4], B[2][2], T[4][4];
    real_t kas = 1, lam = 1, ew = c->a / c->b, ev = c->c / c->d, eta, theta, alfa, beta;
    int i, j, it;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            U0[i][j] = c->tao_P * w->Pn[i][j];
    mat_inv_44(iP, U0);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            iP[i][j] *= c->tao_P;
    /* E_i_R=(t0-nz-1)*inv(T0) */
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            Dr[i][j] = c->tao_R * m->R[i][j];
    mat_inv_22(iR, Dr);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            iR[i][j] *= c->tao_R;
    for (it = 0; it < c->N; it++) {
        mat_inv_44(D, iP);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                Dp[i][j] = (D[i][j] + D[j][i]) / (2 * kas);
        mat_inv_22(Dr, iR);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                Dr[i][j] /= lam;
        kf_meas_update(s->x, s->P, w->xp, Dp, m->H, Dr, z, &w->kf);
        ext_moments(A, B, s, w->xp, z);
        eta = (ew + 4) / 2;
        theta = (ew + ext_trace44(A, iP)) / 2;
        kas = eta / theta;
        alfa = (ev + 2) / 2;
        beta = (ev + ext_trace22(B, iR)) / 2;
        lam = alfa / beta;
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                T[i][j] = U0[i][j] + kas * A[i][j];
        mat_inv_44(iP, T);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                iP[i][j] *= c->tao_P + 1;
        /* Original code also computes Tkk = T0 + lam*Bk and E_i_Rk = inv(R), unused in loop state; kept for equivalent timing. */
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                Dr[i][j] = c->tao_R * m->R[i][j] + lam * B[i][j];
        mat_inv_22(Dr, m->R);
        ew = (c->a + (real_t).5) /
             (c->b + (real_t).5 * kas + (real_t).5 - (real_t).5 * (ext_psi(eta) - real_log(theta)));
        ev = (c->c + (real_t).5) /
             (c->d + (real_t).5 * lam + (real_t).5 - (real_t).5 * (ext_psi(alfa) - real_log(beta)));
    }
    s->n_iter = c->N;
}
