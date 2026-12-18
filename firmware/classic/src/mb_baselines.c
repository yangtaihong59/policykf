/* NUV-OIKF (AM) & MCKF for MCU timing, matching the host-side C timing reference of the same two methods.
 * Parameterized by real_t (double on H743, float on F411 with -DPOLICYKF_REAL_FLOAT).
 */
#include <string.h>
#include "mb_baselines.h"
#include "policykf_mat.h"

#ifdef POLICYKF_REAL_FLOAT
#define real_fmax fmaxf
#else
#define real_fmax fmax
#endif

static int chol_inv(int n, const real_t A[4][4], real_t B[4][4], real_t Bi[4][4])
{
    int i, j, k;
    memset(B, 0, 16 * sizeof(real_t));
    memset(Bi, 0, 16 * sizeof(real_t));
    for (i = 0; i < n; i++) {
        for (j = 0; j <= i; j++) {
            real_t s = A[i][j];
            for (k = 0; k < j; k++)
                s -= B[i][k] * B[j][k];
            if (i == j) {
                if (!(s > (real_t)0))
                    return 1;
                B[i][j] = real_sqrt(s);
            } else {
                B[i][j] = s / B[j][j];
            }
        }
    }
    for (j = 0; j < n; j++) {
        for (i = 0; i < n; i++) {
            real_t s = (i == j) ? (real_t)1 : (real_t)0;
            for (k = 0; k < i; k++)
                s -= B[i][k] * Bi[k][j];
            Bi[i][j] = s / B[i][i];
        }
    }
    return 0;
}

int mb_init(const mb_cfg_t *cfg, mb_state_t *st, void *work)
{
    int i, j, k;
    (void)work;
    st->cfg = cfg;
    memcpy(st->x, cfg->m.x0, sizeof(st->x));
    memcpy(st->P, cfg->m.P0, sizeof(st->P));
    st->last_iter = 0;
    if (cfg->kind == MB_KIND_MCKF) {
        real_t RA[4][4] = {{0}};
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                RA[i][j] = cfg->m.R[i][j];
        if (chol_inv(2, RA, st->Br, st->Bri))
            return POLICYKF_ECONFIG;
        for (i = 0; i < 2; i++) {
            for (j = 0; j < 4; j++) {
                real_t s = (real_t)0;
                for (k = 0; k < 2; k++)
                    s += st->Bri[i][k] * cfg->m.H[k][j];
                st->Hw[i][j] = s;
            }
        }
    }
    return POLICYKF_OK;
}

int oikf_step(mb_state_t *st, const real_t z[2], void *work)
{
    const cv_model_t *m = &st->cfg->m;
    mb_work_t *w = (mb_work_t *)work;
    real_t gamma[2] = {(real_t)0, (real_t)0};
    int i, l;
    int n_it = (int)st->cfg->value;

    kf_time_update(w->xp, w->Pp, st->x, st->P, m->F, m->Q, w->FP);
    for (l = 0; l < n_it; l++) {
        real_t Rt[2][2];
        real_t v[2];
        memcpy(Rt, m->R, sizeof(Rt));
        for (i = 0; i < 2; i++)
            Rt[i][i] += gamma[i];
        kf_meas_update(st->x, st->P, w->xp, w->Pp, m->H, Rt, z, &w->kf);
        mat_vec_24(v, m->H, st->x);
        for (i = 0; i < 2; i++) {
            real_t d = z[i] - v[i];
            gamma[i] = real_fmax(d * d - m->R[i][i], (real_t)0);
        }
    }
    st->last_iter = l;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}

int mckf_step(mb_state_t *st, const real_t z[2], void *work)
{
    const cv_model_t *m = &st->cfg->m;
    mb_work_t *w = (mb_work_t *)work;
    real_t Bp[4][4], Bpi[4][4], dy[2], hx[2], K[4][2] = {{0}}, old[4];
    real_t sigma = st->cfg->value;
    real_t tol = st->cfg->tol;
    int cap = st->cfg->cap;
    int i, j, k, l, bad = 0;

    kf_time_update(w->xp, w->Pp, st->x, st->P, m->F, m->Q, w->FP);
    if (chol_inv(4, w->Pp, Bp, Bpi))
        bad = 1;
    mat_vec_24(hx, m->H, w->xp);
    for (i = 0; i < 2; i++)
        dy[i] = z[i] - hx[i];
    memcpy(st->x, w->xp, sizeof(st->x));

    for (l = 0; l < cap && !bad; l++) {
        real_t ep[4], er[2], cp[4], cr[2];
        real_t A[4][4] = {{0}}, G[4][4] = {{0}}, sol[4][4];
        real_t delta = (real_t)0, denom = (real_t)0;

        memcpy(old, st->x, sizeof(st->x));
        mat_vec_24(hx, m->H, st->x);
        for (i = 0; i < 4; i++) {
            ep[i] = (real_t)0;
            for (j = 0; j < 4; j++)
                ep[i] += Bpi[i][j] * (w->xp[j] - st->x[j]);
            cp[i] = real_exp(-ep[i] * ep[i] / ((real_t)2 * sigma * sigma));
        }
        for (i = 0; i < 2; i++) {
            er[i] = (real_t)0;
            for (j = 0; j < 2; j++)
                er[i] += st->Bri[i][j] * (z[j] - hx[j]);
            cr[i] = real_exp(-er[i] * er[i] / ((real_t)2 * sigma * sigma));
        }
        for (i = 0; i < 4; i++) {
            for (j = 0; j < 4; j++) {
                for (k = 0; k < 4; k++)
                    A[i][j] += Bpi[k][i] * cp[k] * Bpi[k][j];
                for (k = 0; k < 2; k++)
                    A[i][j] += st->Hw[k][i] * cr[k] * st->Hw[k][j];
            }
        }
        for (i = 0; i < 4; i++)
            for (j = 0; j < 2; j++)
                for (k = 0; k < 2; k++)
                    G[i][j] += st->Hw[k][i] * cr[k] * st->Bri[k][j];
        if (lu_solve(4, 2, sol, A, G))
            bad = 1;
        for (i = 0; i < 4; i++) {
            K[i][0] = sol[i][0];
            K[i][1] = sol[i][1];
            st->x[i] = w->xp[i] + K[i][0] * dy[0] + K[i][1] * dy[1];
            delta += (st->x[i] - old[i]) * (st->x[i] - old[i]);
            denom += old[i] * old[i];
        }
        if (real_sqrt(delta) <= tol * real_sqrt(denom)) {
            l++;
            break;
        }
        if (l == cap - 1)
            bad = 1;
    }
    st->last_iter = l;
    if (!bad) {
        real_t KH[4][4], J[4][4], JP[4][4], JPT[4][4], KR[4][2], KRK[4][4];
        mat_mul_42_24(KH, K, m->H);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                J[i][j] = (real_t)(i == j) - KH[i][j];
        mat_mul_44_44(JP, J, w->Pp);
        mat_mul_44_44t(JPT, JP, J);
        mat_mul_42_22(KR, K, m->R);
        mat_mul_42_42t(KRK, KR, K);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                st->P[i][j] = JPT[i][j] + KRK[i][j];
    }
    if (!kf_all_finite(st->x, st->P))
        bad = 1;
    return bad ? POLICYKF_NONFINITE : POLICYKF_OK;
}
