/*
 * policykf_kf.c -- Two-phase kf.m equations and nominal KF
 *
 * Reference: kf() in policykf/baselines/kf.py; operation order (including matrix multiply
 * associativity) matches the Python port: F @ Pkk @ F.T as (F*P)*F^T, Kk @ H @ Pk1k as (K*H)*P-.
 */
#include "policykf_kf.h"
#include "policykf_mat.h"

void kf_time_update(real_t xk1k[4], real_t Pk1k[4][4], const real_t x[4], const real_t P[4][4],
                    const real_t F[4][4], const real_t Q[4][4], real_t FP[4][4])
{
    int i, j;

    /* xk1k = F*xkk */
    mat_vec_44(xk1k, F, x);

    /* Pk1k = F*Pkk*F' + Q */
    mat_mul_44_44(FP, F, P);
    mat_mul_44_44t(Pk1k, FP, F);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            Pk1k[i][j] += Q[i][j];
}

void kf_meas_update(real_t x[4], real_t P[4][4], const real_t xk1k[4], const real_t Pk1k[4][4],
                    const real_t H[2][4], const real_t R[2][2], const real_t z[2], kf_tmp_t *t)
{
    int i, j;

    /* zk1k = H*xk1k */
    mat_vec_24(t->zk1k, H, xk1k);

    /* Pzzk1k = H*Pk1k*H' + R */
    mat_mul_24_44(t->HP, H, Pk1k);
    mat_mul_24_24t(t->Pzz, t->HP, H);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            t->Pzz[i][j] += R[i][j];

    /* Pxzk1k = Pk1k*H' */
    mat_mul_44_24t(t->Pxz, Pk1k, H);

    /* Kk = Pxzk1k*inv(Pzzk1k) */
    mat_rdiv_42_22(t->K, t->Pxz, t->Pzz);

    /* xkk = xk1k + Kk*(z - zk1k) */
    for (i = 0; i < 2; i++)
        t->nu[i] = z[i] - t->zk1k[i];
    mat_vec_42(t->Knu, t->K, t->nu);
    for (i = 0; i < 4; i++)
        x[i] = xk1k[i] + t->Knu[i];

    /* Pkk = Pk1k - Kk*H*Pk1k */
    mat_mul_42_24(t->KH, t->K, H);
    mat_mul_44_44(t->KHP, t->KH, Pk1k);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            P[i][j] = Pk1k[i][j] - t->KHP[i][j];
}

int kf_all_finite(const real_t x[4], const real_t P[4][4])
{
    int i, j;
    for (i = 0; i < 4; i++) {
        if (!isfinite(x[i]))
            return 0;
        for (j = 0; j < 4; j++)
            if (!isfinite(P[i][j]))
                return 0;
    }
    return 1;
}

/* ---------------------------- Nominal KF ---------------------------- */

size_t kf_work_bytes(const kf_cfg_t *cfg)
{
    (void)cfg;
    return sizeof(kf_work_t);
}

int kf_init(const kf_cfg_t *cfg, kf_state_t *st, void *work)
{
    int i, j;
    (void)work;
    st->cfg = cfg;
    for (i = 0; i < 4; i++) {
        st->x[i] = cfg->m.x0[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = cfg->m.P0[i][j];
    }
    st->k = 0;
    return POLICYKF_OK;
}

int kf_step(kf_state_t *st, const real_t z[2], void *work)
{
    const cv_model_t *m = &st->cfg->m;
    kf_work_t *w = (kf_work_t *)work;

    /* Time update */
    kf_time_update(w->xk1k, w->Pk1k, st->x, st->P, m->F, m->Q, w->FP);

    /* Measurement update */
    kf_meas_update(st->x, st->P, w->xk1k, w->Pk1k, m->H, m->R, z, &w->t);

    st->k++;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}
