/*
 * policykf_ssmkf.c -- SSMKF-S single step (new_ssmkf_1.m)
 *
 * Line-by-line match to new_ssmkf_1.m (original statements quoted in comments) and new_ssmkf_1_update
 * in policykf_bench/baselines/ssmkf.py. Matches Python port: gamma2 = tr(R^-1 * D2) and
 * gamma1 = tr(P-^-1 * D1) (original trace(D*inv(.)), identical trace).
 */
#include "policykf_ssmkf.h"
#include "policykf_mat.h"

void ssmkf_s_default(ssmkf_s_cfg_t *cfg, const cv_model_t *m)
{
    cfg->m = *m;
    cfg->sigma = 11;
    cfg->v = 5;         /* v_sr in main_1.m (flag=3) */
    cfg->N = 50;
    cfg->flag = 3;
}

size_t ssmkf_s_work_bytes(const ssmkf_s_cfg_t *cfg)
{
    (void)cfg;
    return sizeof(ssmkf_s_work_t);
}

int ssmkf_s_init(const ssmkf_s_cfg_t *cfg, ssmkf_s_state_t *st, void *work)
{
    int i, j;
    (void)work;
    if (cfg->flag < 1 || cfg->flag > 3 || cfg->N < 1)
        return POLICYKF_ECONFIG;
    st->cfg = cfg;
    for (i = 0; i < 4; i++) {
        st->x[i] = cfg->m.x0[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = cfg->m.P0[i][j];
    }
    st->k = 0;
    st->lamda1 = 1;
    st->lamda2 = 1;
    st->n_iter_R = 0;
    st->n_iter_Q = 0;
    st->conv_R = 0;
    st->conv_Q = 0;
    return POLICYKF_OK;
}

/* Correction factor derived from similarity function (3-way inline from new_ssmkf_1.m + singularity guard) */
static real_t fun_lamda(real_t gama, real_t n, const ssmkf_s_cfg_t *c)
{
    real_t lamda;
    if (c->flag == 1)
        lamda = real_exp((real_t)0.5 * (n - gama) / (c->sigma * c->sigma));  /* SSMKF-exp-S */
    else if (c->flag == 2)
        lamda = (c->v + n) / (c->v + gama);                                  /* SSMKF-log-S */
    else
        lamda = real_sqrt((c->v + n) / (c->v + gama));                       /* SSMKF-sqrt-S */
    /* if lamda<1e-8, lamda=lamda+1e-8; end */
    if (lamda < (real_t)1e-8)
        lamda += (real_t)1e-8;
    return lamda;
}

/* Update state: D_Pk1k=Pk1k/lamda1;  D_R=R/lamda2; then perform one kf.m measurement update */
static void ssmkf_update(ssmkf_s_state_t *st, ssmkf_s_work_t *w, const real_t z[2],
                         real_t lamda1, real_t lamda2)
{
    const cv_model_t *m = &st->cfg->m;
    int i, j;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->D_Pk1k[i][j] = w->Pk1k[i][j] / lamda1;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            w->D_R[i][j] = m->R[i][j] / lamda2;
    /* zk1k=H*xk1k;  Pzzk1k=H*D_Pk1k*H'+D_R;  Pxzk1k=D_Pk1k*H';  Kk=Pxzk1k*inv(Pzzk1k);
     * xkk=xk1k+Kk*(z-zk1k);  Pkk=D_Pk1k-Kk*H*D_Pk1k; */
    kf_meas_update(st->x, st->P, w->xk1k, w->D_Pk1k, m->H, w->D_R, z, &w->t);
}

int ssmkf_s_step(ssmkf_s_state_t *st, const real_t z[2], void *work)
{
    const ssmkf_s_cfg_t *c = st->cfg;
    const cv_model_t *m = &c->m;
    ssmkf_s_work_t *w = (ssmkf_s_work_t *)work;
    real_t lamda1, lamda2, lamda1i, lamda2i, gama1, gama2, td;
    int i, j, it;

    /* ---- Time-update: xk1k=F*xkk;  Pk1k=F*Pkk*F'+Q; ---- */
    kf_time_update(w->xk1k, w->Pk1k, st->x, st->P, m->F, m->Q, w->FP);

    /* ---- Initialization: xkk=xk1k;  Pkk=Pk1k;  lamda1=1;  lamda2=1; ---- */
    for (i = 0; i < 4; i++) {
        st->x[i] = w->xk1k[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = w->Pk1k[i][j];
    }
    lamda1 = 1;
    lamda2 = 1;

    /* ---- Phase 1: fix lamda1=1, iterate measurement-side lamda2 ---- */
    st->conv_R = 0;
    for (it = 1; it <= c->N; it++) {
        /* lamda2i=lamda2; */
        lamda2i = lamda2;
        /* Update state */
        ssmkf_update(st, w, z, lamda1, lamda2);
        /* Dk2=(z-H*xkk)*(z-H*xkk)'+H*Pkk*H';  gama2=trace(Dk2*inv(R)); */
        mat_vec_24(w->r, m->H, st->x);
        for (i = 0; i < 2; i++)
            w->r[i] = z[i] - w->r[i];
        mat_mul_24_44(w->HP, m->H, st->P);
        mat_mul_24_24t(w->HPH, w->HP, m->H);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->Dk2[i][j] = w->r[i] * w->r[j] + w->HPH[i][j];
        POLICYKF_MAC(4);
        mat_solve_22(w->G2, m->R, w->Dk2);
        gama2 = mat_trace_22(w->G2);
        /* lamda2 = sqrt((v+nz)/(v+gama2)) or other similarity choice, with singularity guard */
        lamda2 = fun_lamda(gama2, (real_t)2, c);
        /* td=norm(lamda2-lamda2i)/norm(lamda2);  if td<=1e-16, break; end */
        td = real_fabs(lamda2 - lamda2i) / real_fabs(lamda2);
        if (td <= (real_t)1e-16) {
            st->conv_R = 1;
            break;
        }
    }
    st->n_iter_R = (it > c->N) ? c->N : it;

    /* ---- Phase 2: fix lamda2 at converged value, iterate process-side lamda1 ---- */
    st->conv_Q = 0;
    for (it = 1; it <= c->N; it++) {
        /* lamda1i=lamda1; */
        lamda1i = lamda1;
        /* Update state */
        ssmkf_update(st, w, z, lamda1, lamda2);
        /* Dk1=(xkk-xk1k)*(xkk-xk1k)'+Pkk;  gama1=trace(Dk1*inv(Pk1k)); */
        for (i = 0; i < 4; i++)
            w->dx[i] = st->x[i] - w->xk1k[i];
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->Dk1[i][j] = w->dx[i] * w->dx[j] + st->P[i][j];
        POLICYKF_MAC(16);
        mat_solve_44(w->G1, w->Pk1k, w->Dk1);
        gama1 = mat_trace_44(w->G1);
        /* lamda1 = sqrt((v+nx)/(v+gama1)) or other similarity choice, with singularity guard */
        lamda1 = fun_lamda(gama1, (real_t)4, c);
        /* td=norm(lamda1-lamda1i)/norm(lamda1);  if td<=1e-16, break; end */
        td = real_fabs(lamda1 - lamda1i) / real_fabs(lamda1);
        if (td <= (real_t)1e-16) {
            st->conv_Q = 1;
            break;
        }
    }
    st->n_iter_Q = (it > c->N) ? c->N : it;

    st->lamda1 = lamda1;
    st->lamda2 = lamda2;
    st->k++;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}
