/*
 * policykf_aorkf.c -- AORKF single step
 *
 * Line-by-line match to aorkf.m (original statements quoted in comments) and aorkf_update in
 * policykf_bench/baselines/aorkf.py. Two conventions shared with the Python port: gamma1 = tr(E[P-]^-1 * D1)
 * and gamma2 = tr(E[R]^-1 * D2) (original trace(D*inv(E)), identical trace), and Kk solved via
 * mrdivide. After convergence (break), E[P-], E[R], and lambda are not updated further.
 */
#include "policykf_aorkf.h"
#include "policykf_mat.h"

void aorkf_default(aorkf_cfg_t *cfg, const cv_model_t *m)
{
    cfg->m = *m;
    cfg->sigma = 5;
    cfg->v = 5;
    cfg->tao_P = 2;
    cfg->tao_R = 2;
    cfg->N = 50;
    cfg->epsilon = (real_t)1e-8;
    cfg->flag = 3;
}

size_t aorkf_work_bytes(const aorkf_cfg_t *cfg)
{
    (void)cfg;
    return sizeof(aorkf_work_t);
}

int aorkf_init(const aorkf_cfg_t *cfg, aorkf_state_t *st, void *work)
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
    st->n_iter = 0;
    st->converged = 0;
    return POLICYKF_OK;
}

/* fun_ap.m: compute correction factors lambda1, lambda2 from gamma1, gamma2 */
static void fun_ap(real_t *lamda1, real_t *lamda2, real_t gama1, real_t gama2,
                   const aorkf_cfg_t *c)
{
    const real_t nx = 4, nz = 2;
    real_t l1, l2;

    if (c->flag == 1) {
        /* lamda1=exp(0.5*(nx-gama1)/sigma^2);  lamda2=exp(0.5*(nz-gama2)/sigma^2); */
        l1 = real_exp((real_t)0.5 * (nx - gama1) / (c->sigma * c->sigma));
        l2 = real_exp((real_t)0.5 * (nz - gama2) / (c->sigma * c->sigma));
    } else if (c->flag == 2) {
        /* lamda1=(v+nx)/(v+gama1);  lamda2=(v+nz)/(v+gama2); */
        l1 = (c->v + nx) / (c->v + gama1);
        l2 = (c->v + nz) / (c->v + gama2);
    } else {
        /* lamda1=sqrt((v+nx)/(v+gama1));  lamda2=sqrt((v+nz)/(v+gama2)); */
        l1 = real_sqrt((c->v + nx) / (c->v + gama1));
        l2 = real_sqrt((c->v + nz) / (c->v + gama2));
    }
    /* Singularity guard: if lamda1<1e-8, lamda1=lamda1+1e-8; end (same for lamda2) */
    if (l1 < (real_t)1e-8)
        l1 += (real_t)1e-8;
    if (l2 < (real_t)1e-8)
        l2 += (real_t)1e-8;
    *lamda1 = l1;
    *lamda2 = l2;
}

int aorkf_step(aorkf_state_t *st, const real_t z[2], void *work)
{
    const aorkf_cfg_t *c = st->cfg;
    const cv_model_t *m = &c->m;
    aorkf_work_t *w = (aorkf_work_t *)work;
    real_t lamda1, lamda2, uk1k, tk1k, tkk, ukk, td, gama1, gama2, c1, c2;
    int i, j, it;

    /* ---- Time update: xk1k=F*xkk;  Pk1k=F*Pkk*F'+Q; ---- */
    kf_time_update(w->xk1k, w->Pk1k, st->x, st->P, m->F, m->Q, w->FP);

    /* ---- Measurement update init: xkk=xk1k;  Pkk=Pk1k;  lamda1=1;  lamda2=1; ---- */
    for (i = 0; i < 4; i++) {
        st->x[i] = w->xk1k[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = w->Pk1k[i][j];
    }
    lamda1 = 1;
    lamda2 = 1;

    /* uk1k=tao_R;  Uk1k=tao_R*R;  tk1k=tao_P;  Tk1k=tao_P*Pk1k;  E_Pk1k=Pk1k;  E_R=R; */
    uk1k = c->tao_R;
    tk1k = c->tao_P;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++) {
            w->Uk1k[i][j] = c->tao_R * m->R[i][j];
            w->E_R[i][j] = m->R[i][j];
        }
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++) {
            w->Tk1k[i][j] = c->tao_P * w->Pk1k[i][j];
            w->E_Pk1k[i][j] = w->Pk1k[i][j];
        }

    st->converged = 0;
    for (it = 1; it <= c->N; it++) {
        /* xkk_i=xkk; */
        for (i = 0; i < 4; i++)
            w->xkk_i[i] = st->x[i];

        /* ---- State estimate: D_Pk1k=E_Pk1k/lamda1;  D_R=E_R/lamda2; ---- */
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->D_Pk1k[i][j] = w->E_Pk1k[i][j] / lamda1;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->D_R[i][j] = w->E_R[i][j] / lamda2;

        /* zk1k=H*xk1k;  Pzzk1k=H*D_Pk1k*H'+D_R;  Pxzk1k=D_Pk1k*H';  Kk=Pxzk1k*inv(Pzzk1k);
         * xkk=xk1k+Kk*(z-zk1k);  Pkk=D_Pk1k-Kk*H*D_Pk1k; */
        kf_meas_update(st->x, st->P, w->xk1k, w->D_Pk1k, m->H, w->D_R, z, &w->t);

        /* ---- Convergence check: td=norm(xkk-xkk_i)/norm(xkk);  if td<=epsilon, break; end ---- */
        for (i = 0; i < 4; i++)
            w->dx[i] = st->x[i] - w->xkk_i[i];
        td = vec_norm4(w->dx) / vec_norm4(st->x);
        if (td <= c->epsilon) {
            st->converged = 1;
            break;
        }

        /* ---- Auxiliary parameters ---- */
        /* Dk1=(xkk-xk1k)*(xkk-xk1k)'+Pkk; */
        for (i = 0; i < 4; i++)
            w->dx[i] = st->x[i] - w->xk1k[i];
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->Dk1[i][j] = w->dx[i] * w->dx[j] + st->P[i][j];
        POLICYKF_MAC(16);
        /* Dk2=(z-H*xkk)*(z-H*xkk)'+H*Pkk*H'; */
        mat_vec_24(w->r, m->H, st->x);
        for (i = 0; i < 2; i++)
            w->r[i] = z[i] - w->r[i];
        mat_mul_24_44(w->HP, m->H, st->P);
        mat_mul_24_24t(w->HPH, w->HP, m->H);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->Dk2[i][j] = w->r[i] * w->r[j] + w->HPH[i][j];
        POLICYKF_MAC(4);

        /* ---- Inverse-Wishart posterior means ---- */
        /* tkk=tk1k+0.5;  Tkk=Tk1k+0.5*lamda1*Dk1;  E_Pk1k=Tkk/tkk; */
        tkk = tk1k + (real_t)0.5;
        c1 = (real_t)0.5 * lamda1;
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->E_Pk1k[i][j] = (w->Tk1k[i][j] + c1 * w->Dk1[i][j]) / tkk;
        /* ukk=uk1k+0.5;  Ukk=Uk1k+0.5*lamda2*Dk2;  E_R=Ukk/ukk; */
        ukk = uk1k + (real_t)0.5;
        c2 = (real_t)0.5 * lamda2;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->E_R[i][j] = (w->Uk1k[i][j] + c2 * w->Dk2[i][j]) / ukk;

        /* ---- Similarity correction factors ---- */
        /* gama1=trace(Dk1*inv(E_Pk1k));  gama2=trace(Dk2*inv(E_R)); */
        mat_solve_44(w->G1, w->E_Pk1k, w->Dk1);
        mat_solve_22(w->G2, w->E_R, w->Dk2);
        gama1 = mat_trace_44(w->G1);
        gama2 = mat_trace_22(w->G2);
        /* [lamda1,lamda2]=fun_ap(gama1,gama2,sigma,v,flag,nx,nz); */
        fun_ap(&lamda1, &lamda2, gama1, gama2, c);
    }

    st->n_iter = (it > c->N) ? c->N : it;
    st->lamda1 = lamda1;
    st->lamda2 = lamda2;
    st->k++;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}
