/*
 * policykf_rstkf.c -- RSTKF single step (apivbkf_1.m)
 *
 * Line-by-line match to apivbkf_1.m (original statements quoted in comments) and apivbkf_1_update
 * in policykf_bench/baselines/stkf.py. Matches Python port: gamma2 = tr(R^-1 * D2) (original trace(Dk2*inv(R)),
 * identical trace), and Kk computed via mrdivide.
 */
#include "policykf_rstkf.h"
#include "policykf_mat.h"

void rstkf_default(rstkf_cfg_t *cfg, const cv_model_t *m)
{
    cfg->m = *m;
    cfg->N = 50;
    cfg->v1 = 5;
    cfg->v2 = 5;
    cfg->tao = 4;
}

size_t rstkf_work_bytes(const rstkf_cfg_t *cfg)
{
    (void)cfg;
    return sizeof(rstkf_work_t);
}

int rstkf_init(const rstkf_cfg_t *cfg, rstkf_state_t *st, void *work)
{
    int i, j;
    (void)work;
    if (cfg->N < 1)
        return POLICYKF_ECONFIG;
    st->cfg = cfg;
    for (i = 0; i < 4; i++) {
        st->x[i] = cfg->m.x0[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = cfg->m.P0[i][j];
    }
    st->k = 0;
    st->E_kasai = 1;
    st->E_lamda = 1;
    st->n_iter = 0;
    st->converged = 0;
    return POLICYKF_OK;
}

int rstkf_step(rstkf_state_t *st, const real_t z[2], void *work)
{
    const rstkf_cfg_t *c = st->cfg;
    const cv_model_t *m = &c->m;
    rstkf_work_t *w = (rstkf_work_t *)work;
    const real_t nx = 4, nz = 2;
    real_t t0, tk1k, ce, E_kasai, E_lamda, td, gama1, gama2, kasai, lamda;
    int i, j, it;

    /* ---- Time update: xk1k=F*xkk;  Pk1k=F*Pkk*F'+Q; ---- */
    kf_time_update(w->xk1k, w->Pk1k, st->x, st->P, m->F, m->Q, w->FP);

    /* ---- Measurement update: xkk=xk1k;  Pkk=Pk1k; ---- */
    for (i = 0; i < 4; i++) {
        st->x[i] = w->xk1k[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = w->Pk1k[i][j];
    }

    /* t0=(nx+1+tao);  T0=tao*Pk1k;  E_i_Pk1k=(t0-nx-1)*inv(T0);  E_kasai=1;  E_lamda=1; */
    t0 = nx + 1 + c->tao;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->T0[i][j] = c->tao * w->Pk1k[i][j];
    mat_inv_44(w->iT, w->T0);
    ce = t0 - nx - 1;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->E_i_Pk1k[i][j] = ce * w->iT[i][j];
    E_kasai = 1;
    E_lamda = 1;

    st->converged = 0;
    for (it = 1; it <= c->N; it++) {
        /* xkk_i=xkk; */
        for (i = 0; i < 4; i++)
            w->xkk_i[i] = st->x[i];

        /* ---- Update state estimate: D_Pk1k=inv(E_i_Pk1k)/E_kasai;  D_R=R/E_lamda; ---- */
        mat_inv_44(w->iE, w->E_i_Pk1k);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->D_Pk1k[i][j] = w->iE[i][j] / E_kasai;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->D_R[i][j] = m->R[i][j] / E_lamda;
        /* zk1k=H*xk1k;  Pzzk1k=H*D_Pk1k*H'+D_R;  Pxzk1k=D_Pk1k*H';  Kk=Pxzk1k*inv(Pzzk1k);
         * xkk=xk1k+Kk*(z-zk1k);  Pkk=D_Pk1k-Kk*H*D_Pk1k; */
        kf_meas_update(st->x, st->P, w->xk1k, w->D_Pk1k, m->H, w->D_R, z, &w->t);

        /* ---- Judge convergence: td=norm(xkk-xkk_i)/norm(xkk);  if td<=1e-16, break; end ---- */
        for (i = 0; i < 4; i++)
            w->dx[i] = st->x[i] - w->xkk_i[i];
        td = vec_norm4(w->dx) / vec_norm4(st->x);
        if (td <= (real_t)1e-16) {
            st->converged = 1;
            break;
        }

        /* ---- Update ξ and λ ---- */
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
        /* gama1=trace(Dk1*E_i_Pk1k);  gama2=trace(Dk2*inv(R)); */
        mat_mul_44_44(w->DE, w->Dk1, w->E_i_Pk1k);
        gama1 = mat_trace_44(w->DE);
        mat_solve_22(w->G2, m->R, w->Dk2);
        gama2 = mat_trace_22(w->G2);
        /* E_kasai=(v1+nx)/(v1+gama1);  E_lamda=(v2+nz)/(v2+gama2); */
        kasai = (c->v1 + nx) / (c->v1 + gama1);
        lamda = (c->v2 + nz) / (c->v2 + gama2);

        /* ---- Update Pk1k: tk1k=t0+1;  Tk1k=T0+E_kasai*Dk1;  E_i_Pk1k=(tk1k-nx-1)*inv(Tk1k); ---- */
        tk1k = t0 + 1;
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->Tk1k[i][j] = w->T0[i][j] + kasai * w->Dk1[i][j];
        mat_inv_44(w->iT, w->Tk1k);
        ce = tk1k - nx - 1;
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->E_i_Pk1k[i][j] = ce * w->iT[i][j];

        E_kasai = kasai;
        E_lamda = lamda;
    }
    st->n_iter = (it > c->N) ? c->N : it;
    st->E_kasai = E_kasai;
    st->E_lamda = E_lamda;
    st->k++;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}
