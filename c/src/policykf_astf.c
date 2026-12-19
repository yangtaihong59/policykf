/*
 * policykf_astf.c -- ASTF single step (new_stkf.m + match_1.m)
 *
 * Line-by-line match to new_stkf.m / match_1.m (original statements quoted in comments) and
 * new_stkf_update / match_1 in policykf_bench/baselines/stkf.py. Conventions matching the Python port:
 *   (vvv/(vvv-2))*(H*Pkk*H^T) in Bk (scalar multiply after matrix product); Wk via mrdivide;
 *   deta2 = (nu^T * inv(Pzz)) * nu.
 * Early exit in match_1: the original norm(Sigma2-Sigma20)<1e-98 holds only at an exact fixed
 * point (further iterations are identical), so the Python port runs a fixed 100 iterations.
 * Here we retain early exit using exact zero element-wise difference, which is bit-identical to
 * 100 iterations; on Inf/NaN the difference is not 0, so it does not exit early, matching original code.
 */
#include "policykf_astf.h"
#include "policykf_mat.h"

void astf_default(astf_cfg_t *cfg, const cv_model_t *m)
{
    cfg->m = *m;
    cfg->v = 5;
    cfg->N = 50;
    cfg->tau = (real_t)0.15;
    cfg->lambda = (real_t)0.15;
    cfg->Nm = 100;
}

size_t astf_work_bytes(const astf_cfg_t *cfg)
{
    (void)cfg;
    return sizeof(astf_work_t);
}

int astf_init(const astf_cfg_t *cfg, astf_state_t *st, void *work)
{
    int i, j;
    (void)work;
#ifdef POLICYKF_REAL_FLOAT
    /* FP32 build is unsupported for ASTF (9/73 trajectories produced non-finite values in C1 parity) */
    (void)cfg;
    (void)st;
    (void)i;
    (void)j;
    return POLICYKF_ECONFIG;
#else
    if (cfg->N < 1 || cfg->Nm < 1 || !(cfg->v > 2))
        return POLICYKF_ECONFIG;
    st->cfg = cfg;
    for (i = 0; i < 4; i++) {
        st->x[i] = cfg->m.x0[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = cfg->m.P0[i][j];
    }
    st->k = 0;
    st->n_iter = 0;
    st->converged = 0;
    st->n_match = 0;
    return POLICYKF_OK;
#endif
}

/* match_1.m: KL-match Student-t scale matrix from DOF v1 to DOF v2; returns iteration count */
static int match_1(real_t Sigma2[4][4], const real_t Sigma1[4][4], real_t v1, real_t v2, int Nm,
                   astf_work_t *w)
{
    const real_t n = 4;
    real_t c0, c1, tr, ci, sc;
    int i, j, it, same;

    /* Sigma2=((v2-2)*v1)/((v1-2)*v2)*Sigma1; */
    c0 = ((v2 - 2) * v1) / ((v1 - 2) * v2);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            Sigma2[i][j] = c0 * Sigma1[i][j];

    /* sigma1=v1/(v1-2)*Sigma1; (written inside loop in original code, identical each iteration) */
    c1 = v1 / (v1 - 2);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->sigma1[i][j] = c1 * Sigma1[i][j];

    for (it = 1; it <= Nm; it++) {
        /* Sigma20=Sigma2; */
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->Sigma20[i][j] = Sigma2[i][j];

        /* ci=((v1+trace(sigma1*inv(Sigma2)))/(v1+n))*((v1-2)/v1); */
        mat_rdiv_44_44(w->X44, w->sigma1, Sigma2);
        tr = mat_trace_44(w->X44);
        ci = ((v1 + tr) / (v1 + n)) * ((v1 - 2) / v1);

        /* Sigma2=ci*(v2+n)/(v2+trace(sigma1*inv(Sigma2)))*sigma1; */
        sc = ci * (v2 + n) / (v2 + tr);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                Sigma2[i][j] = sc * w->sigma1[i][j];

        /* if norm(Sigma2-Sigma20)<1e-98, break; end (exact fixed point) */
        same = 1;
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                if (!(Sigma2[i][j] - w->Sigma20[i][j] == 0))
                    same = 0;
        if (same)
            break;
    }
    return (it > Nm) ? Nm : it;
}

int astf_step(astf_state_t *st, const real_t z[2], void *work)
{
    const astf_cfg_t *c = st->cfg;
    const cv_model_t *m = &c->m;
    astf_work_t *w = (astf_work_t *)work;
    const real_t v = c->v, nz = 2;
    real_t cs, vvv, c1, c2, ct, cl, td, deta2, sc;
    int i, j, it;

    /* ---- Time update: xkk1=F*xkk;  Pkk1=F*((v-2)/v*Pkk)*F'+Q0;  Pkk1_0=Pkk1; ---- */
    mat_vec_44(w->xkk1, m->F, st->x);
    cs = (v - 2) / v;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->Ps[i][j] = cs * st->P[i][j];
    mat_mul_44_44(w->FP, m->F, w->Ps);
    mat_mul_44_44t(w->Pkk1, w->FP, m->F);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++) {
            w->Pkk1[i][j] += m->Q[i][j];
            w->Pkk1_0[i][j] = w->Pkk1[i][j];
        }

    /* ---- Measurement update: xkk=xkk1;  Pkk=Pkk1;  vvv=v; ---- */
    for (i = 0; i < 4; i++) {
        st->x[i] = w->xkk1[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = w->Pkk1[i][j];
    }
    vvv = v;

    st->converged = 0;
    for (it = 1; it <= c->N; it++) {
        /* xkk_i=xkk; */
        for (i = 0; i < 4; i++)
            w->xkk_i[i] = st->x[i];

        /* ---- Estimate Pkk1 and R ---- */
        /* Ak=(vvv/(vvv-2))*Pkk+(xkk-xkk1)*(xkk-xkk1)'; */
        c1 = vvv / (vvv - 2);
        for (i = 0; i < 4; i++)
            w->dx[i] = st->x[i] - w->xkk1[i];
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->Ak[i][j] = c1 * st->P[i][j] + w->dx[i] * w->dx[j];
        POLICYKF_MAC(16);
        /* Bk=(z-H*xkk)*(z-H*xkk)'+(vvv/(vvv-2))*H*Pkk*H'; */
        mat_vec_24(w->r, m->H, st->x);
        for (i = 0; i < 2; i++)
            w->r[i] = z[i] - w->r[i];
        mat_mul_24_44(w->HP, m->H, st->P);
        mat_mul_24_24t(w->HPH, w->HP, m->H);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->Bk[i][j] = w->r[i] * w->r[j] + c1 * w->HPH[i][j];
        POLICYKF_MAC(4);
        /* Pkk1=(1-tau)*Pkk1_0+tau*((vvv-2)/vvv)*Ak; */
        c2 = (vvv - 2) / vvv;
        ct = c->tau * c2;
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->Pkk1[i][j] = ((real_t)1 - c->tau) * w->Pkk1_0[i][j] + ct * w->Ak[i][j];
        /* R=(1-lambda)*R0+lambda*((vvv-2)/vvv)*Bk; */
        cl = c->lambda * c2;
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->R[i][j] = ((real_t)1 - c->lambda) * m->R[i][j] + cl * w->Bk[i][j];

        /* ---- Student-t posterior ---- */
        /* zkk1=H*xkk1;  Pzzkk1=H*Pkk1*H'+R;  Pxzkk1=Pkk1*H'; */
        mat_vec_24(w->zkk1, m->H, w->xkk1);
        mat_mul_24_44(w->HPk, m->H, w->Pkk1);
        mat_mul_24_24t(w->Pzz, w->HPk, m->H);
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->Pzz[i][j] += w->R[i][j];
        mat_mul_44_24t(w->Pxz, w->Pkk1, m->H);
        /* Wk=Pxzkk1*inv(Pzzkk1); */
        mat_rdiv_42_22(w->W, w->Pxz, w->Pzz);
        /* xkk=xkk1+Wk*(z-zkk1); */
        for (i = 0; i < 2; i++)
            w->nu[i] = z[i] - w->zkk1[i];
        mat_vec_42(w->Wnu, w->W, w->nu);
        for (i = 0; i < 4; i++)
            st->x[i] = w->xkk1[i] + w->Wnu[i];
        /* deta2=(z-zkk1)'*inv(Pzzkk1)*(z-zkk1); */
        mat_inv_22(w->Si, w->Pzz);
        vec_mat_22(w->nuS, w->nu, w->Si);
        deta2 = w->nuS[0] * w->nu[0] + w->nuS[1] * w->nu[1];
        POLICYKF_MAC(2);
        /* Pkk=(v+deta2)/(v+nz)*(Pkk1-Wk*Pzzkk1*Wk'); */
        mat_mul_42_22(w->WS, w->W, w->Pzz);
        mat_mul_42_42t(w->WSW, w->WS, w->W);
        sc = (v + deta2) / (v + nz);
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                st->P[i][j] = sc * (w->Pkk1[i][j] - w->WSW[i][j]);
        /* vvv=v+nz; */
        vvv = v + nz;

        /* ---- Judge convergence: td=norm(xkk-xkk_i)/norm(xkk);  if td<=1e-16, break; end ---- */
        for (i = 0; i < 4; i++)
            w->dx[i] = st->x[i] - w->xkk_i[i];
        td = vec_norm4(w->dx) / vec_norm4(st->x);
        if (td <= (real_t)1e-16) {
            st->converged = 1;
            break;
        }
    }
    st->n_iter = (it > c->N) ? c->N : it;

    /* ---- Final update: Pkk=(v/(v-2))*match_1(xkk,Pkk,vvv,v,100); ---- */
    st->n_match = match_1(w->Sigma2, st->P, vvv, v, c->Nm, w);
    sc = v / (v - 2);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            st->P[i][j] = sc * w->Sigma2[i][j];

    st->k++;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}
