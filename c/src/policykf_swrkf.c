/*
 * policykf_swrkf.c -- SWRKF single step
 *
 * Line-by-line match to swrkf.m (original statements quoted in comments) and swrkf / swrkf_shift /
 * swrkf_iterate (win=None path) plus measurement window handling in policykf_bench/baselines/swrkf.py.
 * Matches Python port: beta_j = 0.5*(omega + tr(F_{Q,j}*Q^-1)) and b_j = 0.5*(nu + tr(F_{R,j}*R^-1))
 * via mrdivide; F_{R,j} uses xkN prior to overwriting in the backward pass; convergence check requires i >= 2.
 */
#include "policykf_swrkf.h"
#include "policykf_mat.h"

void swrkf_default(swrkf_cfg_t *cfg, const cv_model_t *m)
{
    cfg->m = *m;
    cfg->N = 2;
    cfg->L = 10;
    cfg->rou = (real_t)0.9816843611112658;     /* 1 - exp(-4), same double as Python default */
    cfg->omega = 5;
    cfg->nu = 5;
    cfg->tao_Q = 5;
    cfg->tao_R = 5;
    cfg->epsilon = (real_t)1e-8;
}

size_t swrkf_work_bytes(const swrkf_cfg_t *cfg)
{
    (void)cfg;
    return sizeof(swrkf_work_t);
}

int swrkf_init(const swrkf_cfg_t *cfg, swrkf_state_t *st, void *work)
{
    const cv_model_t *m = &cfg->m;
    int i, j;
    (void)work;
    if (cfg->L < 1 || cfg->L > SWRKF_LMAX || cfg->N < 1)
        return POLICYKF_ECONFIG;
    st->cfg = cfg;
    /* xkk_A=x0_hat;  Pkk_A=P0;  ykk_A=tao_Q;  Ykk_A=tao_Q*Q;  ukk_A=tao_R;  Ukk_A=tao_R*R; */
    st->nA = 1;
    for (i = 0; i < 4; i++) {
        st->x[i] = m->x0[i];
        st->xkk_A[0][i] = m->x0[i];
        for (j = 0; j < 4; j++) {
            st->P[i][j] = m->P0[i][j];
            st->Pkk_A[0][i][j] = m->P0[i][j];
            st->Ykk_A[0][i][j] = cfg->tao_Q * m->Q[i][j];
            st->Q[i][j] = m->Q[i][j];
        }
    }
    st->ykk_A[0] = cfg->tao_Q;
    st->ukk_A[0] = cfg->tao_R;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++) {
            st->Ukk_A[0][i][j] = cfg->tao_R * m->R[i][j];
            st->R[i][j] = m->R[i][j];
        }
    /* ksi=[];  lambda=[];  zA=[]; */
    st->nw = 0;
    st->nz = 0;
    st->t = 0;
    st->M = 0;
    st->n_iter = 0;
    st->converged = 0;
    return POLICYKF_OK;
}

/* Forward pass: M-step KF in window (Q_k = Q/xi_k, R_k = R/lambda_k); outputs in xkA[1..M], PkA[1..M] */
static void swrkf_forward(swrkf_state_t *st, swrkf_work_t *w, int M)
{
    const cv_model_t *m = &st->cfg->m;
    int i, j, k;
    for (k = 0; k < M; k++) {
        /* xk1k=F*xkk;  Qm{k}=Q/ksi(k);  Pk1k=F*Pkk*F'+Qm{k}; */
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++)
                w->Qm[k][i][j] = st->Q[i][j] / st->ksi[k];
        kf_time_update(w->xk1k, w->Pk1k, w->xkA[k], w->PkA[k], m->F, w->Qm[k], w->FP);
        /* z=zA(:,k);  zk1k=H*xk1k;  Rm{k}=R/lambda(k);  Pzzk1k=H*Pk1k*H'+Rm{k};  Pxzk1k=Pk1k*H';
         * Kk=Pxzk1k*inv(Pzzk1k);  xkk=xk1k+Kk*(z-zk1k);  Pkk=Pk1k-Kk*H*Pk1k; */
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++)
                w->Rm[k][i][j] = st->R[i][j] / st->lambda[k];
        kf_meas_update(w->xkA[k + 1], w->PkA[k + 1], w->xk1k, w->Pk1k, m->H, w->Rm[k],
                       st->zA[k], &w->t);
        /* Pkk=(Pkk+Pkk')/2; */
        for (i = 0; i < 4; i++)
            for (j = i + 1; j < 4; j++) {
                real_t a = (w->PkA[k + 1][i][j] + w->PkA[k + 1][j][i]) / 2;
                w->PkA[k + 1][i][j] = a;
                w->PkA[k + 1][j][i] = a;
            }
    }
}

/* Backward pass: RTS smoother accumulating F_{Q,j}, F_{R,j} and Ak = sum xi_j F_{Q,j}, Bk = sum lambda_j F_{R,j} */
static void swrkf_backward(swrkf_state_t *st, swrkf_work_t *w, int M)
{
    const cv_model_t *m = &st->cfg->m;
    int a, b, j;

    /* xkN=xkk;  PkN=Pkk;  Ak=zeros(nx);  Bk=zeros(nz); */
    for (a = 0; a < 4; a++) {
        w->xkN[a] = w->xkA[M][a];
        for (b = 0; b < 4; b++) {
            w->PkN[a][b] = w->PkA[M][a][b];
            w->Ak[a][b] = 0;
        }
    }
    for (a = 0; a < 2; a++)
        for (b = 0; b < 2; b++)
            w->Bk[a][b] = 0;

    for (j = M - 1; j >= 0; j--) {
        /* xk_1=xkA(:,j);  Pk_1=PkA(:,(j-1)*nx+1:j*nx);
         * xkk_1=F*xk_1;  Pkk_1=F*Pk_1*F'+Qm{j}; */
        kf_time_update(w->xkk_1, w->Pkk_1, w->xkA[j], w->PkA[j], m->F, w->Qm[j], w->FP);

        /* Gk_1=Pk_1*F'*inv(Pkk_1); */
        mat_mul_44_44t(w->PF, w->PkA[j], m->F);
        mat_rdiv_44_44(w->Gk_1, w->PF, w->Pkk_1);

        /* xk_1N=xk_1+Gk_1*(xkN-xkk_1); */
        for (a = 0; a < 4; a++)
            w->dxs[a] = w->xkN[a] - w->xkk_1[a];
        mat_vec_44(w->Gdx, w->Gk_1, w->dxs);
        for (a = 0; a < 4; a++)
            w->xk_1N[a] = w->xkA[j][a] + w->Gdx[a];

        /* Pk_1N=Pk_1+Gk_1*(PkN-Pkk_1)*Gk_1'; */
        for (a = 0; a < 4; a++)
            for (b = 0; b < 4; b++)
                w->Dp[a][b] = w->PkN[a][b] - w->Pkk_1[a][b];
        mat_mul_44_44(w->GD, w->Gk_1, w->Dp);
        mat_mul_44_44t(w->GDG, w->GD, w->Gk_1);
        for (a = 0; a < 4; a++)
            for (b = 0; b < 4; b++)
                w->Pk_1N[a][b] = w->PkA[j][a][b] + w->GDG[a][b];

        /* Pk_1kN=Gk_1*PkN; */
        mat_mul_44_44(w->Pk_1kN, w->Gk_1, w->PkN);

        /* F_Q=PkN-(F*Pk_1kN)'-F*Pk_1kN+F*Pk_1N*F'+(xkN-F*xk_1N)*(xkN-F*xk_1N)'; */
        mat_mul_44_44(w->FPk, m->F, w->Pk_1kN);
        mat_mul_44_44(w->FPs, m->F, w->Pk_1N);
        mat_mul_44_44t(w->FPF, w->FPs, m->F);
        mat_vec_44(w->Fx, m->F, w->xk_1N);
        for (a = 0; a < 4; a++)
            w->e[a] = w->xkN[a] - w->Fx[a];
        for (a = 0; a < 4; a++)
            for (b = 0; b < 4; b++)
                w->FQA[j][a][b] = w->PkN[a][b] - w->FPk[b][a] - w->FPk[a][b] + w->FPF[a][b] +
                                  w->e[a] * w->e[b];
        POLICYKF_MAC(16);

        /* Ak=Ak+F_Q*ksi(j); */
        for (a = 0; a < 4; a++)
            for (b = 0; b < 4; b++)
                w->Ak[a][b] = w->Ak[a][b] + w->FQA[j][a][b] * st->ksi[j];

        /* z=zA(:,j);  F_R=(z-H*xkN)*(z-H*xkN)'+H*PkN*H'; */
        mat_vec_24(w->r, m->H, w->xkN);
        for (a = 0; a < 2; a++)
            w->r[a] = st->zA[j][a] - w->r[a];
        mat_mul_24_44(w->HP, m->H, w->PkN);
        mat_mul_24_24t(w->HPH, w->HP, m->H);
        for (a = 0; a < 2; a++)
            for (b = 0; b < 2; b++)
                w->FRA[j][a][b] = w->r[a] * w->r[b] + w->HPH[a][b];
        POLICYKF_MAC(4);

        /* Bk=Bk+F_R*lambda(j); */
        for (a = 0; a < 2; a++)
            for (b = 0; b < 2; b++)
                w->Bk[a][b] = w->Bk[a][b] + w->FRA[j][a][b] * st->lambda[j];

        /* xkN=xk_1N;  PkN=Pk_1N; */
        for (a = 0; a < 4; a++) {
            w->xkN[a] = w->xk_1N[a];
            for (b = 0; b < 4; b++)
                w->PkN[a][b] = w->Pk_1N[a][b];
        }
    }
}

int swrkf_step(swrkf_state_t *st, const real_t z[2], void *work)
{
    const swrkf_cfg_t *c = st->cfg;
    swrkf_work_t *w = (swrkf_work_t *)work;
    const int L = c->L;
    real_t rM, yk1k, uk1k, ykk, ukk, td, alpha, a_nu, beta, b_nu, ks, lb;
    long t;
    int M, i, j, k, it;

    t = st->t + 1;

    /* Measurement window (swrkf_run): zA=[zA z], drop oldest once length reaches L */
    if (t <= L) {
        st->zA[st->nz][0] = z[0];
        st->zA[st->nz][1] = z[1];
        st->nz++;
    } else {
        for (k = 0; k < L - 1; k++) {
            st->zA[k][0] = st->zA[k + 1][0];
            st->zA[k][1] = st->zA[k + 1][1];
        }
        st->zA[L - 1][0] = z[0];
        st->zA[L - 1][1] = z[1];
    }

    /* if t<=L: M=t; ksi=[ksi 1]; lambda=[lambda 1];
     * else:    M=L; ksi=[ksi(2:end) 1]; lambda=[lambda(2:end) 1]; */
    if (t <= L) {
        M = (int)t;
        st->ksi[st->nw] = 1;
        st->lambda[st->nw] = 1;
        st->nw++;
    } else {
        M = L;
        for (k = 0; k < L - 1; k++) {
            st->ksi[k] = st->ksi[k + 1];
            st->lambda[k] = st->lambda[k + 1];
        }
        st->ksi[L - 1] = 1;
        st->lambda[L - 1] = 1;
    }

    /* yk1k=rou^M*ykk_A(1);  Yk1k=rou^M*Ykk_A(:,1:nx);  uk1k=rou^M*ukk_A(1);  Uk1k=rou^M*Ukk_A(:,1:nz); */
    rM = real_pow(c->rou, (real_t)M);
    yk1k = rM * st->ykk_A[0];
    uk1k = rM * st->ukk_A[0];
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->Yk1k[i][j] = rM * st->Ykk_A[0][i][j];
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            w->Uk1k[i][j] = rM * st->Ukk_A[0][i][j];

    /* xL=xkk_A(:,1);  PL=Pkk_A(:,1:nx);  xkk=zeros(nx,1); */
    for (i = 0; i < 4; i++) {
        w->xkA[0][i] = st->xkk_A[0][i];
        st->x[i] = 0;
        for (j = 0; j < 4; j++) {
            w->PkA[0][i][j] = st->Pkk_A[0][i][j];
            st->P[i][j] = st->Pkk_A[0][i][j];
        }
    }
    ykk = yk1k;
    ukk = uk1k;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->Ykk[i][j] = w->Yk1k[i][j];
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            w->Ukk[i][j] = w->Uk1k[i][j];

    st->converged = 0;
    for (it = 1; it <= c->N; it++) {
        /* xkk_i=xkk; */
        for (i = 0; i < 4; i++)
            w->xkk_i[i] = st->x[i];

        /* ---- Forward M-step KF ---- */
        swrkf_forward(st, w, M);
        for (i = 0; i < 4; i++) {
            st->x[i] = w->xkA[M][i];
            for (j = 0; j < 4; j++)
                st->P[i][j] = w->PkA[M][i][j];
        }

        /* ---- Backward RTS smoother and noise second moments ---- */
        swrkf_backward(st, w, M);

        /* td=norm(xkk-xkk_i)/norm(xkk);  if td<=epsilon && i>=2, break; end */
        for (i = 0; i < 4; i++)
            w->dx[i] = st->x[i] - w->xkk_i[i];
        td = vec_norm4(w->dx) / vec_norm4(st->x);
        if (it >= 2 && td <= c->epsilon) {
            st->converged = 1;
            break;
        }

        /* ---- Student-t scales xi, lambda ----
         * alpha(j)=0.5*(omega+nx);  beta(j)=0.5*(omega+trace(FQA_j*inv(Q)));
         * a(j)=0.5*(nu+nz);         b(j)=0.5*(nu+trace(FRA_j*inv(R)));
         * ksi=alpha./beta;  lambda=a./b;  if ksi(j)<1e-16, ksi(j)=1e-16; end (same for lambda) */
        alpha = (real_t)0.5 * (c->omega + (real_t)4);
        a_nu = (real_t)0.5 * (c->nu + (real_t)2);
        for (j = 0; j < M; j++) {
            mat_rdiv_44_44(w->X44, w->FQA[j], st->Q);
            beta = (real_t)0.5 * (c->omega + mat_trace_44(w->X44));
            mat_rdiv_22_22(w->X22, w->FRA[j], st->R);
            b_nu = (real_t)0.5 * (c->nu + mat_trace_22(w->X22));
            ks = alpha / beta;
            lb = a_nu / b_nu;
            st->ksi[j] = (ks < (real_t)1e-16) ? (real_t)1e-16 : ks;
            st->lambda[j] = (lb < (real_t)1e-16) ? (real_t)1e-16 : lb;
        }

        /* ---- Inverse-Wishart update of Q, R ----
         * ykk=yk1k+M;  Ykk=Yk1k+Ak;  ukk=uk1k+M;  Ukk=Uk1k+Bk;
         * Q=Ykk/ykk;  R=Ukk/ukk;  Q=(Q+Q')/2;  R=(R+R')/2; */
        ykk = yk1k + (real_t)M;
        ukk = uk1k + (real_t)M;
        for (i = 0; i < 4; i++)
            for (j = 0; j < 4; j++) {
                w->Ykk[i][j] = w->Yk1k[i][j] + w->Ak[i][j];
                st->Q[i][j] = w->Ykk[i][j] / ykk;
            }
        for (i = 0; i < 2; i++)
            for (j = 0; j < 2; j++) {
                w->Ukk[i][j] = w->Uk1k[i][j] + w->Bk[i][j];
                st->R[i][j] = w->Ukk[i][j] / ukk;
            }
        for (i = 0; i < 4; i++)
            for (j = i + 1; j < 4; j++) {
                real_t q = (st->Q[i][j] + st->Q[j][i]) / 2;
                st->Q[i][j] = q;
                st->Q[j][i] = q;
            }
        {
            real_t q = (st->R[0][1] + st->R[1][0]) / 2;
            st->R[0][1] = q;
            st->R[1][0] = q;
        }
    }
    st->M = M;
    st->n_iter = (it > c->N) ? c->N : it;

    /* ---- Storing data: append while t < L, otherwise drop oldest before appending ---- */
    if (t >= L) {
        for (k = 0; k < st->nA - 1; k++) {
            for (i = 0; i < 4; i++) {
                st->xkk_A[k][i] = st->xkk_A[k + 1][i];
                for (j = 0; j < 4; j++) {
                    st->Pkk_A[k][i][j] = st->Pkk_A[k + 1][i][j];
                    st->Ykk_A[k][i][j] = st->Ykk_A[k + 1][i][j];
                }
            }
            st->ykk_A[k] = st->ykk_A[k + 1];
            st->ukk_A[k] = st->ukk_A[k + 1];
            for (i = 0; i < 2; i++)
                for (j = 0; j < 2; j++)
                    st->Ukk_A[k][i][j] = st->Ukk_A[k + 1][i][j];
        }
        st->nA--;
    }
    k = st->nA;
    for (i = 0; i < 4; i++) {
        st->xkk_A[k][i] = st->x[i];
        for (j = 0; j < 4; j++) {
            st->Pkk_A[k][i][j] = st->P[i][j];
            st->Ykk_A[k][i][j] = w->Ykk[i][j];
        }
    }
    st->ykk_A[k] = ykk;
    st->ukk_A[k] = ukk;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            st->Ukk_A[k][i][j] = w->Ukk[i][j];
    st->nA++;

    st->t = t;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}
