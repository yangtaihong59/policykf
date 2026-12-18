/*
 * classic_dispatch.c - Unified dispatch layer for classic MCU timing (superset of policykf_dispatch.c with extended baseline branches)
 */
#define _POSIX_C_SOURCE 200112L     /* posix_memalign */
#include <stdlib.h>
#include <string.h>
#include "classic_dispatch.h"

static const char *NAMES[M_COUNT] = {"KF", "GPB", "AORKF", "SSMKF-S", "SWRKF", "ASTF", "RSTKF",
                                     "PolicyKF","SSMKF","MORKF","IVBKF","VBAKF-PR","SWVAKF","Huber-KF","RSTKF-YH07","RSTKF_fixed","RSTKF_adaptive","STKF","mixture_STKF","st_ghsst","sl_ghsst","vg_ghsst","st_ghvg","sl_ghvg","vg_ghvg"};

const char *filt_name(int method)
{
    return (method >= 0 && method < M_COUNT) ? NAMES[method] : "?";
}

int filt_method(const char *name)
{
    int i;
    for (i = 0; i < M_COUNT; i++)
        if (strcmp(name, NAMES[i]) == 0)
            return i;
    return -1;
}

void filt_unpack_model(cv_model_t *m, const double *p)
{
    int i, j;
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            m->F[i][j] = (real_t)p[4 * i + j];
    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++)
            m->H[i][j] = (real_t)p[16 + 4 * i + j];
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            m->Q[i][j] = (real_t)p[24 + 4 * i + j];
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            m->R[i][j] = (real_t)p[40 + 2 * i + j];
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            m->P0[i][j] = (real_t)p[44 + 4 * i + j];
    for (i = 0; i < 4; i++)
        m->x0[i] = (real_t)p[60 + i];
}

static double par_or(const double *par, int npar, int i, double dflt)
{
    return (par != 0 && i < npar) ? par[i] : dflt;
}

int filt_setup(filt_t *f, int method, const double *par, int npar, const double *model,
               const double *bank, int nbank)
{
    cv_model_t m;
    int i, k;
    memset(f, 0, sizeof(*f));
    f->method = method;
    filt_unpack_model(&m, model);
    if (par == 0)
        npar = 0;

    if (method >= M_EXT_START && method < M_COUNT) {
        ext_cfg_t *c = &f->cfg.ext;
        ext_default(c, &m, method - M_EXT_START);
        switch (c->kind) {
        case 0:
            c->sigma = (real_t)par_or(par,npar,0,c->sigma);
            c->v = (real_t)par_or(par,npar,1,c->v);
            c->N = (int)par_or(par,npar,2,c->N);
            c->flag = (int)par_or(par,npar,3,c->flag);
            break;
        case 1:
            c->sigma = (real_t)par_or(par,npar,0,c->sigma);
            c->v = (real_t)par_or(par,npar,1,c->v);
            c->N = (int)par_or(par,npar,2,c->N);
            c->flag = (int)par_or(par,npar,3,c->flag);
            break;
        case 2:
            c->N = (int)par_or(par,npar,0,c->N);
            c->v = (real_t)par_or(par,npar,1,c->v);
            c->rou = (real_t)par_or(par,npar,2,c->rou);
            break;
        case 3:
            c->N = (int)par_or(par,npar,0,c->N);
            c->tao_P = (real_t)par_or(par,npar,1,c->tao_P);
            c->tao_R = (real_t)par_or(par,npar,2,c->tao_R);
            c->rou = (real_t)par_or(par,npar,3,c->rou);
            break;
        case 4:
            c->L = (int)par_or(par,npar,0,c->L);
            c->rou = (real_t)par_or(par,npar,1,c->rou);
            break;
        case 5:
            c->gama = (real_t)par_or(par,npar,0,c->gama);
            c->N = (int)par_or(par,npar,1,c->N);
            break;
        case 6:
            c->N = (int)par_or(par,npar,0,c->N);
            c->v1 = (real_t)par_or(par,npar,1,c->v1);
            c->v2 = (real_t)par_or(par,npar,2,c->v2);
            c->tao = (real_t)par_or(par,npar,3,c->tao);
            break;
        case 7:
            c->N = (int)par_or(par,npar,0,c->N);
            c->v1 = (real_t)par_or(par,npar,1,c->v1);
            c->v2 = (real_t)par_or(par,npar,2,c->v2);
            break;
        case 8:
            c->N = (int)par_or(par,npar,0,c->N);
            c->v1 = (real_t)par_or(par,npar,1,c->v1);
            c->v2 = (real_t)par_or(par,npar,2,c->v2);
            c->tao = (real_t)par_or(par,npar,3,c->tao);
            break;
        case 9:
            c->N = (int)par_or(par,npar,0,c->N);
            c->tao_P = (real_t)par_or(par,npar,1,c->tao_P);
            c->tao_R = (real_t)par_or(par,npar,2,c->tao_R);
            c->a = (real_t)par_or(par,npar,3,c->a);
            c->b = (real_t)par_or(par,npar,4,c->b);
            c->c = (real_t)par_or(par,npar,5,c->c);
            c->d = (real_t)par_or(par,npar,6,c->d);
            break;
        case 10:
            c->N = (int)par_or(par,npar,0,c->N);
            c->v1 = (real_t)par_or(par,npar,1,c->v1);
            c->v2 = (real_t)par_or(par,npar,2,c->v2);
            c->pik = (real_t)par_or(par,npar,3,c->pik);
            c->rou = (real_t)par_or(par,npar,4,c->rou);
            c->u0 = (real_t)par_or(par,npar,5,c->u0);
            c->alpha0 = (real_t)par_or(par,npar,6,c->alpha0);
            break;
        case 11:
            c->N = (int)par_or(par,npar,0,c->N);
            c->w = (real_t)par_or(par,npar,1,c->w);
            c->v = (real_t)par_or(par,npar,2,c->v);
            c->tao1 = (real_t)par_or(par,npar,3,c->tao1);
            c->tao2 = (real_t)par_or(par,npar,4,c->tao2);
            c->beta2 = (real_t)par_or(par,npar,5,c->beta2);
            c->sigma2 = (real_t)par_or(par,npar,6,c->sigma2);
            break;
        case 12:
            c->N = (int)par_or(par,npar,0,c->N);
            c->w = (real_t)par_or(par,npar,1,c->w);
            c->v = (real_t)par_or(par,npar,2,c->v);
            c->tao1 = (real_t)par_or(par,npar,3,c->tao1);
            c->tao2 = (real_t)par_or(par,npar,4,c->tao2);
            c->beta2 = (real_t)par_or(par,npar,5,c->beta2);
            c->sigma2 = (real_t)par_or(par,npar,6,c->sigma2);
            break;
        case 13:
            c->N = (int)par_or(par,npar,0,c->N);
            c->w = (real_t)par_or(par,npar,1,c->w);
            c->v = (real_t)par_or(par,npar,2,c->v);
            c->tao1 = (real_t)par_or(par,npar,3,c->tao1);
            c->tao2 = (real_t)par_or(par,npar,4,c->tao2);
            c->beta2 = (real_t)par_or(par,npar,5,c->beta2);
            c->sigma2 = (real_t)par_or(par,npar,6,c->sigma2);
            break;
        case 14:
            c->N = (int)par_or(par,npar,0,c->N);
            c->w = (real_t)par_or(par,npar,1,c->w);
            c->v = (real_t)par_or(par,npar,2,c->v);
            c->tao1 = (real_t)par_or(par,npar,3,c->tao1);
            c->tao2 = (real_t)par_or(par,npar,4,c->tao2);
            c->beta2 = (real_t)par_or(par,npar,5,c->beta2);
            c->sigma2 = (real_t)par_or(par,npar,6,c->sigma2);
            break;
        case 15:
            c->N = (int)par_or(par,npar,0,c->N);
            c->w = (real_t)par_or(par,npar,1,c->w);
            c->v = (real_t)par_or(par,npar,2,c->v);
            c->tao1 = (real_t)par_or(par,npar,3,c->tao1);
            c->tao2 = (real_t)par_or(par,npar,4,c->tao2);
            c->beta2 = (real_t)par_or(par,npar,5,c->beta2);
            c->sigma2 = (real_t)par_or(par,npar,6,c->sigma2);
            break;
        case 16:
            c->N = (int)par_or(par,npar,0,c->N);
            c->w = (real_t)par_or(par,npar,1,c->w);
            c->v = (real_t)par_or(par,npar,2,c->v);
            c->tao1 = (real_t)par_or(par,npar,3,c->tao1);
            c->tao2 = (real_t)par_or(par,npar,4,c->tao2);
            c->beta2 = (real_t)par_or(par,npar,5,c->beta2);
            c->sigma2 = (real_t)par_or(par,npar,6,c->sigma2);
            break;
        default: return -1;
        }
        f->work_bytes = sizeof(ext_work_t);
    } else
    switch (method) {
    case M_KF:
        f->cfg.kf.m = m;
        f->work_bytes = kf_work_bytes(&f->cfg.kf);
        break;
    case M_GPB: {
        gpb_cfg_t *c = &f->cfg.gpb;
        c->m = m;
        c->Kp = (int)par_or(par, npar, 0, 3);
        c->Kk = (int)par_or(par, npar, 1, 3);
        c->L = (int)par_or(par, npar, 2, 1);
        c->prune_rel = (real_t)par_or(par, npar, 3, 1e-16);
        c->bank = 0;
        if (bank != 0) {
            int S = gpb_num_labels(c->Kp, c->Kk);
            if (nbank != S)
                return -2;
            f->bank = (gpb_label_t *)malloc((size_t)S * sizeof(gpb_label_t));
            if (f->bank == 0)
                return -3;
            for (i = 0; i < S; i++) {
                const double *row = bank + 13 * i;
                for (k = 0; k < GPB_K; k++) {
                    f->bank[i].sq[k] = (real_t)row[k];
                    f->bank[i].sr[k] = (real_t)row[4 + k];
                    f->bank[i].lp[k] = (real_t)row[8 + k];
                }
                f->bank[i].lw0 = (real_t)row[12];
            }
            c->bank = f->bank;
        }
        f->work_bytes = gpb_work_bytes(c);
        break;
    }
    case M_AORKF: {
        aorkf_cfg_t *c = &f->cfg.aorkf;
        aorkf_default(c, &m);
        c->sigma = (real_t)par_or(par, npar, 0, c->sigma);
        c->v = (real_t)par_or(par, npar, 1, c->v);
        c->tao_P = (real_t)par_or(par, npar, 2, c->tao_P);
        c->tao_R = (real_t)par_or(par, npar, 3, c->tao_R);
        c->N = (int)par_or(par, npar, 4, c->N);
        c->epsilon = (real_t)par_or(par, npar, 5, c->epsilon);
        c->flag = (int)par_or(par, npar, 6, c->flag);
        f->work_bytes = aorkf_work_bytes(c);
        break;
    }
    case M_SSMKF_S: {
        ssmkf_s_cfg_t *c = &f->cfg.ssmkf;
        ssmkf_s_default(c, &m);
        c->sigma = (real_t)par_or(par, npar, 0, c->sigma);
        c->v = (real_t)par_or(par, npar, 1, c->v);
        c->N = (int)par_or(par, npar, 2, c->N);
        c->flag = (int)par_or(par, npar, 3, c->flag);
        f->work_bytes = ssmkf_s_work_bytes(c);
        break;
    }
    case M_SWRKF: {
        swrkf_cfg_t *c = &f->cfg.swrkf;
        swrkf_default(c, &m);
        c->N = (int)par_or(par, npar, 0, c->N);
        c->L = (int)par_or(par, npar, 1, c->L);
        c->rou = (real_t)par_or(par, npar, 2, c->rou);
        c->omega = (real_t)par_or(par, npar, 3, c->omega);
        c->nu = (real_t)par_or(par, npar, 4, c->nu);
        c->tao_Q = (real_t)par_or(par, npar, 5, c->tao_Q);
        c->tao_R = (real_t)par_or(par, npar, 6, c->tao_R);
        c->epsilon = (real_t)par_or(par, npar, 7, c->epsilon);
        f->work_bytes = swrkf_work_bytes(c);
        break;
    }
    case M_ASTF: {
        astf_cfg_t *c = &f->cfg.astf;
        astf_default(c, &m);
        c->v = (real_t)par_or(par, npar, 0, c->v);
        c->N = (int)par_or(par, npar, 1, c->N);
        c->tau = (real_t)par_or(par, npar, 2, c->tau);
        c->lambda = (real_t)par_or(par, npar, 3, c->lambda);
        c->Nm = (int)par_or(par, npar, 4, c->Nm);
        f->work_bytes = astf_work_bytes(c);
        break;
    }
    case M_RSTKF: {
        rstkf_cfg_t *c = &f->cfg.rstkf;
        rstkf_default(c, &m);
        c->N = (int)par_or(par, npar, 0, c->N);
        c->v1 = (real_t)par_or(par, npar, 1, c->v1);
        c->v2 = (real_t)par_or(par, npar, 2, c->v2);
        c->tao = (real_t)par_or(par, npar, 3, c->tao);
        f->work_bytes = rstkf_work_bytes(c);
        break;
    }
    default:
        return -1;
    }
    /* 64-byte aligned workspace */
    {
        size_t n = (f->work_bytes + 63) & ~(size_t)63;
        if (posix_memalign(&f->work, 64, n > 0 ? n : 64) != 0) {
            f->work = 0;
            return -3;
        }
        memset(f->work, 0, n > 0 ? n : 64);
    }
    return 0;
}

void filt_free(filt_t *f)
{
    free(f->work);
    free(f->bank);
    free(f->wbuf);
    f->work = 0;
    f->bank = 0;
    f->wbuf = 0;
}

int filt_setup_policykf(filt_t *f, const double *model, const unsigned char *blob, size_t nblob)
{
    size_t n;
    memset(f, 0, sizeof(*f));
    f->method = M_POLICYKF;
    filt_unpack_model(&f->cfg.policykf.m, model);
    f->wbuf_count = policykf_net_param_count(blob, nblob);
    if (f->wbuf_count == 0)
        return -1;
    f->wbuf = (net_t *)malloc(f->wbuf_count * sizeof(net_t));
    if (f->wbuf == 0)
        return -3;
    {
        int rc = policykf_net_load(&f->net, blob, nblob, f->wbuf, f->wbuf_count);
        if (rc != 0)
            return rc; /* Preserve blob version error so callers can explicitly request re-export */
    }
    f->cfg.policykf.net = &f->net;
    f->work_bytes = policykf_work_bytes(&f->cfg.policykf);
    n = (f->work_bytes + 63) & ~(size_t)63;
    if (posix_memalign(&f->work, 64, n) != 0) {
        f->work = 0;
        return -3;
    }
    memset(f->work, 0, n);
    return 0;
}

int filt_init(filt_t *f)
{
    if(f->method>=M_EXT_START) return ext_init(&f->cfg.ext,&f->st.ext,f->work);
    switch (f->method) {
    case M_KF: return kf_init(&f->cfg.kf, &f->st.kf, f->work);
    case M_GPB: return gpb_init(&f->cfg.gpb, &f->st.gpb, f->work);
    case M_AORKF: return aorkf_init(&f->cfg.aorkf, &f->st.aorkf, f->work);
    case M_SSMKF_S: return ssmkf_s_init(&f->cfg.ssmkf, &f->st.ssmkf, f->work);
    case M_SWRKF: return swrkf_init(&f->cfg.swrkf, &f->st.swrkf, f->work);
    case M_ASTF: return astf_init(&f->cfg.astf, &f->st.astf, f->work);
    case M_RSTKF: return rstkf_init(&f->cfg.rstkf, &f->st.rstkf, f->work);
    case M_POLICYKF: return policykf_init(&f->cfg.policykf, &f->st.policykf, f->work);
    default: return -1;
    }
}

int filt_step(filt_t *f, const real_t z[2])
{
    if(f->method>=M_EXT_START) return ext_step(&f->st.ext,z,f->work);
    switch (f->method) {
    case M_KF: return kf_step(&f->st.kf, z, f->work);
    case M_GPB: return gpb_step(&f->st.gpb, z, f->work);
    case M_AORKF: return aorkf_step(&f->st.aorkf, z, f->work);
    case M_SSMKF_S: return ssmkf_s_step(&f->st.ssmkf, z, f->work);
    case M_SWRKF: return swrkf_step(&f->st.swrkf, z, f->work);
    case M_ASTF: return astf_step(&f->st.astf, z, f->work);
    case M_RSTKF: return rstkf_step(&f->st.rstkf, z, f->work);
    case M_POLICYKF: return policykf_step(&f->st.policykf, z, f->work);
    default: return -1;
    }
}

/* State x and P fields for each method */
static real_t *filt_x(filt_t *f, real_t (**P)[4])
{
    if(f->method>=M_EXT_START) {*P=f->st.ext.P;return f->st.ext.x;}
    switch (f->method) {
    case M_KF: *P = f->st.kf.P; return f->st.kf.x;
    case M_GPB: *P = f->st.gpb.P; return f->st.gpb.x;
    case M_AORKF: *P = f->st.aorkf.P; return f->st.aorkf.x;
    case M_SSMKF_S: *P = f->st.ssmkf.P; return f->st.ssmkf.x;
    case M_SWRKF: *P = f->st.swrkf.P; return f->st.swrkf.x;
    case M_ASTF: *P = f->st.astf.P; return f->st.astf.x;
    case M_POLICYKF: *P = f->st.policykf.P; return f->st.policykf.x;
    default: *P = f->st.rstkf.P; return f->st.rstkf.x;
    }
}

void filt_get(const filt_t *f, double x[4], double P[16])
{
    real_t (*Pm)[4];
    const real_t *xm = filt_x((filt_t *)f, &Pm);
    int i, j;
    for (i = 0; i < 4; i++) {
        x[i] = (double)xm[i];
        for (j = 0; j < 4; j++)
            P[4 * i + j] = (double)Pm[i][j];
    }
}

void filt_set_xP(filt_t *f, const double x[4], const double P[16])
{
    real_t (*Pm)[4];
    real_t *xm = filt_x(f, &Pm);
    int i, j;
    for (i = 0; i < 4; i++) {
        xm[i] = (real_t)x[i];
        for (j = 0; j < 4; j++)
            Pm[i][j] = (real_t)P[4 * i + j];
    }
}

/*
 * Per-step diagnostics:
 *   KF     : 0, 0, 0, 0
 *   GPB    : active labels, expanded parent slots, candidate updates, cumulative log-evidence
 *   AORKF  : iterations, converged flag, λ1, λ2
 *   SSMKF-S: stage-1 iterations, stage-2 iterations, λ1, λ2
 *   SWRKF  : iterations, converged flag, window length M, 0
 *   ASTF   : main iterations, converged flag, match_1 count, 0
 *   RSTKF  : iterations, converged flag, E[ξ], E[λ]
 *   PolicyKF   : λ1, λ2, α_pos, α_vel
 */
void filt_diag(const filt_t *f, double d[FILT_NDIAG])
{
    d[0] = d[1] = d[2] = d[3] = 0;
    if(f->method>=M_EXT_START) {d[0]=f->st.ext.n_iter;d[1]=f->st.ext.converged;d[2]=f->st.ext.lamda1;d[3]=f->st.ext.lamda2;return;}
    switch (f->method) {
    case M_GPB:
        d[0] = f->st.gpb.n_alive;
        d[1] = (double)f->st.gpb.n_parent;
        d[2] = (double)f->st.gpb.n_cand;
        d[3] = (double)f->st.gpb.logZ;
        break;
    case M_AORKF:
        d[0] = f->st.aorkf.n_iter;
        d[1] = f->st.aorkf.converged;
        d[2] = (double)f->st.aorkf.lamda1;
        d[3] = (double)f->st.aorkf.lamda2;
        break;
    case M_SSMKF_S:
        d[0] = f->st.ssmkf.n_iter_R;
        d[1] = f->st.ssmkf.n_iter_Q;
        d[2] = (double)f->st.ssmkf.lamda1;
        d[3] = (double)f->st.ssmkf.lamda2;
        break;
    case M_SWRKF:
        d[0] = f->st.swrkf.n_iter;
        d[1] = f->st.swrkf.converged;
        d[2] = f->st.swrkf.M;
        break;
    case M_ASTF:
        d[0] = f->st.astf.n_iter;
        d[1] = f->st.astf.converged;
        d[2] = f->st.astf.n_match;
        break;
    case M_RSTKF:
        d[0] = f->st.rstkf.n_iter;
        d[1] = f->st.rstkf.converged;
        d[2] = (double)f->st.rstkf.E_kasai;
        d[3] = (double)f->st.rstkf.E_lamda;
        break;
    case M_POLICYKF:
        d[0] = (double)f->st.policykf.lam[0];
        d[1] = (double)f->st.policykf.lam[1];
        d[2] = (double)f->st.policykf.alpha[0];
        d[3] = (double)f->st.policykf.alpha[1];
        break;
    default:
        break;
    }
}
