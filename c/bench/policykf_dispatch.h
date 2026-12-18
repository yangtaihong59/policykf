/*
 * policykf_dispatch.h -- Unified dispatch layer for testing and benchmarking (not part of the filter library; may use libc)
 *
 * Wraps all filter methods into a single filt_t: builds config from method ID and double parameter
 * array, allocates workspace, invokes init/step, and extracts x, P, and diagnostics as double.
 */
#ifndef POLICYKF_DISPATCH_H
#define POLICYKF_DISPATCH_H

#include <stddef.h>
#include "policykf.h"

enum {
    M_KF = 0,       /* Nominal KF (kf.m) */
    M_GPB = 1,      /* GPB-L label bank (GPB1 / R-prior) */
    M_AORKF = 2,
    M_SSMKF_S = 3,
    M_SWRKF = 4,
    M_ASTF = 5,
    M_RSTKF = 6,
    M_POLICYKF = 7, /* Learned robust KF (C2); weights loaded via filt_setup_policykf */
    M_COUNT = 8
};

#define FILT_NDIAG 4        /* Number of per-step diagnostics (see filt_diag) */
#define FILT_MODEL_LEN 64   /* Packed model layout: F16 H8 Q16 R4 P0 16 x0 4 */

typedef struct {
    int method;
    union {
        kf_cfg_t kf;
        gpb_cfg_t gpb;
        aorkf_cfg_t aorkf;
        ssmkf_s_cfg_t ssmkf;
        swrkf_cfg_t swrkf;
        astf_cfg_t astf;
        rstkf_cfg_t rstkf;
        policykf_cfg_t policykf;
    } cfg;
    union {
        kf_state_t kf;
        gpb_state_t gpb;
        aorkf_state_t aorkf;
        ssmkf_s_state_t ssmkf;
        swrkf_state_t swrkf;
        astf_state_t astf;
        rstkf_state_t rstkf;
        policykf_state_t policykf;
    } st;
    void *work;
    size_t work_bytes;
    gpb_label_t *bank;      /* Optional external GPB label table (owned by dispatch layer) */
    policykf_net_t net;     /* PolicyKF network (owned by dispatch layer) */
    net_t *wbuf;            /* PolicyKF weight buffer */
    size_t wbuf_count;
} filt_t;

/* Method ID <-> name conversion */
const char *filt_name(int method);
int filt_method(const char *name);

/* Unpack model (double -> real_t) */
void filt_unpack_model(cv_model_t *m, const double *model);

/*
 * Build config and allocate workspace. Uses author defaults when par is NULL or npar == 0.
 * Parameter order:
 *   GPB    : Kp, Kk, L, prune_rel
 *   AORKF  : sigma, v, tao_P, tao_R, N, epsilon, flag
 *   SSMKF-S: sigma, v, N, flag
 *   SWRKF  : N, L, rou, omega, nu, tao_Q, tao_R, epsilon
 *   ASTF   : v, N, tau, lambda, Nm
 *   RSTKF  : N, v1, v2, tao
 * When bank (S x 13 doubles) is non-NULL, GPB uses the external label table. Returns 0 on success.
 */
int filt_setup(filt_t *f, int method, const double *par, int npar, const double *model,
               const double *bank, int nbank);
void filt_free(filt_t *f);

/* PolicyKF: parse in-memory weight blob, build config, and allocate workspace; returns 0 on success */
int filt_setup_policykf(filt_t *f, const double *model, const unsigned char *blob, size_t nblob);

int filt_init(filt_t *f);
int filt_step(filt_t *f, const real_t z[2]);
void filt_get(const filt_t *f, double x[4], double P[16]);
void filt_set_xP(filt_t *f, const double x[4], const double P[16]);
void filt_diag(const filt_t *f, double d[FILT_NDIAG]);

#endif /* POLICYKF_DISPATCH_H */
