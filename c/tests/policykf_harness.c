/*
 * policykf_harness.c -- Full-trajectory and single-step ctypes entrypoints (compiled into libpolicykf_fp64.so, libpolicykf_fp32.so)
 *
 * All inputs and outputs are double; FP32 builds convert to float on entry and cast back to double on exit.
 */
#include <stdlib.h>
#include <string.h>
#include "policykf_dispatch.h"

#ifdef POLICYKF_MAC_COUNT
unsigned long long policykf_mac_counter = 0;
#endif

int policykf_h_real_bytes(void)
{
    return (int)sizeof(real_t);
}

int policykf_h_ndiag(void)
{
    return FILT_NDIAG;
}

long policykf_h_work_bytes(int method, const double *par, int npar, const double *model)
{
    filt_t f;
    long n;
    if (filt_setup(&f, method, par, npar, model, 0, 0) != 0) {
        filt_free(&f);
        return -1;
    }
    n = (long)f.work_bytes;
    filt_free(&f);
    return n;
}

long policykf_h_state_bytes(int method)
{
    switch (method) {
    case M_KF: return (long)sizeof(kf_state_t);
    case M_GPB: return (long)sizeof(gpb_state_t);
    case M_AORKF: return (long)sizeof(aorkf_state_t);
    case M_SSMKF_S: return (long)sizeof(ssmkf_s_state_t);
    case M_SWRKF: return (long)sizeof(swrkf_state_t);
    case M_ASTF: return (long)sizeof(astf_state_t);
    case M_RSTKF: return (long)sizeof(rstkf_state_t);
    default: return -1;
    }
}

/* Full trajectory: xs [T,4], Ps [T,16], diag [T,FILT_NDIAG] (may be NULL) */
int policykf_h_run(int method, const double *par, int npar, const double *model, const double *z,
               int T, double *xs, double *Ps, double *diag, const double *bank, int nbank)
{
    filt_t f;
    real_t zz[2];
    int t, rc;
    rc = filt_setup(&f, method, par, npar, model, bank, nbank);
    if (rc != 0) {
        filt_free(&f);
        return rc;
    }
    rc = filt_init(&f);
    if (rc != 0) {
        filt_free(&f);
        return -100 + rc;
    }
    for (t = 0; t < T; t++) {
        zz[0] = (real_t)z[2 * t];
        zz[1] = (real_t)z[2 * t + 1];
        filt_step(&f, zz);
        filt_get(&f, xs + 4 * t, Ps + 16 * t);
        if (diag != 0)
            filt_diag(&f, diag + FILT_NDIAG * t);
    }
    filt_free(&f);
    return 0;
}

/* Single-step teacher forcing: run one step from given (x_in, P_in) as previous posterior (for methods whose full state is (x, P)) */
int policykf_h_step_from(int method, const double *par, int npar, const double *model,
                     const double *x_in, const double *P_in, const double *z, double *x_out,
                     double *P_out, double *diag)
{
    filt_t f;
    real_t zz[2];
    int rc;
    if (method == M_GPB || method == M_SWRKF)
        return -10;
    rc = filt_setup(&f, method, par, npar, model, 0, 0);
    if (rc == 0)
        rc = filt_init(&f);
    if (rc != 0) {
        filt_free(&f);
        return rc;
    }
    filt_set_xP(&f, x_in, P_in);
    zz[0] = (real_t)z[0];
    zz[1] = (real_t)z[1];
    filt_step(&f, zz);
    filt_get(&f, x_out, P_out);
    if (diag != 0)
        filt_diag(&f, diag);
    filt_free(&f);
    return 0;
}

/* GPB label bank: out is S x 13 doubles (sq[4], sr[4], lp[4], lw0); returns S */
int policykf_h_gpb_bank(int Kp, int Kk, double *out)
{
    int S = gpb_num_labels(Kp, Kk), s, k;
    gpb_label_t *b = (gpb_label_t *)malloc((size_t)S * sizeof(gpb_label_t));
    if (b == 0 || gpb_bank_build(Kp, Kk, b) != S) {
        free(b);
        return -1;
    }
    for (s = 0; s < S; s++) {
        for (k = 0; k < GPB_K; k++) {
            out[13 * s + k] = (double)b[s].sq[k];
            out[13 * s + 4 + k] = (double)b[s].sr[k];
            out[13 * s + 8 + k] = (double)b[s].lp[k];
        }
        out[13 * s + 12] = (double)b[s].lw0;
    }
    free(b);
    return S;
}

/* Instrumented build: MAC counter accessors */
unsigned long long policykf_h_macs(void)
{
#ifdef POLICYKF_MAC_COUNT
    return policykf_mac_counter;
#else
    return 0;
#endif
}

void policykf_h_macs_reset(void)
{
#ifdef POLICYKF_MAC_COUNT
    policykf_mac_counter = 0;
#endif
}

/* ======================= PolicyKF (C2) ======================= */

/* Weight blob info: info[0..7] = hidden, layers, resln, param count, sizeof(net_t), sizeof(real_t),
 * work bytes, state bytes; returns 0 on success */
int policykf_h_policykf_info(const unsigned char *blob, long nblob, long *info)
{
    filt_t f;
    int rc = filt_setup_policykf(&f, (const double[FILT_MODEL_LEN]){0}, blob, (size_t)nblob);
    if (rc == 0) {
        info[0] = f.net.hidden;
        info[1] = f.net.layers;
        info[2] = f.net.resln;
        info[3] = (long)f.wbuf_count;
        info[4] = (long)sizeof(net_t);
        info[5] = (long)sizeof(real_t);
        info[6] = (long)f.work_bytes;
        info[7] = (long)sizeof(policykf_state_t);
    }
    filt_free(&f);
    return rc;
}

/*
 * PolicyKF full trajectory. When push_k >= 0, applies the E8 perturbation after step push_k
 * (position components of xhat+ += push_dx, P+ *= push_scale, recompute P_rep with current log_gamma)
 * and records the post-perturbation state as that step's output (matching E8 convention).
 * Outputs: xs [T,4], Ps [T,16] (P+), Preps [T,16], outs [T,12] = [b(2), lam(2), alpha(2), s(2),
 * log_gamma(2), log_s(2)], feats [T,23], and hs [T,L*H] (optional, may be NULL).
 */
int policykf_h_policykf_run(const unsigned char *blob, long nblob, const double *model, const double *z,
                    int T, int push_k, const double *push_dx, double push_scale, double *xs,
                    double *Ps, double *Preps, double *outs, double *feats, double *hs,
                    int legacy_p_ref)
{
    filt_t f;
    policykf_state_t *st;
    real_t zz[2];
    int t, i, j, nh, rc;
    rc = filt_setup_policykf(&f, model, blob, (size_t)nblob);
    f.cfg.policykf.legacy_p_ref = legacy_p_ref;
    if (rc == 0)
        rc = filt_init(&f);
    if (rc != 0) {
        filt_free(&f);
        return rc;
    }
    st = &f.st.policykf;
    nh = f.net.layers * f.net.hidden;
    for (t = 0; t < T; t++) {
        zz[0] = (real_t)z[2 * t];
        zz[1] = (real_t)z[2 * t + 1];
        policykf_step(st, zz, f.work);
        if (t == push_k) {
            st->x[0] += (real_t)push_dx[0];
            st->x[1] += (real_t)push_dx[1];
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    st->P[i][j] *= (real_t)push_scale;
            policykf_report_cov(st);
        }
        for (i = 0; i < 4; i++) {
            xs[4 * t + i] = (double)st->x[i];
            for (j = 0; j < 4; j++) {
                Ps[16 * t + 4 * i + j] = (double)st->P[i][j];
                Preps[16 * t + 4 * i + j] = (double)st->P_rep[i][j];
            }
        }
        for (i = 0; i < 2; i++) {
            outs[12 * t + i] = (double)st->b[i];
            outs[12 * t + 2 + i] = (double)st->lam[i];
            outs[12 * t + 4 + i] = (double)st->alpha[i];
            outs[12 * t + 6 + i] = (double)st->s[i];
            outs[12 * t + 8 + i] = (double)st->log_gamma[i];
            outs[12 * t + 10 + i] = (double)st->log_s[i];
        }
        if (feats != 0) {
            const real_t *fe = policykf_last_features(f.work);
            for (i = 0; i < POLICYKF_DFEAT; i++)
                feats[POLICYKF_DFEAT * t + i] = (double)fe[i];
        }
        if (hs != 0)
            for (i = 0; i < nh; i++)
                hs[(long)nh * t + i] = (double)st->h[i];
    }
    filt_free(&f);
    return 0;
}

int policykf_h_policykf_run_guard(const unsigned char *blob, long nblob, const double *model, const double *z,
                    int T, int push_k, const double *push_dx, double push_scale, double *xs,
                    double *Ps, double *Preps, double *outs, double *feats, double *hs,
                    int legacy_p_ref, double cap)
{
    filt_t f;
    policykf_state_t *st;
    real_t zz[2];
    int t, i, j, nh, rc;
    rc = filt_setup_policykf(&f, model, blob, (size_t)nblob);
    f.cfg.policykf.legacy_p_ref = legacy_p_ref;
    if (rc == 0)
        rc = filt_init(&f);
    if (rc != 0) {
        filt_free(&f);
        return rc;
    }
    st = &f.st.policykf;
    nh = f.net.layers * f.net.hidden;
    for (t = 0; t < T; t++) {
        zz[0] = (real_t)z[2 * t];
        zz[1] = (real_t)z[2 * t + 1];
        rc = policykf_step_guard(st, zz, f.work, (real_t)cap);
        if (rc != 0) {
            filt_free(&f);
            return rc;
        }
        if (t == push_k) {
            st->x[0] += (real_t)push_dx[0];
            st->x[1] += (real_t)push_dx[1];
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    st->P[i][j] *= (real_t)push_scale;
            policykf_report_cov(st);
        }
        for (i = 0; i < 4; i++) {
            xs[4 * t + i] = (double)st->x[i];
            for (j = 0; j < 4; j++) {
                Ps[16 * t + 4 * i + j] = (double)st->P[i][j];
                Preps[16 * t + 4 * i + j] = (double)st->P_rep[i][j];
            }
        }
        for (i = 0; i < 2; i++) {
            outs[12 * t + i] = (double)st->b[i];
            outs[12 * t + 2 + i] = (double)st->lam[i];
            outs[12 * t + 4 + i] = (double)st->alpha[i];
            outs[12 * t + 6 + i] = (double)st->s[i];
            outs[12 * t + 8 + i] = (double)st->log_gamma[i];
            outs[12 * t + 10 + i] = (double)st->log_s[i];
        }
        if (feats != 0) {
            const real_t *fe = policykf_last_features(f.work);
            for (i = 0; i < POLICYKF_DFEAT; i++)
                feats[POLICYKF_DFEAT * t + i] = (double)fe[i];
        }
        if (hs != 0)
            for (i = 0; i < nh; i++)
                hs[(long)nh * t + i] = (double)st->h[i];
    }
    filt_free(&f);
    return 0;
}

/*
 * Single-step network evaluation (teacher forcing): calls policykf_net_forward independently on
 * each (feat_t, h_in_t) without running the filter. Outputs outs [T,10] = [log_lam(2), log_alpha(2)
 * (before alpha >= 1 clamping), db_unit(2), log_s(2), log_gamma(2)] and h_out [T,L*H].
 * Inputs are double and cast to net_t (lossless for FP32 features and states).
 */
int policykf_h_net_eval(const unsigned char *blob, long nblob, const double *feats, const double *h_in,
                    int T, double *outs, double *h_out)
{
    filt_t f;
    policykf_work_t *w;
    policykf_net_out_t o;
    static net_t h[POLICYKF_STATE_MAX];
    net_t fe[POLICYKF_DFEAT];
    int t, i, nh, rc;
    rc = filt_setup_policykf(&f, (const double[FILT_MODEL_LEN]){0}, blob, (size_t)nblob);
    if (rc != 0) {
        filt_free(&f);
        return rc;
    }
    w = (policykf_work_t *)f.work;
    nh = f.net.layers * f.net.hidden;
    for (t = 0; t < T; t++) {
        for (i = 0; i < POLICYKF_DFEAT; i++)
            fe[i] = (net_t)feats[(long)POLICYKF_DFEAT * t + i];
        for (i = 0; i < nh; i++)
            h[i] = (net_t)h_in[(long)nh * t + i];
        policykf_net_forward(&f.net, fe, h, &o, &w->net);
        for (i = 0; i < 2; i++) {
            outs[10 * t + i] = (double)o.log_lam[i];
            outs[10 * t + 2 + i] = (double)o.log_alpha[i];
            outs[10 * t + 4 + i] = (double)o.db_unit[i];
            outs[10 * t + 6 + i] = (double)o.log_s[i];
            outs[10 * t + 8 + i] = (double)o.log_gamma[i];
        }
        for (i = 0; i < nh; i++)
            h_out[(long)nh * t + i] = (double)h[i];
    }
    filt_free(&f);
    return 0;
}
