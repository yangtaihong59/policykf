/*
 * policykf_learned.c -- PolicyKF single step
 *
 * Section-by-section match to policykf/core/step.py, policykf/core/features.py (whiten /
 * evidence_update / features), core/kf_primitives.py (kfpredict / kfupdate: KSK^T form,
 * symmetrize, pconstrain(Pmin=0, Pmax=inf)), and filter.report_cov. KF side computes in real_t;
 * features are cast to net_t for the network and outputs cast back to real_t.
 * Both 2x2 Cholesky factorizations follow LAPACK order: L10 = a10*(1/L00), back-sub divides by diag.
 */
#include "policykf_learned.h"
#include "policykf_kf.h"
#include "policykf_mat.h"

#define EMA_TAU ((real_t)20)            /* EMA time constant for s */
#define EV_TAU50 ((real_t)50)
#define EV_TAU200 ((real_t)200)
#define EV_RATE_TAU ((real_t)100)

static const int ALPHA_BLOCK[4] = {0, 0, 1, 1};     /* State index -> alpha block (position, velocity) */

size_t policykf_work_bytes(const policykf_cfg_t *cfg)
{
    (void)cfg;
    return sizeof(policykf_work_t);
}

const real_t *policykf_last_features(const void *work)
{
    return ((const policykf_work_t *)work)->feat64;
}

int policykf_init(const policykf_cfg_t *cfg, policykf_state_t *st, void *work)
{
    const policykf_net_t *net = cfg->net;
    int i, j;
    real_t scale = 1;
    (void)work;
    if (net == 0 || net->layers * net->hidden > POLICYKF_STATE_MAX || net->evidence != 1)
        return POLICYKF_ECONFIG;
    if (cfg->legacy_p_ref != 0 && cfg->legacy_p_ref != 1)
        return POLICYKF_ECONFIG;
    if (!cfg->legacy_p_ref) {
        real_t r = cfg->m.R[0][0];
        if (!isfinite(r) || r <= 0 || cfg->m.R[1][1] != r ||
            cfg->m.R[0][1] != 0 || cfg->m.R[1][0] != 0 ||
            !isfinite(net->r_train) || net->r_train <= 0)
            return POLICYKF_ECONFIG; /* Scaled p_ref requires positive isotropic R0 */
        scale = r / net->r_train;
    }
    for (i = 0; i < 4; i++) {
        st->p_ref_eff[i] = net->p_ref[i] * scale;
        if (!isfinite(st->p_ref_eff[i]) || st->p_ref_eff[i] <= 0)
            return POLICYKF_ECONFIG;
    }
    st->cfg = cfg;
    for (i = 0; i < 4; i++) {
        st->x[i] = cfg->m.x0[i];
        for (j = 0; j < 4; j++) {
            st->P[i][j] = cfg->m.P0[i][j];
            st->P_rep[i][j] = cfg->m.P0[i][j];
        }
    }
    /* b = 0, log_s = 0, prev_out = 0, h = 0; nominal initial evidence [nz, nz, 0.01, 0] */
    for (i = 0; i < 2; i++) {
        st->b[i] = 0;
        st->log_s[i] = 0;
        st->z_prev[i] = 0;
        st->lam[i] = 1;
        st->alpha[i] = 1;
        st->s[i] = 1;
        st->log_gamma[i] = 0;
    }
    for (i = 0; i < POLICYKF_NOUT; i++)
        st->prev_out[i] = 0;
    for (i = 0; i < net->layers * net->hidden; i++)
        st->h[i] = 0;
    st->ev[0] = 2;
    st->ev[1] = 2;
    st->ev[2] = (real_t)0.01;
    st->ev[3] = 0;
    st->has_prev = 0;
    st->k = 0;
    return POLICYKF_OK;
}

void policykf_report_cov(policykf_state_t *st)
{
    real_t sg[4];
    int i, j;
    /* P_rep = Gamma^{1/2} P+ Gamma^{1/2}, Gamma = diag(gamma[block]) */
    for (i = 0; i < 4; i++)
        sg[i] = real_exp((real_t)0.5 * st->log_gamma[ALPHA_BLOCK[i]]);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            st->P_rep[i][j] = st->P[i][j] * sg[i] * sg[j];
}

/* Cholesky factor of a 2x2 SPD matrix (symmetrized first): outputs L00, L10, L11 */
static void chol22(const real_t A[2][2], real_t *L00, real_t *L10, real_t *L11)
{
    real_t a10 = (real_t)0.5 * (A[1][0] + A[0][1]);
    *L00 = real_sqrt(A[0][0]);
    *L10 = a10 * ((real_t)1 / *L00);
    *L11 = real_sqrt(A[1][1] - *L10 * *L10);
    POLICYKF_MAC(1);
}

/* ---- Features (features.features; evidence stats already updated with current d) ---- */
static void policykf_features(const policykf_state_t *st, const policykf_net_t *net, policykf_work_t *w,
                          real_t d, const real_t sig_r[2])
{
    const cv_model_t *m = &st->cfg->m;
    real_t *f = w->feat64;
    int i;
    /* asinh(nu_w), log1p(d) */
    f[0] = real_asinh(w->nu_w[0]);
    f[1] = real_asinh(w->nu_w[1]);
    f[2] = real_log1p(d);
    /* log(diag S / diag R0) */
    f[3] = real_log(w->S[0][0] / m->R[0][0]);
    f[4] = real_log(w->S[1][1] / m->R[1][1]);
    /* log(diag P- / p_ref_eff) (mode selected at init) */
    for (i = 0; i < 4; i++)
        f[5 + i] = real_log(w->Pk1k[i][i] / st->p_ref_eff[i]);
    /* Previous outputs [log_lam, log_alpha, b/sigma_R, log_s] */
    for (i = 0; i < POLICYKF_NOUT; i++)
        f[9 + i] = st->prev_out[i];
    /* dz / sigma_R */
    f[17] = w->dz[0] / sig_r[0];
    f[18] = w->dz[1] / sig_r[1];
    /* Evidence: [log1p(m50), log1p(m200), rate, log1p(c) / log1p(400)] */
    f[19] = real_log1p(st->ev[0]);
    f[20] = real_log1p(st->ev[1]);
    f[21] = st->ev[2];
    f[22] = real_log1p(st->ev[3]) / net->ev_log1p_tref;
}

static int policykf_step_impl(policykf_state_t *st, const real_t z[2], void *work, real_t cap)
{
    const policykf_cfg_t *c = st->cfg;
    const cv_model_t *m = &c->m;
    const policykf_net_t *net = c->net;
    policykf_work_t *w = (policykf_work_t *)work;
    real_t sig_r[2], sQ, sR, L00, L10, L11, d, sa[4], isl[2], sRn, log_lam[2], log_alpha[2];
    int i, j, exceed;

    for (i = 0; i < 2; i++)
        sig_r[i] = real_sqrt(m->R[i][i]);                  /* sigma_R = sqrt(diag R0) */

    /* ---- Time update: x- = F x, P- = F P F^T + s_Q*Q0 ---- */
    sQ = real_exp(st->log_s[0]);
    sR = real_exp(st->log_s[1]);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->Q_used[i][j] = sQ * m->Q[i][j];
    kf_time_update(w->xk1k, w->Pk1k, st->x, st->P, m->F, w->Q_used, w->FP);

    /* ---- Innovation nu = z - H x-, S = H P- H^T + s_R*R0 (uninflated P-) ---- */
    mat_vec_24(w->Hx, m->H, w->xk1k);
    for (i = 0; i < 2; i++)
        w->nu[i] = z[i] - w->Hx[i];
    mat_mul_24_44(w->HP, m->H, w->Pk1k);
    mat_mul_24_24t(w->S, w->HP, m->H);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            w->S[i][j] += sR * m->R[i][j];

    /* ---- dz: compensated nu_k - (z_{k-1} - H xhat+_{k-1}), or raw z_k - z_{k-1}; 0 on first step ---- */
    if (!st->has_prev) {
        w->dz[0] = w->dz[1] = 0;
    } else if (net->dz_compensated) {
        real_t Hxp[2];
        mat_vec_24(Hxp, m->H, st->x);
        for (i = 0; i < 2; i++)
            w->dz[i] = w->nu[i] - (st->z_prev[i] - Hxp[i]);
    } else {
        for (i = 0; i < 2; i++)
            w->dz[i] = z[i] - st->z_prev[i];
    }

    /* ---- Whitening: L = chol(S), nu_w = L^-1 nu, d = nu_w^T nu_w ---- */
    chol22(w->S, &L00, &L10, &L11);
    w->nu_w[0] = w->nu[0] / L00;
    w->nu_w[1] = (w->nu[1] - w->nu_w[0] * L10) / L11;
    d = w->nu_w[0] * w->nu_w[0] + w->nu_w[1] * w->nu_w[1];
    POLICYKF_MAC(3);

    /* ---- Evidence statistics: update first with current d ---- */
    exceed = d > net->ev_threshold;
    st->ev[0] = st->ev[0] + (d - st->ev[0]) / EV_TAU50;
    st->ev[1] = st->ev[1] + (d - st->ev[1]) / EV_TAU200;
    st->ev[2] = st->ev[2] + ((exceed ? (real_t)1 : (real_t)0) - st->ev[2]) / EV_RATE_TAU;
    st->ev[3] = exceed ? (real_t)0 : st->ev[3] + 1;

    /* ---- Features -> network (net_t) ---- */
    policykf_features(st, net, w, d, sig_r);
    for (i = 0; i < POLICYKF_DFEAT; i++)
        w->feat[i] = (net_t)w->feat64[i];
    policykf_net_forward(net, w->feat, st->h, &w->out, &w->net);

    /* ---- Actions: log_lam, log_alpha (>= 0 if alpha_floor_one), log_s EMA, bias integration & clip ---- */
    for (i = 0; i < 2; i++) {
        log_lam[i] = (real_t)w->out.log_lam[i];
        log_alpha[i] = (real_t)w->out.log_alpha[i];
        if (net->alpha_floor_one && log_alpha[i] < 0)
            log_alpha[i] = 0;
        st->log_s[i] = st->log_s[i] + ((real_t)w->out.log_s[i] - st->log_s[i]) / EMA_TAU;
        st->b[i] = st->b[i] + (real_t)w->out.db_unit[i] * sig_r[i];
        if (net->bias_clip > 0) {
            real_t bound = net->bias_clip * sig_r[i];
            if (st->b[i] < -bound)
                st->b[i] = -bound;
            if (st->b[i] > bound)
                st->b[i] = bound;
        }
    }

    /* ---- Intervention 1: P_infl = A^{1/2} P- A^{1/2}, A = diag(alpha[block]) ---- */
    for (i = 0; i < 4; i++)
        sa[i] = real_exp((real_t)0.5 * log_alpha[ALPHA_BLOCK[i]]);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            w->P_infl[i][j] = w->Pk1k[i][j] * sa[i] * sa[j];

    /* ---- Intervention 2: R_eff = D^{-1/2}(s_R*R0)D^{-1/2}, D = diag(lam) (using post-EMA s_R) ---- */
    for (i = 0; i < 2; i++)
        isl[i] = real_exp(-(real_t)0.5 * log_lam[i]);
    sRn = real_exp(st->log_s[1]);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            w->R_eff[i][j] = sRn * m->R[i][j] * isl[i] * isl[j];

    /* ---- Intervention 3: bias compensation z_eff = z - b ---- */
    for (i = 0; i < 2; i++)
        w->z_eff[i] = z[i] - st->b[i];

    /* ---- Per-channel influence cap: recompute log_lam only when modified, preserving LSBs otherwise ---- */
    if (cap > 0) {
        real_t c2 = cap * cap;
        for (i = 0; i < 2; i++) {
            real_t a = w->P_infl[i][i];
            real_t rr = sRn * m->R[i][i];
            real_t u = w->z_eff[i] - w->xk1k[i];
            real_t u2 = u * u;
            if (u2 / (a + rr) > c2) {
                real_t target = u2 / c2 - a;
                if (target > w->R_eff[i][i]) {
                    w->R_eff[i][i] += target - w->R_eff[i][i];
                    log_lam[i] = real_log(rr / target);
                }
            }
        }
    }

    /* ---- Measurement update (kf_primitives kfupdate): S_k = H P_infl H^T + R_eff, K = (S_k^-1 (P_infl H^T)^T)^T ---- */
    mat_mul_44_24t(w->PHt, w->P_infl, m->H);
    mat_mul_24_42(w->Sk, m->H, w->PHt);
    for (i = 0; i < 2; i++)
        for (j = 0; j < 2; j++)
            w->Sk[i][j] += w->R_eff[i][j];
    chol22(w->Sk, &L00, &L10, &L11);
    for (j = 0; j < 4; j++) {
        /* Solve L y = col j of (P H^T)^T, then L^T x = y */
        real_t y0 = w->PHt[j][0] / L00;
        real_t y1 = (w->PHt[j][1] - y0 * L10) / L11;
        real_t x1 = y1 / L11;
        real_t x0 = (y0 - x1 * L10) / L00;
        w->X[0][j] = x0;
        w->X[1][j] = x1;
    }
    POLICYKF_MAC(8);
    for (i = 0; i < 4; i++) {
        w->K[i][0] = w->X[0][i];
        w->K[i][1] = w->X[1][i];
    }
    /* x̂⁺ = x⁻ + K (z_eff − H x⁻) */
    mat_vec_24(w->Hx, m->H, w->xk1k);
    for (i = 0; i < 2; i++)
        w->innov[i] = w->z_eff[i] - w->Hx[i];
    mat_vec_42(w->Kinn, w->K, w->innov);
    for (i = 0; i < 4; i++)
        st->x[i] = w->xk1k[i] + w->Kinn[i];
    /* P+ = P_infl - K S_k K^T, symmetrized, negative diagonals clipped to 0 (pconstrain, Pmin=0, Pmax=inf) */
    mat_mul_42_22(w->KS, w->K, w->Sk);
    mat_mul_42_42t(w->KSK, w->KS, w->K);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            st->P[i][j] = w->P_infl[i][j] - w->KSK[i][j];
    for (i = 0; i < 4; i++)
        for (j = i + 1; j < 4; j++) {
            real_t a = (real_t)0.5 * (st->P[i][j] + st->P[j][i]);
            st->P[i][j] = a;
            st->P[j][i] = a;
        }
    for (i = 0; i < 4; i++)
        if (st->P[i][i] < 0)
            st->P[i][i] = 0;

    /* ---- Feedback prev_out = [log_lam, log_alpha, b/sigma_R, log_s] and step outputs ---- */
    for (i = 0; i < 2; i++) {
        st->prev_out[i] = log_lam[i];
        st->prev_out[2 + i] = log_alpha[i];
        st->prev_out[4 + i] = st->b[i] / sig_r[i];
        st->prev_out[6 + i] = st->log_s[i];
        st->lam[i] = real_exp(log_lam[i]);
        st->alpha[i] = real_exp(log_alpha[i]);
        st->s[i] = real_exp(st->log_s[i]);
        st->log_gamma[i] = (real_t)w->out.log_gamma[i];
        st->z_prev[i] = z[i];
    }
    st->has_prev = 1;

    /* ---- Reported covariance (not fed back into recursion) ---- */
    policykf_report_cov(st);
    st->k++;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}

/* No extra config fields; existing callers, weight blobs, and RTOS fixed workspaces keep their layout. */
int policykf_step(policykf_state_t *st, const real_t z[2], void *work)
{
    return policykf_step_impl(st, z, work, (real_t)0);
}

int policykf_step_guard(policykf_state_t *st, const real_t z[2], void *work, real_t cap)
{
    const cv_model_t *m = &st->cfg->m;
    int i, j;
    if (cap == 0)
        return policykf_step(st, z, work);
    if (!isfinite(cap) || cap <= 0 || !isfinite(cap * cap) || cap * cap <= 0)
        return POLICYKF_ECONFIG;
    for (i = 0; i < 2; i++) {
        if (!isfinite(m->R[i][i]) || m->R[i][i] <= 0)
            return POLICYKF_ECONFIG;
        for (j = 0; j < 4; j++)
            if (m->H[i][j] != (i == j ? (real_t)1 : (real_t)0))
                return POLICYKF_ECONFIG;
        if (m->R[i][1 - i] != 0)
            return POLICYKF_ECONFIG;
    }
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            if ((i % 2) != (j % 2) &&
                (m->F[i][j] != 0 || m->Q[i][j] != 0 || st->P[i][j] != 0))
                return POLICYKF_ECONFIG;
    return policykf_step_impl(st, z, work, cap);
}
