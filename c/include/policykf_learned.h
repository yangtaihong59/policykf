/*
 * policykf_learned.h -- Learned robust KF (PolicyKF) step: features -> network -> 3 interventions -> update -> reported covariance
 *
 * Reference: policykf/core/step.py and policykf/core/features.py
 * (whiten, evidence_update, features), core/kf_primitives.py (kfpredict, kfupdate).
 * E11 final config: evidence features enabled, dz_compensated, alpha_floor_one, bias_clip 50*sigma_R, fixed_p_reference.
 *
 * Step k (matching policykf.core.step order):
 *   s = exp(log s); x- = F x, P- = F P F^T + s_Q*Q0
 *   nu = z - H x-, S = H P- H^T + s_R*R0; dz = nu - (z_{k-1} - H xhat+_{k-1}) (0 on first step)
 *   nu_w = L^-1 nu (L = chol(S)), d = nu_w^T nu_w; evidence stats updated first with d
 *   features = [asinh(nu_w), log1p(d), log(diag(S)/diag(R0)), log(diag(P-)/p_ref), prev_out, dz/sigma_R, 4-D evidence]
 *   network (net_t) -> log_lam, log_alpha (>= 0), db_unit, log_s_tilde, log_gamma
 *   log_s <- log_s + (log_s_tilde - log_s)/20; b <- clip(b + db_unit*sigma_R, +-50*sigma_R)
 *   P_infl = A^{1/2} P- A^{1/2} (A = diag(alpha[block])); R_eff = s_R*R0 / sqrt(lam lam^T); z_eff = z - b
 *   K = P_infl H^T S_k^-1 (S_k = H P_infl H^T + R_eff, Cholesky solve), xhat+ = x- + K(z_eff - H x-)
 *   P+ = sym(P_infl - K S_k K^T), clip negative diagonals to 0; P_rep = Gamma^{1/2} P+ Gamma^{1/2} (Gamma = diag(gamma[block]), not fed back)
 */
#ifndef POLICYKF_LEARNED_H
#define POLICYKF_LEARNED_H

#include <stddef.h>
#include "policykf_model.h"
#include "policykf_net.h"

#ifndef POLICYKF_STATE_MAX
#define POLICYKF_STATE_MAX (POLICYKF_HIDDEN_MAX * POLICYKF_LAYERS_MAX)   /* Max recurrent state length L*H */
#endif

typedef struct {
    cv_model_t m;               /* Nominal F, H, Q0, R0, P0, initial estimate */
    const policykf_net_t *net;  /* Network (weights and flags); must remain valid during filtering */
    int legacy_p_ref;           /* 0 (default): scale by R0; 1: reproduce fixed training reference */
} policykf_cfg_t;

typedef struct {
    const policykf_cfg_t *cfg;
    real_t x[4];                /* Posterior xhat+ */
    real_t P[4][4];             /* Posterior P+ (used in recursion) */
    real_t P_rep[4][4];         /* Reported covariance */
    real_t p_ref_eff[4];        /* Initialized once; no extra per-step computation */
    real_t b[2];                /* Bias estimate (m) */
    real_t log_s[2];            /* EMA-smoothed [log s_Q, log s_R] */
    real_t prev_out[POLICYKF_NOUT]; /* Previous step [log_lam, log_alpha, b/sigma_R, log_s] */
    real_t z_prev[2];
    int has_prev;               /* Whether a previous measurement exists */
    real_t ev[4];               /* Evidence statistics [m50, m200, rate, c] */
    net_hidden_t h[POLICYKF_STATE_MAX];    /* GRU recurrent state [h_1, ..., h_L] */
    /* Per-step outputs */
    real_t lam[2], alpha[2], s[2], log_gamma[2];
    long k;
} policykf_state_t;

typedef struct {
    real_t xk1k[4], Pk1k[4][4], FP[4][4], Q_used[4][4];
    real_t Hx[2], nu[2], HP[2][4], S[2][2], dz[2], nu_w[2];
    real_t feat64[POLICYKF_DFEAT];
    net_t feat[POLICYKF_DFEAT];
    policykf_net_out_t out;
    real_t P_infl[4][4], R_eff[2][2], z_eff[2];
    real_t PHt[4][2], Sk[2][2], X[2][4], K[4][2], KS[4][2], KSK[4][4], innov[2], Kinn[4];
    policykf_net_work_t net;
} policykf_work_t;

size_t policykf_work_bytes(const policykf_cfg_t *cfg);
int    policykf_init(const policykf_cfg_t *cfg, policykf_state_t *st, void *work);
int    policykf_step(policykf_state_t *st, const real_t z[2], void *work);

/* Inference guard: cap=0 reproduces policykf_step bit-for-bit; positive finite cap enables guard (100 recommended).
 * Supports only H=[I2 0], diagonal R0, and x/y-decoupled model & prior; invalid arguments return ECONFIG without modifying state.
 * Does not alter cfg, state, work layout, or weight blob; effective log_lam is fed back and may go below the network lower bound.
 */
int    policykf_step_guard(policykf_state_t *st, const real_t z[2], void *work, real_t cap);

/* Recompute st->P_rep from st->P and st->log_gamma (used after external modification of P, e.g. E8 perturbation) */
void   policykf_report_cov(policykf_state_t *st);

/* Features used by the current step (for debugging and parity checks; read after policykf_step) */
const real_t *policykf_last_features(const void *work);

#endif /* POLICYKF_LEARNED_H */
