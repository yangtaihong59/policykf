/*
 * policykf_net.h -- PolicyKF network: stacked GRU (optional pre-LN residual) + 4 control heads (lam/alpha/db/s) + calibration head
 *
 * Reference: policykf/core/net.py (PolicyKFNet.forward, eager inference path), final E11 ladder config:
 *   d_feat = 23 (19 base features + 4 evidence features), all 5 heads enabled (lam/alpha/db/s/cal),
 *   2-layer cal head (width 32), gru_layers = 1/2/4, gru_residual_ln flag, memory_encoder = gru.
 * Recurrence (layer l GRUCell, gate order r, z, n, matching PyTorch CPU GRUCell op order):
 *   r = sigma(W_hr h + b_hr + W_ir x + b_ir), z = sigma(W_hz h + b_hz + W_iz x + b_iz)
 *   n = tanh(W_in x + b_in + (W_hn h + b_hn)*r), h' = (h - n)*z + n
 *   Without residual: x_1 = feat, x_l = h'_{l-1}, heads read r = h'_L
 *   With pre-LN residual: o_1 = h'_1; x_l = LN_l(o_{l-1}), o_l = o_{l-1} + h'_l; heads read r = LN_out(o_L)
 * Outputs (all computed in net_t):
 *   log_lam = log(lam_min)*u(a_lam), log_alpha = log(alpha_max)*u(a_alpha), u(a) = -expm1(-a)*sigma(a - c) (a clamped to +-30)
 *   db/sigma_R = tanh(a_b), log_s = 3*tanh(a_s), log_gamma = 3*tanh(W2*SiLU(W1*[r, feat] + b1) + b2)
 *
 * Weights are exported from a checkpoint by tools/export_weights.py (little-endian FP32 binary
 * with header config and SHA-256); policykf_net_load converts them to net_t into a caller buffer.
 * Single-step inference performs no dynamic allocation.
 */
#ifndef POLICYKF_NET_H
#define POLICYKF_NET_H

#include <stddef.h>
#include "policykf_real.h"

#ifdef POLICYKF_NET_INT8
#include <stdint.h>
#if !defined(POLICYKF_NET_FLOAT) || defined(POLICYKF_DOT_PACK4) || defined(POLICYKF_DOT_CMSIS)
#error "int8 requires FP32 network interface and cannot be combined with floating-point dot acceleration"
#endif
typedef int16_t net_hidden_t;
#else
typedef net_t net_hidden_t;
#endif

#define POLICYKF_DFEAT       23     /* Feature dimension */
#define POLICYKF_NOUT         8     /* Feedback prev_out dimension [log_lam, log_alpha, b/sigma_R, log_s] */
#ifndef POLICYKF_HIDDEN_MAX
#define POLICYKF_HIDDEN_MAX 256     /* Maximum supported GRU hidden width (compile-time) */
#endif
#ifndef POLICYKF_LAYERS_MAX
#define POLICYKF_LAYERS_MAX   4     /* Maximum supported GRU layer count (compile-time) */
#endif
#define POLICYKF_CAL_HIDDEN  32     /* Calibration head hidden width */
#define POLICYKF_BLOB_VERSION_ERROR (-4) /* Legacy blob version must be re-exported; no silent fallback */
#define POLICYKF_BLOB_HEADER 320    /* Weight file header size in bytes */
#define POLICYKF_EV_T_REF   400.0   /* Fixed reference length for evidence count feature (features.py) */

typedef struct {
    const net_t *w_ih;          /* [3H x d_in], row blocks r, z, n */
    const net_t *w_hh;          /* [3H x H] */
    const net_t *b_ih;          /* [3H] */
    const net_t *b_hh;          /* [3H] */
} policykf_gru_t;

typedef struct {
    /* Architecture */
    int d_feat, hidden, layers, resln, cal_hidden;
    /* Output parameterization constants */
    double lam_min, alpha_max, shift_c;
    net_t log_lam_min, log_alpha_max, shift_cn;    /* Converted to net_t at load time to avoid double log per step */
    /* Checkpoint-coupled KF wiring flags */
    int alpha_floor_one;        /* Enforce log_alpha >= 0 */
    int dz_compensated;         /* Use compensated dz feature nu_k - r_{k-1} */
    int evidence;               /* Append 4-D evidence features (required to be 1 here) */
    real_t bias_clip;           /* Clip b to +-bias_clip*sigma_R; <= 0 disables clipping */
    real_t p_ref[4];            /* Checkpoint training reference */
    real_t r_train;             /* Nominal training measurement variance (blob v2) */
    real_t ev_threshold;        /* Evidence exceedance threshold chi^2_{2,0.99} */
    real_t ev_log1p_tref;       /* Denominator log1p(POLICYKF_EV_T_REF) for evidence count feature */
    /* Weights (pointers into caller buffer populated by policykf_net_load) */
    policykf_gru_t gru[POLICYKF_LAYERS_MAX];
    const net_t *ln_g[POLICYKF_LAYERS_MAX], *ln_b[POLICYKF_LAYERS_MAX];  /* Input LN for layer l (l >= 2) */
    const net_t *out_g, *out_b; /* Pre-head LN (when pre-LN residual is enabled) */
    const net_t *head_w[4];     /* lam, alpha, db, s: [2 x H] */
    const net_t *head_b[4];     /* [2] */
    const net_t *cal_w1, *cal_b1;   /* [32 x (H + 23)], [32] */
    const net_t *cal_w2, *cal_b2;   /* [2 x 32], [2] */
    /* Provenance */
    char name[65];
    char checkpoint_sha256[65];
    char state_dict_sha256[65];
} policykf_net_t;

/* Per-step network outputs */
typedef struct {
    net_t log_lam[2];
    net_t log_alpha[2];
    net_t db_unit[2];           /* db / sigma_R */
    net_t log_s[2];             /* Unsmoothed [log s_Q, log s_R] */
    net_t log_gamma[2];         /* Reported covariance calibration [position block, velocity block] */
} policykf_net_out_t;

/* Forward-pass scratch buffers */
typedef struct {
    net_t gi[3 * POLICYKF_HIDDEN_MAX], gh[3 * POLICYKF_HIDDEN_MAX];
    net_t hn[POLICYKF_LAYERS_MAX][POLICYKF_HIDDEN_MAX];     /* Updated hidden state per layer */
    net_t o[POLICYKF_HIDDEN_MAX];                       /* Residual sum o_l */
    net_t xin[POLICYKF_HIDDEN_MAX];                     /* Output of inter-layer LN */
    net_t r[POLICYKF_HIDDEN_MAX];                       /* Representation read by heads */
    net_t cal_in[POLICYKF_HIDDEN_MAX + POLICYKF_DFEAT];
    net_t cal_h[POLICYKF_CAL_HIDDEN];
    net_t a[10];                                    /* Pre-activations of the five heads */
} policykf_net_work_t;

/* Number of FP32 parameters in weight blob; returns 0 on invalid header */
size_t policykf_net_param_count(const unsigned char *blob, size_t nbytes);

/* Parse weight blob: write config to net, convert parameters to net_t into wbuf (at least
 * policykf_net_param_count elements), and point net's weight pointers into wbuf.
 * Returns 0 on success, negative on format or configuration error. */
int policykf_net_load(policykf_net_t *net, const unsigned char *blob, size_t nbytes, net_t *wbuf,
                  size_t wbuf_count);

/* Single-step forward pass: feat[23] -> out; h ([layers*hidden], recurrent state [h_1, ..., h_L]) updated in place */
void policykf_net_forward(const policykf_net_t *net, const net_t feat[POLICYKF_DFEAT], net_hidden_t *h,
                      policykf_net_out_t *out, policykf_net_work_t *w);

#endif /* POLICYKF_NET_H */
