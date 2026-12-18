/*
 * policykf_net.c -- PolicyKF network forward pass and weight blob parser
 *
 * Section-by-section match to policykf/core/net.py:
 *     gru_cell             <- torch.nn.GRUCell (op order of PyTorch CPU unfused GRUCell::operator())
 *     layer_norm           <- torch.nn.LayerNorm (eps 1e-5, affine)
 *     policykf_net_forward <- gru branch of PolicyKFNet.forward (single-layer / stacked / pre-LN residual)
 *     shifted_unit         <- net.shifted_unit
 * Matrix-vector products compute dot product then add bias; dot and LayerNorm summations use
 * 8-lane partial sums (dot, sum). PyTorch's addmm uses BLAS with a different summation order, so
 * differences are at the net_t rounding level. In FP32, sequential accumulation has ~2x PyTorch's
 * single-eval error, whereas 8-lane accumulation matches PyTorch (see README PolicyKF parity section).
 */
#include "policykf_net.h"
#include "policykf_mat.h"
#ifdef POLICYKF_NET_INT8
#include "policykf_net_int8.h"
#endif

#if defined(POLICYKF_DOT_CMSIS) && defined(POLICYKF_DOT_PACK4)
#error "Network dot-product implementations are mutually exclusive"
#endif
#if (defined(POLICYKF_DOT_CMSIS) || defined(POLICYKF_DOT_PACK4)) && !defined(POLICYKF_NET_FLOAT)
#error "Accelerated dot-product implementations require FP32 network"
#endif
#ifdef POLICYKF_DOT_CMSIS
#include "dsp/matrix_functions.h"
#endif
#ifdef POLICYKF_DOT_PACK4
#include <string.h>
/* Interleave groups of 4 output rows at load time (including host-exported Flash constants); tail rows keep row-major layout. */
static void pack4(net_t *w, int m, int n)
{
    net_t group[4 * (POLICYKF_HIDDEN_MAX + POLICYKF_DFEAT)];
    for (int i = 0; i <= m - 4; i += 4, w += 4 * n) {
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < 4; ++j)
                group[4 * k + j] = w[j * n + k];
        memcpy(w, group, 4 * n * sizeof(*w));
    }
}
#endif

/* Weight blob header field offsets (little-endian) */
#define OFF_VERSION   8
#define OFF_DFEAT    12
#define OFF_HIDDEN   16
#define OFF_LAYERS   20
#define OFF_RESLN    24
#define OFF_CALH     28
#define OFF_AFLOOR   32
#define OFF_DZCOMP   36
#define OFF_EVID     40
#define OFF_NPARAM   44
#define OFF_LAMMIN   48
#define OFF_ALPHAMAX 56
#define OFF_SHIFTC   64
#define OFF_BCLIP    72
#define OFF_EVTHR    80
#define OFF_PREF     88
#define OFF_NAME    120
#define OFF_CKSHA   184
#define OFF_SDSHA   248
#define OFF_RTRAIN  312

/* ============================ Weight blob ============================ */
/* Little-endian file format: integers assembled byte-wise; floats copied via union (requires little-endian host, e.g., x86-64 or ARM Cortex-M) */

static unsigned long rd_u32(const unsigned char *p)
{
    return (unsigned long)p[0] | ((unsigned long)p[1] << 8) | ((unsigned long)p[2] << 16) |
           ((unsigned long)p[3] << 24);
}

static double rd_f64(const unsigned char *p)
{
    union { double d; unsigned char b[8]; } u;
    int i;
    for (i = 0; i < 8; i++)
        u.b[i] = p[i];
    return u.d;
}

static float rd_f32(const unsigned char *p)
{
    union { float f; unsigned char b[4]; } u;
    int i;
    for (i = 0; i < 4; i++)
        u.b[i] = p[i];
    return u.f;
}

static void rd_str(char *dst, const unsigned char *src, int n)
{
    int i;
    for (i = 0; i < n && src[i] != 0; i++)
        dst[i] = (char)src[i];
    dst[i] = 0;
}

/* Architecture -> parameter count (order matches policykf_net_load) */
static size_t expected_params(int d_feat, int H, int L, int resln, int C)
{
    size_t n = 0;
    int l;
    for (l = 0; l < L; l++)
        n += (size_t)3 * H * (l == 0 ? d_feat : H) + (size_t)3 * H * H + (size_t)6 * H;
    if (resln)
        n += (size_t)(L - 1) * 2 * H + (size_t)2 * H;
    n += (size_t)4 * (2 * H + 2);
    n += (size_t)C * (H + d_feat) + C + (size_t)2 * C + 2;
    return n;
}

static int valid_net_magic(const unsigned char *blob)
{
    int is_new = (blob[0] == 'P' && blob[1] == 'K' && blob[2] == 'F' && blob[3] == 'N' &&
                  blob[4] == 'E' && blob[5] == 'T' && blob[6] == '0' && blob[7] == '1');
    /* Legacy backward compatibility with pre-release LRKFNET1 blobs */
    int is_old = (blob[0] == 'L' && blob[1] == 'R' && blob[2] == 'K' && blob[3] == 'F' &&
                  blob[4] == 'N' && blob[5] == 'E' && blob[6] == 'T' && blob[7] == '1');
    return is_new || is_old;
}

size_t policykf_net_param_count(const unsigned char *blob, size_t nbytes)
{
    if (nbytes < POLICYKF_BLOB_HEADER)
        return 0;
    if (!valid_net_magic(blob))
        return 0;
    return (size_t)rd_u32(blob + OFF_NPARAM);
}

int policykf_net_load(policykf_net_t *net, const unsigned char *blob, size_t nbytes, net_t *wbuf,
                  size_t wbuf_count)
{
    size_t np = policykf_net_param_count(blob, nbytes), i, off;
    int H, L, l, k;
    const unsigned char *p;
    net_t *q;

    if (nbytes >= 12 && rd_u32(blob + OFF_VERSION) != 2)
        return POLICYKF_BLOB_VERSION_ERROR; /* Legacy blob missing training R0: must re-export */
    if (np == 0)
        return -1;
    net->d_feat = (int)rd_u32(blob + OFF_DFEAT);
    net->hidden = H = (int)rd_u32(blob + OFF_HIDDEN);
    net->layers = L = (int)rd_u32(blob + OFF_LAYERS);
    net->resln = (int)rd_u32(blob + OFF_RESLN);
    net->cal_hidden = (int)rd_u32(blob + OFF_CALH);
    net->alpha_floor_one = (int)rd_u32(blob + OFF_AFLOOR);
    net->dz_compensated = (int)rd_u32(blob + OFF_DZCOMP);
    net->evidence = (int)rd_u32(blob + OFF_EVID);
    net->lam_min = rd_f64(blob + OFF_LAMMIN);
    net->alpha_max = rd_f64(blob + OFF_ALPHAMAX);
    net->shift_c = rd_f64(blob + OFF_SHIFTC);
    net->log_lam_min = (net_t)log(net->lam_min);
    net->log_alpha_max = (net_t)log(net->alpha_max);
    net->shift_cn = (net_t)net->shift_c;
    /* Convert KF-side constants to real_t at load time (same values as per-step cast) to avoid double ops per step */
    net->bias_clip = (real_t)rd_f64(blob + OFF_BCLIP);
    net->ev_threshold = (real_t)rd_f64(blob + OFF_EVTHR);
    net->ev_log1p_tref = (real_t)log1p(POLICYKF_EV_T_REF);
    for (k = 0; k < 4; k++)
        net->p_ref[k] = (real_t)rd_f64(blob + OFF_PREF + 8 * k);
    net->r_train = (real_t)rd_f64(blob + OFF_RTRAIN);
    if (!isfinite(net->r_train) || net->r_train <= 0)
        return -2;
    for (k = 0; k < 4; k++)
        if (!isfinite(net->p_ref[k]) || net->p_ref[k] <= 0)
            return -2;
    rd_str(net->name, blob + OFF_NAME, 64);
    rd_str(net->checkpoint_sha256, blob + OFF_CKSHA, 64);
    rd_str(net->state_dict_sha256, blob + OFF_SDSHA, 64);

    /* Only supports finalized architecture: 23-D features (with evidence), GRU memory, cal width 32 */
    if (net->d_feat != POLICYKF_DFEAT || net->evidence != 1 || net->cal_hidden != POLICYKF_CAL_HIDDEN ||
        H < 1 || H > POLICYKF_HIDDEN_MAX || L < 1 || L > POLICYKF_LAYERS_MAX || (net->resln && L < 2))
        return -2;
    if (np != expected_params(net->d_feat, H, L, net->resln, net->cal_hidden) ||
        nbytes < POLICYKF_BLOB_HEADER + 4 * np || wbuf_count < np)
        return -3;

    /* FP32 -> net_t */
    p = blob + POLICYKF_BLOB_HEADER;
    for (i = 0; i < np; i++)
        wbuf[i] = (net_t)rd_f32(p + 4 * i);

    /* Assign pointers in export order */
    off = 0;
    q = wbuf;
    for (l = 0; l < L; l++) {
        int d_in = (l == 0) ? net->d_feat : H;
#ifdef POLICYKF_DOT_PACK4
        pack4(wbuf + off, 3 * H, d_in);
        pack4(wbuf + off + 3 * H * d_in, 3 * H, H);
#endif
        net->gru[l].w_ih = q + off; off += (size_t)3 * H * d_in;
        net->gru[l].w_hh = q + off; off += (size_t)3 * H * H;
        net->gru[l].b_ih = q + off; off += (size_t)3 * H;
        net->gru[l].b_hh = q + off; off += (size_t)3 * H;
    }
    for (l = 0; l < POLICYKF_LAYERS_MAX; l++) {
        net->ln_g[l] = 0;
        net->ln_b[l] = 0;
    }
    net->out_g = net->out_b = 0;
    if (net->resln) {
        for (l = 1; l < L; l++) {
            net->ln_g[l] = q + off; off += (size_t)H;
            net->ln_b[l] = q + off; off += (size_t)H;
        }
        net->out_g = q + off; off += (size_t)H;
        net->out_b = q + off; off += (size_t)H;
    }
    for (k = 0; k < 4; k++) {
        net->head_w[k] = q + off; off += (size_t)2 * H;
        net->head_b[k] = q + off; off += 2;
    }
#ifdef POLICYKF_DOT_PACK4
    pack4(wbuf + off, POLICYKF_CAL_HIDDEN, H + net->d_feat);
#endif
    net->cal_w1 = q + off; off += (size_t)POLICYKF_CAL_HIDDEN * (H + net->d_feat);
    net->cal_b1 = q + off; off += POLICYKF_CAL_HIDDEN;
    net->cal_w2 = q + off; off += (size_t)2 * POLICYKF_CAL_HIDDEN;
    net->cal_b2 = q + off; off += 2;
#ifdef POLICYKF_NET_INT8
    /* All matrices point into caller-writable wbuf; biases and LayerNorm parameters remain FP32. */
#define PACK(ptr, rows, cols) if (quantize_matrix(wbuf + ((ptr) - wbuf), rows, cols)) return -3
    for (l = 0; l < L; ++l) {
        PACK(net->gru[l].w_ih, 3 * H, l ? H : net->d_feat);
        PACK(net->gru[l].w_hh, 3 * H, H);
    }
    for (k = 0; k < 4; ++k) {
        PACK(net->head_w[k], 2, H);
    }
    PACK(net->cal_w1, POLICYKF_CAL_HIDDEN, H + net->d_feat);
    PACK(net->cal_w2, 2, POLICYKF_CAL_HIDDEN);
#undef PACK
#endif
    return (off == np) ? 0 : -4;
}

/* ============================ Forward pass ============================ */

static net_t sigmoid(net_t x)
{
    return (net_t)1 / ((net_t)1 + net_exp(-x));
}

/*
 * Dot products and sums accumulate across POLICYKF_DOT_LANES partial lanes (term k goes to lane
 * k mod LANES), then reduce pairwise. In FP32 this lowers rounding error on long dot products
 * (H = 256, calibration head length 279) compared to sequential accumulation, matching BLAS SIMD
 * multi-lane accumulation with a fixed order independent of -ffast-math.
 */
#ifndef POLICYKF_DOT_LANES
#define POLICYKF_DOT_LANES 8
#endif
#if POLICYKF_DOT_LANES < 1 || (POLICYKF_DOT_LANES & (POLICYKF_DOT_LANES - 1)) != 0
#error "POLICYKF_DOT_LANES must be a power of 2"
#endif

/* Pairwise reduction of partial sums: s_j += s_{j+w}, w = LANES/2, ..., 1 */
static net_t lanes_reduce(net_t *s)
{
    int w, j;
    for (w = POLICYKF_DOT_LANES / 2; w >= 1; w /= 2)
        for (j = 0; j < w; j++)
            s[j] = s[j] + s[j + w];
    return s[0];
}

#if !defined(POLICYKF_DOT_CMSIS) && !defined(POLICYKF_NET_INT8)
static net_t dot(const net_t *a, const net_t *b, int n)
{
    net_t s[POLICYKF_DOT_LANES];
    int k, j;
    for (j = 0; j < POLICYKF_DOT_LANES; j++)
        s[j] = 0;
    for (k = 0; k + POLICYKF_DOT_LANES <= n; k += POLICYKF_DOT_LANES)
        for (j = 0; j < POLICYKF_DOT_LANES; j++)
            s[j] += a[k + j] * b[k + j];
    for (j = 0; k < n; k++, j++)
        s[j] += a[k] * b[k];
    return lanes_reduce(s);
}

#endif

static net_t sum(const net_t *a, int n)
{
    net_t s[POLICYKF_DOT_LANES];
    int k, j;
    for (j = 0; j < POLICYKF_DOT_LANES; j++)
        s[j] = 0;
    for (k = 0; k + POLICYKF_DOT_LANES <= n; k += POLICYKF_DOT_LANES)
        for (j = 0; j < POLICYKF_DOT_LANES; j++)
            s[j] += a[k + j];
    for (j = 0; k < n; k++, j++)
        s[j] += a[k];
    return lanes_reduce(s);
}

/* y = W*x + b, default row-major W [m x n] */
static void linear(net_t *y, const net_t *W, const net_t *b, const net_t *x, int m, int n)
{
#ifdef POLICYKF_NET_INT8
    linear_s16(y, W, b, x, m, n);
#elif defined(POLICYKF_DOT_CMSIS)
    /* CMSIS reads the matrix only, but arm_matrix_instance_f32.pData is non-const. */
    const arm_matrix_instance_f32 mat = {(uint16_t)m, (uint16_t)n, (float *)W};
    arm_mat_vec_mult_f32(&mat, x, y);
    for (int i = 0; i < m; ++i)
        y[i] += b[i];
#else
    int i = 0;
#ifdef POLICYKF_DOT_PACK4
    for (; i < (m & ~3); i += 4) {
        const net_t *p = W + (size_t)i * n;
        net_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int k = 0; k < n; ++k, p += 4) {
            a0 += p[0] * x[k];
            a1 += p[1] * x[k];
            a2 += p[2] * x[k];
            a3 += p[3] * x[k];
        }
        y[i] = a0 + b[i];
        y[i + 1] = a1 + b[i + 1];
        y[i + 2] = a2 + b[i + 2];
        y[i + 3] = a3 + b[i + 3];
    }
    i = m & ~3;
#endif
    for (; i < m; i++)
        y[i] = dot(W + (size_t)i * n, x, n) + b[i];
#endif
    POLICYKF_MAC(m * n);
}

/* GRUCell: h_new = GRU(x, h_old); gi and gh are 3H scratch buffers */
static void gru_cell(const policykf_gru_t *g, int d_in, int H, const net_t *x, const net_hidden_t *hidden,
                     net_t *h_new, net_t *gi, net_t *gh)
{
    int j;
#ifdef POLICYKF_NET_INT8
    float h_old[POLICYKF_HIDDEN_MAX];
    for (j = 0; j < H; ++j)
        h_old[j] = hidden[j] / 32767.f;
#else
    const net_t *h_old = hidden;
#endif
    /* gi = W_ih*x + b_ih, gh = W_hh*h + b_hh */
    linear(gi, g->w_ih, g->b_ih, x, 3 * H, d_in);
    linear(gh, g->w_hh, g->b_hh, h_old, 3 * H, H);
    for (j = 0; j < H; j++) {
        /* r = sigma(gh_r + gi_r), z = sigma(gh_z + gi_z), n = tanh(gi_n + gh_n*r), h' = (h - n)*z + n */
        net_t r = sigmoid(gh[j] + gi[j]);
        net_t z = sigmoid(gh[H + j] + gi[H + j]);
        net_t n = net_tanh(gi[2 * H + j] + gh[2 * H + j] * r);
        h_new[j] = (h_old[j] - n) * z + n;
#ifdef POLICYKF_NET_INT8
        if (isfinite(h_new[j]))
            h_new[j] = q15(32767.f * h_new[j]) / 32767.f;
#endif
    }
}

/* LayerNorm: y = (x - mean)/sqrt(var + 1e-5)*gamma + beta (biased variance) */
static void layer_norm(net_t *y, const net_t *x, const net_t *g, const net_t *b, int H)
{
    net_t mean, var, rstd;
    int j;
    mean = sum(x, H) / (net_t)H;
    for (j = 0; j < H; j++)                   /* Temporarily store (x - mean)^2 in y */
        y[j] = (x[j] - mean) * (x[j] - mean);
    var = sum(y, H) / (net_t)H;
    POLICYKF_MAC(H);                          /* Variance = length-H dot product (E11 closed form excludes LN) */
    rstd = (net_t)1 / net_sqrt(var + (net_t)1e-5);
    for (j = 0; j < H; j++)
        y[j] = (x[j] - mean) * rstd * g[j] + b[j];
}

/* u(a) = -expm1(-a)*sigma(a - c), clamping a to [-30, 30]; u(0) = 0 exact */
static net_t shifted_unit(net_t a, net_t c)
{
    if (a < (net_t)-30)
        a = (net_t)-30;
    if (a > (net_t)30)
        a = (net_t)30;
    return -net_expm1(-a) * sigmoid(a - c);
}

void policykf_net_forward(const policykf_net_t *net, const net_t feat[POLICYKF_DFEAT], net_hidden_t *h,
                      policykf_net_out_t *out, policykf_net_work_t *w)
{
    const int H = net->hidden, L = net->layers, D = net->d_feat, C = POLICYKF_CAL_HIDDEN;
    const net_t c = net->shift_cn;
    const net_t *top;
    int l, j, i;

    /* ---- Layer 1: h'_1 = GRU_1(feat, h_1) ---- */
    gru_cell(&net->gru[0], D, H, feat, h, w->hn[0], w->gi, w->gh);

    if (L == 1) {
        top = w->hn[0];
    } else if (net->resln) {
        /* ---- pre-LN residual: o_1 = h'_1; h'_l = GRU_l(LN_l(o_{l-1}), h_l), o_l = o_{l-1} + h'_l ---- */
        for (j = 0; j < H; j++)
            w->o[j] = w->hn[0][j];
        for (l = 1; l < L; l++) {
            layer_norm(w->xin, w->o, net->ln_g[l], net->ln_b[l], H);
            gru_cell(&net->gru[l], H, H, w->xin, h + (size_t)l * H, w->hn[l], w->gi, w->gh);
            for (j = 0; j < H; j++)
                w->o[j] = w->o[j] + w->hn[l][j];
        }
        /* Pre-head LN: r = LN_out(o_L) */
        layer_norm(w->r, w->o, net->out_g, net->out_b, H);
        top = w->r;
    } else {
        /* ---- Without residual: h'_l = GRU_l(h'_{l-1}, h_l) ---- */
        for (l = 1; l < L; l++)
            gru_cell(&net->gru[l], H, H, w->hn[l - 1], h + (size_t)l * H, w->hn[l], w->gi, w->gh);
        top = w->hn[L - 1];
    }

    /* ---- Pre-activations a = W*r + b for the four control heads (lam, alpha, db, s) ---- */
    for (i = 0; i < 4; i++)
        linear(w->a + 2 * i, net->head_w[i], net->head_b[i], top, 2, H);

    /* ---- Calibration head: a_cal = W2*SiLU(W1*[r, feat] + b1) + b2 ---- */
    for (j = 0; j < H; j++)
        w->cal_in[j] = top[j];
    for (j = 0; j < D; j++)
        w->cal_in[H + j] = feat[j];
    linear(w->cal_h, net->cal_w1, net->cal_b1, w->cal_in, C, H + D);
    for (j = 0; j < C; j++)
        w->cal_h[j] = w->cal_h[j] / ((net_t)1 + net_exp(-w->cal_h[j]));      /* SiLU */
    linear(w->a + 8, net->cal_w2, net->cal_b2, w->cal_h, 2, C);

    /* ---- Recurrent state [h'_1, ..., h'_L] ---- */
    for (l = 0; l < L; l++)
        for (j = 0; j < H; j++)
#ifdef POLICYKF_NET_INT8
            h[(size_t)l * H + j] = q15(32767.f * w->hn[l][j]);
#else
            h[(size_t)l * H + j] = w->hn[l][j];
#endif

    /* ---- Output parameterization ---- */
    for (i = 0; i < 2; i++) {
        out->log_lam[i] = net->log_lam_min * shifted_unit(w->a[i], c);
        out->log_alpha[i] = net->log_alpha_max * shifted_unit(w->a[2 + i], c);
        out->db_unit[i] = net_tanh(w->a[4 + i]);
        out->log_s[i] = (net_t)3 * net_tanh(w->a[6 + i]);
        out->log_gamma[i] = (net_t)3 * net_tanh(w->a[8 + i]);
    }
}
