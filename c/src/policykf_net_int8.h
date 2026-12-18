/* Compiled only under POLICYKF_NET_INT8. Weights are quantized per output channel,
 * and activations are dynamically quantized per vector.
 * The uniform shift for CMSIS-NN FC is chosen from the max row L1 norm; dequantization
 * multiplies by each row's scale. Biases, LayerNorm, and nonlinearities remain FP32,
 * while cross-step GRU hidden states are stored as signed 16-bit integers. */
#include "arm_nnfunctions.h"

static int16_t q15(float x)
{
    return (int16_t)roundf(fmaxf(-32767.f, fminf(32767.f, x)));
}

/* Host loader reuses the original matrix buffer to pack m scales, 1 shift value, and m*n int8s.
 * This layout is in-memory only and is never written back to disk. */
static int quantize_matrix(net_t *w, int m, int n)
{
    if (m < 1 || n < 2 || (size_t)(m + 1) * sizeof(float) + (size_t)m * n >
        (size_t)m * n * sizeof(float))
        return -1;
    float scales[3 * POLICYKF_HIDDEN_MAX + POLICYKF_CAL_HIDDEN];
    int8_t *bytes = (int8_t *)w;
    int bound = 1;
    for (int i = 0; i < m; ++i) {
        float peak = 0;
        for (int j = 0; j < n; ++j) {
            float x = w[i * n + j];
            if (!isfinite(x))
                return -1;
            peak = fmaxf(peak, fabsf(x));
        }
        scales[i] = peak > 0 ? peak / 127.f : 1.f;
        int l1 = 0;
        for (int j = 0; j < n; ++j) {
            int k = i * n + j;
            int q = (int)roundf(w[k] / scales[i]);
            bytes[k] = (int8_t)q;
            l1 += q > 0 ? q : -q;
        }
        if (l1 > bound)
            bound = l1;
    }
    int bits = 0;
    while ((1 << bits) < bound)
        ++bits;
    memmove(w + m + 1, bytes, (size_t)m * n);
    memcpy(w, scales, m * sizeof(float));
    w[m] = (float)bits;
    return 0;
}

static void linear_s16(float *y, const float *w, const float *bias,
                       const float *x, int m, int n)
{
    int16_t in[POLICYKF_HIDDEN_MAX + POLICYKF_DFEAT + POLICYKF_CAL_HIDDEN];
    int16_t out[3 * POLICYKF_HIDDEN_MAX + POLICYKF_CAL_HIDDEN];
    float peak = 0;
    for (int j = 0; j < n; ++j) {
        if (!isfinite(x[j])) {
            for (int i = 0; i < m; ++i)
                y[i] = NAN;
            return;
        }
        peak = fmaxf(peak, fabsf(x[j]));
    }
    float scale = peak > 0 ? peak / 32767.f : 1.f;
    for (int j = 0; j < n; ++j)
        in[j] = q15(x[j] / scale);

    /* REDUCE_MULTIPLIER(2^30) = 2^14, giving an effective scale of 2^(-bits).
     * 32767 * max_i sum_j |q_ij| <= 32767 * 2^bits. */
    int bits = (int)w[m];
    const cmsis_nn_per_tensor_quant_params quant = {.multiplier = 1 << 30, .shift = 1 - bits};
    const cmsis_nn_fc_params fc = {.activation = {.min = -32767, .max = 32767}};
    const cmsis_nn_dims input = {.n = 1, .c = n}, filter = {.n = n, .c = m}, output = {.c = m};
    const cmsis_nn_context ctx = {0};
    arm_cmsis_nn_status rc = arm_fully_connected_s16(&ctx, &fc, &quant, &input, in, &filter,
        (const int8_t *)(w + m + 1), &output, NULL, &output, out);
    for (int i = 0; i < m; ++i)
        y[i] = rc == ARM_CMSIS_NN_SUCCESS ? out[i] * (scale * (1 << bits)) * w[i] + bias[i] : NAN;
}
