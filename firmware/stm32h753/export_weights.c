/* Invoked by Python on the host; uses the original loader to extract parameters and pointer offsets. */
#include <stdio.h>
#include <stdlib.h>

#include "policykf_net.h"

#ifdef POLICYKF_NET_INT8
#include <string.h>

/* Compact matrices in-place in load order while preserving net_t alignment for every start offset. Biases and LN are copied verbatim.
 * Quantized bytes may look like floating-point NaNs and must never pass through float formatting during export. */
static size_t compact(policykf_net_t *net, net_t *weights)
{
    net_t *dst = weights;
    int h = net->hidden, c = net->cal_hidden;
#define MOVE(ptr, words) do { \
        size_t len = (words); \
        memmove(dst, ptr, len * sizeof(*dst)); \
        (ptr) = dst; \
        dst += len; \
    } while (0)
#define MATRIX(ptr, m, n) MOVE(ptr, (m) + 1 + ((m) * (n) + 3) / 4)
    for (int l = 0; l < net->layers; ++l) {
        policykf_gru_t *g = &net->gru[l];
        MATRIX(g->w_ih, 3*h, l ? h : net->d_feat);
        MATRIX(g->w_hh, 3*h, h);
        MOVE(g->b_ih, 3*h);
        MOVE(g->b_hh, 3*h);
    }
    if (net->resln) {
        for (int l = 1; l < net->layers; ++l) {
            MOVE(net->ln_g[l], h);
            MOVE(net->ln_b[l], h);
        }
        MOVE(net->out_g, h);
        MOVE(net->out_b, h);
    }
    for (int k = 0; k < 4; ++k) {
        MATRIX(net->head_w[k], 2, h);
        MOVE(net->head_b[k], 2);
    }
    MATRIX(net->cal_w1, c, h + net->d_feat);
    MOVE(net->cal_b1, c);
    MATRIX(net->cal_w2, 2, c);
    MOVE(net->cal_b2, 2);
#undef MATRIX
#undef MOVE
    return dst - weights;
}
#endif

int export_weights(const char *path, const char *symbol,
                   const unsigned char *blob, size_t length)
{
    const size_t count = policykf_net_param_count(blob, length);
    net_t *weights = malloc(count * sizeof(*weights));
    policykf_net_t net;
    if (!weights || policykf_net_load(&net, blob, length, weights, count)) {
        free(weights);
        return -1;
    }
    FILE *out = fopen(path, "w");
    if (!out) {
        free(weights);
        return -2;
    }

#ifdef POLICYKF_NET_INT8
    size_t words = compact(&net, weights);
    fprintf(out, "#include \"policykf_net.h\"\n\n"
                 "static const union { net_t values[%zu]; unsigned char bytes[%zu]; }\n"
                 "packed = {.bytes = {\n", words, words * sizeof(net_t));
    for (size_t i = 0; i < words * sizeof(net_t); ++i)
        fprintf(out, "%u,%s", (unsigned)((unsigned char *)weights)[i], i % 24 == 23 ? "\n" : "");
    fprintf(out, "\n}};\n#define w packed.values\n");
#else
    fprintf(out, "#include \"policykf_net.h\"\n\nstatic const net_t w[] = {\n");
    for (size_t i = 0; i < count; ++i) {
        fprintf(out, "%s%a,%s", i % 6 == 0 ? "    " : "", (double)weights[i],
                i % 6 == 5 ? "\n" : " ");
    }
    fprintf(out, "\n};\n");
#endif
    fprintf(out, "\nconst policykf_net_t %s = {\n", symbol);

#define FIELD_I(field) fprintf(out, "    ." #field " = %d,\n", net.field)
#define FIELD_F(field) fprintf(out, "    ." #field " = %a,\n", (double)net.field)
#define FIELD_P(field) fprintf(out, "    ." #field " = w + %td,\n", net.field - weights)
    FIELD_I(d_feat);
    FIELD_I(hidden);
    FIELD_I(layers);
    FIELD_I(resln);
    FIELD_I(cal_hidden);
    FIELD_F(lam_min);
    FIELD_F(alpha_max);
    FIELD_F(shift_c);
    FIELD_F(log_lam_min);
    FIELD_F(log_alpha_max);
    FIELD_F(shift_cn);
    FIELD_I(alpha_floor_one);
    FIELD_I(dz_compensated);
    FIELD_I(evidence);
    FIELD_F(bias_clip);
    fprintf(out, "    .p_ref = {%a, %a, %a, %a},\n",
            (double)net.p_ref[0], (double)net.p_ref[1],
            (double)net.p_ref[2], (double)net.p_ref[3]);
    FIELD_F(r_train);
    FIELD_F(ev_threshold);
    FIELD_F(ev_log1p_tref);
    fprintf(out, "    .gru = {\n");
    for (int l = 0; l < net.layers; ++l) {
        const policykf_gru_t *g = &net.gru[l];
        fprintf(out, "        {w + %td, w + %td, w + %td, w + %td},\n",
                g->w_ih - weights, g->w_hh - weights, g->b_ih - weights, g->b_hh - weights);
    }
    fprintf(out, "    },\n");
    if (net.resln) {
        for (int l = 1; l < net.layers; ++l) {
            fprintf(out, "    .ln_g[%d] = w + %td,\n    .ln_b[%d] = w + %td,\n",
                    l, net.ln_g[l] - weights, l, net.ln_b[l] - weights);
        }
        FIELD_P(out_g);
        FIELD_P(out_b);
    }
    for (int k = 0; k < 4; ++k) {
        fprintf(out, "    .head_w[%d] = w + %td,\n    .head_b[%d] = w + %td,\n",
                k, net.head_w[k] - weights, k, net.head_b[k] - weights);
    }
    FIELD_P(cal_w1);
    FIELD_P(cal_b1);
    FIELD_P(cal_w2);
    FIELD_P(cal_b2);
#undef FIELD_P
#undef FIELD_F
#undef FIELD_I
    fprintf(out, "    .name = \"%s\",\n    .checkpoint_sha256 = \"%s\",\n"
                 "    .state_dict_sha256 = \"%s\",\n};\n",
            net.name, net.checkpoint_sha256, net.state_dict_sha256);
    free(weights);
    return fclose(out);
}
