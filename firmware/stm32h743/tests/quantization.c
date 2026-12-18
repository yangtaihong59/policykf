/* Standalone dot-product verification covering signed weights, zero rows, non-multiple-of-4 columns, and per-channel scales. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "policykf_net.h"
#include "policykf_net_int8.h"

int main(void)
{
    enum { M = 4, N = 23 };
    float w[M*N], src[M*N], x[N], b[M] = {1, -2, 0, 3}, y[M];
    int8_t ref[M*N];
    for (int j = 0; j < N; ++j) {
        x[j] = (j - 11) * 0.25f;
        for (int i = 0; i < M; ++i) {
            int k = i * N + j;
            ref[k] = !i ? 0 : (j == 0 ? -127 : ((i * j * 33) % 245 - 122));
            w[k] = ref[k] * (float)(1 << i);
        }
    }
    memcpy(src, w, sizeof(w));
    assert(quantize_matrix(w, M, N) == 0);
    assert(!memcmp(w + M + 1, ref, sizeof(ref)));
    linear_s16(y, w, b, x, M, N);
    int divisor = 1 << (int)w[M];
    float unit = 2.75f / 32767.f;
    for (int i = 0; i < M; ++i) {
        int64_t acc = 0;
        for (int j = 0; j < N; ++j) {
            int k = i*N + j;
            assert(src[k] == ref[k] * w[i]);
            acc += ref[k] * (int)roundf(x[j] / unit);
        }
        float q = (float)floor((double)acc / divisor + 0.5);
        assert(y[i] == q * (unit * divisor) * w[i] + b[i]);
    }
    memset(x, 0, sizeof(x));
    linear_s16(y, w, b, x, M, N);
    assert(!memcmp(y, b, sizeof(y)));
    assert(q15(32768.f) == 32767 && q15(-32768.f) == -32767);
    return 0;
}
