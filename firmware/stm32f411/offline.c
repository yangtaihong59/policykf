/* Shares P7 default parameters and filter entry points with on-board code; float conversion occurs only at input and diagnostic boundaries. */
#include "policykf_dispatch.h"

int evaluate(const char *name, const unsigned char *blob, size_t length,
             const double *model, const double *z, int n, double *out)
{
    filt_t f;
    int rc = blob ? filt_setup_policykf(&f, model, blob, length)
                  : filt_setup(&f, filt_method(name), NULL, 0, model, NULL, 0);
    if (rc)
        return -10;
    rc = filt_init(&f);
    for (int t = 0; !rc && t < n; ++t, out += 30) {
        real_t obs[2] = {(real_t)z[t*2], (real_t)z[t*2+1]};
        rc = filt_step(&f, obs);
        filt_get(&f, out, out+4);
        if (blob) {
            const policykf_state_t *s = &f.st.policykf;
            for (int i = 0; i < 2; ++i) {
                out[20+i] = s->lam[i];
                out[22+i] = s->alpha[i];
                out[24+i] = s->b[i];
                out[26+i] = s->s[i];
                out[28+i] = s->log_gamma[i];
            }
        }
    }
    filt_free(&f);
    return rc;
}
