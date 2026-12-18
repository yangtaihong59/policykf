/* Host full-trajectory entry point sharing the same policykf_init / policykf_step and action definitions as on-board code. */
#include "policykf_dispatch.h"

int offline_run(const unsigned char *blob, size_t size, const double *model, const double *z,
                int steps, double *rows)
{
    filt_t f;
    int rc = filt_setup_policykf(&f, model, blob, size);
    if (!rc)
        rc = filt_init(&f);
    for (int t = 0; !rc && t < steps; ++t) {
        policykf_state_t *st = &f.st.policykf;
        rc = policykf_step(st, z + 2 * t, f.work);
        for (int i = 0; i < 2; ++i) {
            rows[i] = st->x[i];
            rows[2+i] = st->lam[i];
            rows[4+i] = st->alpha[i];
            rows[6+i] = st->b[i];
            rows[8+i] = st->s[i];
            rows[10+i] = st->log_gamma[i];
        }
        rows += 12;
    }
    filt_free(&f);
    return rc;
}
