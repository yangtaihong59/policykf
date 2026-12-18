/* Dynamically linked with v3 libint8.so. NULL uses the host loader; otherwise uses the read-only network exported by the image. */
#include "actions.h"

int offline_trace(const unsigned char *blob, size_t size, const double *model, const double *z,
                  int steps, double *rows, const policykf_net_t *flash)
{
    filt_t f;
    int rc = filt_setup_policykf(&f, model, blob, size);
    if (!rc) {
        if (flash)
            f.cfg.policykf.net = flash;
        rc = filt_init(&f);
    }
    for (int t = 0; !rc && t < steps; ++t, rows += 30) {
        rc = policykf_step(&f.st.policykf, z + 2 * t, f.work);
        filt_get(&f, rows, rows + 4);
        trace_actions(rows, &f);
    }
    filt_free(&f);
    return rc;
}
