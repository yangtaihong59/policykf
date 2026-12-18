/* Classic filter MCU supplemental benchmark runner: static allocation, heap-free, supports KF / NUV-OIKF / MCKF / 18 tuned VB methods. */
#include <string.h>
#include "classic_data.h"

static runner_t runner;
static union {
    kf_work_t kf;
    mb_work_t mb;
    aorkf_work_t aorkf;
    ssmkf_s_work_t ssmkf;
    swrkf_work_t swrkf;
    astf_work_t astf;
    rstkf_work_t rstkf;
    ext_work_t ext;
} __attribute__((aligned(64))) workspace;

int bench_memalign(void **ptr, size_t alignment, size_t bytes)
{
    if (alignment != 64 || bytes > sizeof workspace)
        return -1;
    *ptr = &workspace;
    return 0;
}

void *bench_malloc(size_t bytes)
{
    (void)bytes;
    return NULL;
}

static int setup(runner_t *r, const bench_case_t *item, const trajectory_t *tr, unsigned tr_idx)
{
    memset(r, 0, sizeof *r);
    if (item->mb_kind) {
        r->is_mb = 1;
        r->mb_method = (item->mb_kind == MB_KIND_OIKF) ? M_CLASSIC_OIKF : M_CLASSIC_MCKF;
        filt_unpack_model(&r->mb_cfg.m, tr->model);
        r->mb_cfg.kind = item->mb_kind;
        r->mb_cfg.value = (real_t)item->mb_vals[tr_idx];
        r->mb_cfg.tol = (real_t)1e-6;
        r->mb_cfg.cap = 1000;
        r->mb_work = &workspace.mb;
        memset(r->mb_work, 0, sizeof workspace.mb);
        return 0;
    }
    r->is_mb = 0;
    int m = filt_method(item->c_method);
    if (m < 0)
        return -1;
    return filt_setup(&r->filt, m, item->npar ? item->par : NULL, item->npar, tr->model, NULL, 0);
}

int main(void)
{
    begin();
    for (unsigned i = 0; i < case_count; ++i) {
        for (unsigned j = 0; j < 4; ++j) {
            if (setup(&runner, cases + i, trajectories + j, j))
                return 1;
            if (visit(&runner, cases + i, trajectories + j))
                return 2;
        }
    }
    return 0;
}
