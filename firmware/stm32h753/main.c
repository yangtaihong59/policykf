/* Platform-independent scheduling and storage; runs one method and one trajectory at a time. */
#include <string.h>
#include "data.h"

static filt_t filter;
static union {
    aorkf_work_t aorkf;
    ssmkf_s_work_t ssmkf;
    swrkf_work_t swrkf;
    astf_work_t astf;
    rstkf_work_t rstkf;
    ext_work_t ext;
    policykf_work_t policykf;
} __attribute__((aligned(64))) workspace;

/* Bind these two symbols only for the P7 dispatch file. VB20 default config requests a single aligned workspace,
 * with no GPB label bank, and PolicyKF loaded networks come directly from Flash. */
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

static int setup(filt_t *f, const bench_case_t *item, const trajectory_t *tr)
{
    if (!item->net)
        return filt_setup(f, filt_method(item->name), NULL, 0, tr->model, NULL, 0);

    memset(f, 0, sizeof *f);
    f->method = M_POLICYKF;
    filt_unpack_model(&f->cfg.policykf.m, tr->model);
    f->cfg.policykf.net = item->net;
    f->work_bytes = policykf_work_bytes(&f->cfg.policykf);
    f->work = &workspace.policykf;
    memset(f->work, 0, f->work_bytes);
    return 0;
}

int main(void)
{
    begin();
    for (unsigned i = 0; i < case_count; ++i) {
        for (unsigned j = 0; j < 4; ++j) {
            if (setup(&filter, cases + i, trajectories + j))
                return 1;
            if (visit(&filter, cases + i, trajectories + j))
                return 2;
        }
    }
    return 0;
}
