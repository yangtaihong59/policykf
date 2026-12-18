/* QEMU semihosting raw per-step trace: little-endian init(int32) + per-step status(int32) + x[4] + P[16].
 * Stops after writing the failing step when status != POLICYKF_OK, matching the CRC boundary in classic_benchmark.inc. */
#include <stdint.h>
#include "classic_data.h"

#ifdef __arm__
static int handle;

static int semihost(int op, const void *args)
{
    register int r0 __asm__("r0") = op;
    register const void *r1 __asm__("r1") = args;
    __asm__ volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

void finish(int status)
{
    semihost(0x20, (unsigned[]){0x20026, status});
    for (;;) {}
}

void begin(void)
{
    handle = semihost(1, (unsigned[]){(unsigned)":tt", 5, 3});
    if (handle < 0)
        finish(3);
}

static int emit(const void *data, unsigned n)
{
    return semihost(5, (unsigned[]){handle, (unsigned)data, n});
}
#else
#include <stdio.h>
void begin(void) {}
void finish(int status) { (void)status; }

static int emit(const void *data, unsigned n)
{
    return fwrite(data, 1, n, stdout) != n;
}
#endif

int visit(runner_t *r, const bench_case_t *item, const trajectory_t *tr)
{
    (void)item;
    int32_t init = runner_init(r);
    if (emit(&init, sizeof init))
        return 1;
    if (init)
        return 0;
    for (unsigned t = 0; t < tr->steps; t++) {
        double x[4], P[16];
        real_t row[20];
        int32_t status = runner_step(r, tr->z[t]);
        runner_get(r, x, P);
        for (int i = 0; i < 4; ++i)
            row[i] = (real_t)x[i];
        for (int i = 0; i < 16; ++i)
            row[i + 4] = (real_t)P[i];
        if (emit(&status, sizeof status) || emit(row, 20 * sizeof(real_t)))
            return 1;
        if (status != POLICYKF_OK)
            break;
    }
    return 0;
}
