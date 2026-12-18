#include "data.h"
#include "timing.h"
#include "mac/digest.h"
#define CYCLES_PER_US 480u

static inline void barrier(void)
{
    __asm__ volatile("dsb\n isb" ::: "memory");
}

#include "../common/format.inc"
#include "../common/benchmark.inc"

void begin(void)
{
    board_init();
#ifndef QEMU_DIAGNOSTIC
    if (!DWT_CYCCNT || !isolated())
        finish(1);
#endif
    bench_header();
}
