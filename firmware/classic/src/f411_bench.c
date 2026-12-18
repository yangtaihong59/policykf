#include "board.h"
#include "classic_data.h"
#include "classic_digest.h"

#ifdef QEMU_DIAGNOSTIC
extern void emit_crc(uint32_t crc);
static uint32_t checked_crc(uint32_t crc, const runner_t *r, int32_t status)
{
    crc = step_crc(crc, r, status);
    emit_crc(~crc);
    return crc;
}
#define step_crc checked_crc
#endif

#include "format.inc"
#include "classic_benchmark.inc"

void begin(void)
{
    board_init();
    bench_header();
}
