#include "board.h"
#include "data.h"
#include "mac/digest.h"

#ifdef QEMU_DIAGNOSTIC
/* Stream cumulative per-step CRC to a separate binary stream for cross-checking against trace.c records. */
extern void emit_crc(uint32_t crc);
static uint32_t checked_crc(uint32_t crc, const filt_t *f, int32_t status)
{
    crc = step_crc(crc, f, status);
    emit_crc(~crc);
    return crc;
}
#define step_crc checked_crc
#endif

#include "../common/format.inc"
#include "../common/benchmark.inc"

void begin(void)
{
    board_init();
    bench_header();
}
