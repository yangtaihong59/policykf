/* H743PRO: no LSE assumption; TIM2 and CPU share the clock source, so only the prescaler ratio is checked. */
#include "timing.h"

/* Rounding the intermediate value to float would yield 0.125. */
static double fp64_test(void)
{
    volatile double a = 0x1.0000000001p0;
    return (a - 1.0) * 0x1p40 + 0.125;
}

#ifdef QEMU
/* MPS2-AN500 runs only common startup, FPU, and result checks with no STM32 peripherals. */
void finish(int status)
{
    register unsigned op __asm__("r0") = 0x20;
    register const unsigned *args __asm__("r1") = (unsigned[]){0x20026, status};
    __asm__ volatile("bkpt 0xab" : "+r"(op) : "r"(args) : "memory");
    for (;;) {}
}

int main(void)
{
    return fp64_test() == 1.125 ? 0 : 1;
}
#else
#define DBGMCU_IDCODE REG(0x5c001000u)
#define US TIM2(0x24)

static void hex32(uint32_t value)
{
    char buf[11] = "0x00000000";
    for (unsigned i = 0; i < 8; ++i) {
        buf[9-i] = "0123456789abcdef"[value & 15u];
        value >>= 4;
    }
    send(buf);
}

int main(void)
{
    board_init();
    uint32_t start = US, before = DWT_CYCCNT, tim_us = 0;
    do {
        tim_us = US - start;
    } while (tim_us < 125000u);
    uint32_t ticks = DWT_CYCCNT - before;
    uint32_t hz = (uint64_t)ticks * 1000000u / tim_us;
    unsigned quiet = isolated();
    while (US - start < 2000000u) {}
    unsigned counting = before != DWT_CYCCNT;
    uint32_t id = DBGMCU_IDCODE;
    send("DBGMCU_IDCODE,dev_id,rev_id,dwt_hz_tim2,tim2_us,icache,dcache,dwt,isolated,fp64\r\n");
    hex32(id);
    send(","); hex32(id & 0xfffu);
    send(","); hex32(id >> 16);
    send(","); number(hz);
    send(","); number(tim_us);
    send(","); number(!!(SCB_CCR & BIT(17)));
    send(","); number(!!(SCB_CCR & BIT(16)));
    send(","); number(counting);
    send(","); number(quiet);
    double result = fp64_test();
    send(","); number((unsigned)result);
    send("."); number((unsigned)((result - (unsigned)result) * 1000.0));
    send("\r\n");
    return 0;
}
#endif
