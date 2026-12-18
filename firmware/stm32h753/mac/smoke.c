/* NUCLEO-H753ZI, default MB1364 wiring. */
#include "board.h"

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
#define GPIOB(off) REG(0x58020400u + (off))
#define GPIOE(off) REG(0x58021000u + (off))
#define LPTIM1(off) REG(0x40002400u + (off))
#define PWR_CR1 REG(0x58024800u)
#define DBGMCU_IDCODE REG(0x5c001000u)
#define US TIM2(0x24)

static void leds(void)
{
    RCC(0xe0) |= BIT(1) | BIT(4);
    (void)RCC(0xe0);
    GPIOB(0) = (GPIOB(0) & ~(3u | (3u << 28))) | BIT(0) | BIT(28);
    GPIOE(0) = (GPIOE(0) & ~(3u << 2)) | BIT(2);
    GPIOB(0x18) = BIT(0) | BIT(14);
    GPIOE(0x18) = BIT(1);
}

/* DWT and TIM2 share the PLL, so only the prescaler ratio can be checked; use X2 independently for 4096 ticks (1/8 s).
 * Asynchronous CNT requires two consecutive identical reads; timeout returns 0 so the host marks failure. */
static uint32_t measure(uint32_t *tim_us)
{
    uint32_t start = US;
    PWR_CR1 |= BIT(8);
    while (!(PWR_CR1 & BIT(8)))
        if (US - start > 1000) return 0;
    RCC(0x70) |= BIT(0);                /* BDCR.LSEON */
    while (!(RCC(0x70) & BIT(1)))
        if (US - start > 3000000) return 0;
    RCC(0x54) = (RCC(0x54) & ~(7u << 28)) | (3u << 28);
    RCC(0xe8) |= BIT(9);
    (void)RCC(0xe8);
    LPTIM1(0x10) = 1;
    start = US;
    while (US - start < 100) {}
    LPTIM1(0x18) = 65535;
    while (!(LPTIM1(0) & BIT(4)))
        if (US - start > 10000) return 0;
    LPTIM1(0x10) |= BIT(2);
    uint32_t cycles = 0, us = 0;
    for (unsigned target = 32; target <= 4128; target += 4096) {
        for (;;) {
            if (US - start > 250000) return 0;
            uint32_t count = LPTIM1(0x1c);
            if (count == target && count == LPTIM1(0x1c)) break;
        }
        cycles = DWT_CYCCNT - cycles;
        us = US - us;
    }
    *tim_us = us;
    return cycles * 8u;
}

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
    leds();
    board_init();
    uint32_t start = US, before = DWT_CYCCNT, tim_us = 0;
    uint32_t hz = measure(&tim_us);
    while (US - start < 2000000u) {}
    unsigned counting = before != DWT_CYCCNT;
    uint32_t id = DBGMCU_IDCODE;
    send("DBGMCU_IDCODE,dev_id,rev_id,sysclk_hz,tim2_us,icache,dcache,dwt,fp64\r\n");
    hex32(id);
    send(","); hex32(id & 0xfffu);
    send(","); hex32(id >> 16);
    send(","); number(hz);
    send(","); number(tim_us);
    send(","); number(!!(SCB_CCR & BIT(17)));
    send(","); number(!!(SCB_CCR & BIT(16)));
    send(","); number(counting);
    double result = fp64_test();
    send(","); number((unsigned)result);
    send("."); number((unsigned)((result - (unsigned)result) * 1000.0));
    send("\r\n");
    GPIOB(0x18) = BIT(16) | BIT(30);
    GPIOE(0x18) = BIT(17);
    return 0;
}
#endif
