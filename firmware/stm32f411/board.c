/* STM32F411xE, entered from cold reset, VDD 2.7-3.6 V. Uses only USART1 and TIM2. */
#include "board.h"
#include "data.h"

#define RCC(off) REG(0x40023800u + (off))
#define PWR(off) REG(0x40007000u + (off))
#define GPIOB(off) REG(0x40020400u + (off))
#define USART(off) REG(0x40011000u + (off))
#define FLASH_ACR REG(0x40023c00u)

static int ready(volatile uint32_t *reg, unsigned mask, unsigned value)
{
    for (unsigned n = 0; n < 1000000; ++n)
        if ((*reg & mask) == value)
            return 1;
    return 0;
}

static void uart(unsigned hz)
{
    RCC(0x30) |= BIT(1);
    RCC(0x44) |= BIT(4);
    (void)RCC(0x44);
    GPIOB(0x20) = (GPIOB(0x20) & 0xffffffu) | 0x77000000u;
    GPIOB(0x0c) = (GPIOB(0x0c) & ~0xf000u) | 0x4000u;
    GPIOB(0) = (GPIOB(0) & ~0xf000u) | 0xa000u;
    USART(8) = (hz + 57600u) / 115200u;
    USART(12) = BIT(13) | BIT(3) | BIT(2);
}

static void transmit(const char *p)
{
    while (*p) {
        while (!(USART(0) & BIT(7))) {}
        USART(4) = (unsigned char)*p++;
    }
}

/* RM0383: VOS is writable only while PLL is off. Both clock inputs are divided to 1 MHz. */
static int pll(int external)
{
    RCC(4) = BIT(29) | (external ? BIT(22) | 25u : 16u) | (200u << 6) | (5u << 24);
    RCC(0) |= BIT(24);
    return ready(&RCC(0), BIT(25), BIT(25)) && ready(&PWR(4), BIT(14), BIT(14));
}

void board_init(void)
{
    REG(0xe000e010u) = 0;
    RCC(0x40) |= BIT(28) | BIT(0);
    (void)RCC(0x40);
    PWR(0) |= 3u << 14;
    FLASH_ACR = 0x703u;  /* ART I/D cache, prefetch, 3 WS */
    if ((FLASH_ACR & 0x70fu) != 0x703u)
        goto fail;
    RCC(8) = 4u << 10; /* APB1 /2, TIM2 x2, APB2 /1 */
    RCC(0) |= BIT(16);
    int hse = ready(&RCC(0), BIT(17), BIT(17)) && pll(1);
    if (!hse) {
        RCC(0) &= ~BIT(24);
        if (!ready(&RCC(0), BIT(25), 0))
            goto fail;
        RCC(0) &= ~BIT(16);
        if (!pll(0))
            goto fail;
    }
    RCC(8) |= 2;
    if (!ready(&RCC(8), 12, 8))
        goto fail;
    barrier();
    uart(100000000);
    TIM2(0x28) = 99;
    TIM2(0x2c) = UINT32_MAX;
    TIM2(0x14) = 1;
    TIM2(0) = 1;
    REG(0xe000edfc) |= BIT(24);
    DWT_CYCCNT = 0;
    REG(0xe0001000) |= 1;
    barrier();
    uint32_t t = TIM2(0x24), start = DWT_CYCCNT;
    unsigned limit = 20000000;
    while (TIM2(0x24) - t < 125000u && --limit) {}
    uint32_t cycles = DWT_CYCCNT - start, us = TIM2(0x24) - t;
    uint32_t mask;
    __asm__ volatile("mrs %0, primask" : "=r"(mask));
    if (!limit || !mask || us > 125125u || cycles < 12487500u || cycles > 12512500u)
        finish(1);
    send(hse ? "CLOCK,HSE," : "CLOCK,HSI,");
    number((uint64_t)cycles * 1000000u / us);
    send(",");
    number(us);
    send("\r\n");
    return;
fail:
    uart(16000000);
    finish(1);
}

void publish(const char *s)
{
    transmit(s);
    unsigned pos = 0;
    for (;;) {
        uint32_t sr = USART(0);
        if (!(sr & (BIT(5) | 15u)))
            continue;
        unsigned char ch = USART(4);
        if (sr & 15u) {
            pos = 0;
            continue;
        }
        if (ch == "READ"[pos]) {
            if (++pos == 4) {
                transmit(s);
                pos = 0;
            }
        } else {
            pos = ch == 'R';
        }
    }
}
