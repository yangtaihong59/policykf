/* NUCLEO-H753ZI (MB1364), reset boot, default STLINK-V3E 8 MHz MCO. */
#include <stdint.h>
#include "data.h"
#include "mac/board.h"
#ifdef MAC_KIT
#include "mac/digest.h"
#endif

#define PWR_D3CR REG(0x58024818u)
#define SYSCFG_PWRCR REG(0x5800042cu)
#define FLASH_ACR REG(0x52002000u)
#define USART3(off) REG(0x40004800u + (off))
#define GPIOD(off) REG(0x58020c00u + (off))
#define CYCLES_PER_US 480u

static void clocks(void)
{
    RCC(0xf4) |= BIT(1);                 /* SYSCFGEN */
    (void)RCC(0xf4);
    PWR_D3CR |= 3u << 14;               /* VOS1, then enable ODEN to enter VOS0 */
    (void)PWR_D3CR;
    while (!(PWR_D3CR & BIT(13))) {}
    SYSCFG_PWRCR |= BIT(0);
    (void)SYSCFG_PWRCR;
    while (!(PWR_D3CR & BIT(13))) {}
    FLASH_ACR = (2u << 4) | 4u;         /* 240 MHz, 4 WS */
    while ((FLASH_ACR & 0x3fu) != 0x24u) {}

    RCC(0) |= BIT(18);                  /* HSEBYP */
    RCC(0) |= BIT(16);
    while (!(RCC(0) & BIT(17))) {}
    RCC(0x28) = 2u | (2u << 4);         /* HSE / M=2, 4 MHz */
    RCC(0x2c) = BIT(16) | (2u << 2);    /* PLL1P, wide VCO, 4-8 MHz input */
    RCC(0x30) = 239u | BIT(9) | BIT(16) | BIT(24); /* N=240, P/Q/R=2 */
    RCC(0) |= BIT(24);
    while (!(RCC(0) & BIT(25))) {}
    RCC(0x18) = BIT(3) | BIT(6);        /* CPU /1, AHB /2, APB3 /2 */
    RCC(0x1c) = BIT(6) | BIT(10);       /* APB1, APB2 /2 */
    RCC(0x20) = BIT(6);                 /* APB4 /2 */
    RCC(0x10) = 3;                      /* SYSCLK = PLL1P */
    while ((RCC(0x10) & 0x38u) != 0x18u) {}
}

static inline void barrier(void)
{
    __asm__ volatile("dsb\n isb" ::: "memory");
}

static void caches(void)
{
    REG(0xe000ed84u) = 0;               /* CSSELR: L1 data cache */
    barrier();
    uint32_t info = REG(0xe000ed80u);   /* CCSIDR: 32 B cache line on Cortex-M7 */
    for (unsigned set = 0; set <= ((info >> 13) & 0x7fffu); ++set)
        for (unsigned way = 0; way <= ((info >> 3) & 0x3ffu); ++way)
            REG(0xe000ef60u) = (way << 30) | (set << 5); /* DCISW */
    REG(0xe000ef50u) = 0;               /* ICIALLU */
    barrier();
    SCB_CCR |= BIT(16) | BIT(17);
    barrier();
}

static void uart(void)
{
    RCC(0xe0) |= BIT(3);                /* GPIOD */
    RCC(0xe8) |= BIT(18) | BIT(0);      /* USART3, TIM2 */
    (void)RCC(0xe8);
    GPIOD(0x24) = (GPIOD(0x24) & ~0xffu) | 0x77u; /* PD8/9 AF7 */
    GPIOD(0) = (GPIOD(0) & ~(15u << 16)) | (10u << 16);
    USART3(0x0c) = (120000000u + 57600u) / 115200u;
    USART3(0) = BIT(3) | BIT(0);        /* 8N1, TX only */
    while (!(USART3(0x1c) & BIT(21))) {}
}

void send(const char *s)
{
    while (*s) {
        while (!(USART3(0x1c) & BIT(7))) {}
        USART3(0x28) = (unsigned char)*s++;
    }
}

#include "../common/format.inc"

void finish(int status)
{
    if (status)
        send("ERROR\r\n");
#ifdef MAC_KIT
    else
        send("H753_DONE\r\n");
#endif
    while (!(USART3(0x1c) & BIT(6))) {}
    for (;;) __asm__ volatile("wfi");
}

void board_init(void)
{
    clocks();
    caches();
    uart();
    TIM2(0x28) = 239;                   /* APB1 timer at 240 MHz, 1 MHz tick */
    TIM2(0x2c) = UINT32_MAX;
    TIM2(0x14) = 1;
    TIM2(0) = 1;
    REG(0xe000edfcu) |= BIT(24);        /* DEMCR.TRCENA */
    REG(0xe0001fb0u) = 0xc5acce55u;     /* DWT_LAR */
    DWT_CYCCNT = 0;
    REG(0xe0001000u) |= 1;
    barrier();
}

void begin(void)
{
    board_init();
#ifdef MAC_KIT
    /* Allow time for STLINK to re-enumerate VCP after reset; timing has not started yet. */
    uint32_t start = TIM2(0x24);
    while (TIM2(0x24) - start < 2000000u) {}
#endif
    if (!DWT_CYCCNT)
        finish(1);
    bench_header();
}

#include "../common/benchmark.inc"
