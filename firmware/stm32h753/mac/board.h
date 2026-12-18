/* Shares initialization, UART, and counter setup from h753.c with production firmware. */
#pragma once
#include <stdint.h>

#define REG(addr) (*(volatile uint32_t *)(addr))
#define BIT(n) (1u << (n))
#define RCC(off) REG(0x58024400u + (off))
#define SCB_CCR REG(0xe000ed14u)
#define DWT_CYCCNT REG(0xe0001004u)
#define TIM2(off) REG(0x40000000u + (off))

void board_init(void);
void send(const char *s);
void number(uint64_t n);
