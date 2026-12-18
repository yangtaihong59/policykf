#pragma once
#include <stdint.h>
#define REG(address) (*(volatile uint32_t *)(address))
#define BIT(n) (1u << (n))
#define DWT_CYCCNT REG(0xe0001004u)
#define TIM2(off) REG(0x40000000u + (off))
#define CYCLES_PER_US 100u

static inline void barrier(void)
{
    __asm__ volatile("dsb\n isb" ::: "memory");
}

void send(const char *s);
void number(uint64_t n);
void board_init(void);
void publish(const char *s) __attribute__((noreturn));
