#pragma once
#include "mac/board.h"

/* Rechecked in smoke and before publishing each round; register reads do not occur between CYCCNT samples. */
static inline unsigned isolated(void)
{
    unsigned masked;
    __asm__ volatile("mrs %0, primask" : "=r"(masked));
    return masked && !(REG(0xe000e010u) & 1u) && !(RCC(0xd8) & BIT(27))
           && (RCC(0x80) & BIT(27)); /* SysTick stopped; USB2 unclocked and held in reset */
}
