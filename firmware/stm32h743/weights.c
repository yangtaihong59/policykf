/* v4 only. Reset_Handler has finished .data/.bss, before entering board_init. */
#include "stm32h7xx.h"

extern const uint64_t _load_weights[];
extern volatile uint64_t _weights[], _weights_end[];
extern volatile uint32_t _stack_low[];
int __real_main(void);
void send(const char *s);
void number(uint64_t n);

int __wrap_main(void)
{
    /* RM0433 default memory map: AXI SRAM is Normal, non-shareable, WBWA; TCM bypasses cache.
     * D-cache is off on a normal reset. After handling residual state, write the whole region directly;
     * after DSB completes, board_init invalidates and enables D-cache via CMSIS, so no dirty weight lines remain. */
    if (SCB->CCR & SCB_CCR_DC_Msk)
        SCB_DisableDCache();
    ARM_MPU_Disable();
    if ((uintptr_t)_weights != (uintptr_t)_load_weights) {
        const uint64_t *src = _load_weights;
        for (volatile uint64_t *p = _weights; p < _weights_end; ++p)
            *p = *src++;
        __DSB();
    }

#ifndef TRACE_ONLY
    /* Avoid the active stack frame. High-water mark covers main through end of timing, excluding USB publish. */
    const uint32_t mark = 0x5aa5c33cu;
    uintptr_t top = __get_MSP();
    for (volatile uint32_t *p = _stack_low; (uintptr_t)p < top; ++p)
        *p = mark;
    int rc = __real_main();
    volatile uint32_t *p = _stack_low;
    while ((uintptr_t)p < top && *p == mark)
        ++p;
    unsigned free_bytes = (uintptr_t)p - (uintptr_t)_stack_low;
    send("STACK_FREE,");
    number(free_bytes);
    send("\r\n");
    return rc || free_bytes < 4096;
#else
    return __real_main();
#endif
}
