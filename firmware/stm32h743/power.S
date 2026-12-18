.syntax unified
.thumb
.section .text.power_on,"ax",%progbits
.global power_on
.thumb_func
power_on:
    /* startup.S has masked IRQs. Restore application MSP; do not push or write RAM until ACTVOSRDY is set. */
    ldr r0, =_stack_top
    msr msp, r0
    movs r0, #0
    msr control, r0
    isb
    ldr r0, =0x58024800            /* PWR */
    ldr r1, [r0, #12]              /* CR3: keep H753 LDO selection */
    bic r1, r1, #5
    orr r1, r1, #2
    str r1, [r0, #12]
    ldr r2, =16000000
1:  ldr r1, [r0, #4]               /* CSR1.ACTVOSRDY */
    tst r1, #(1 << 13)
    bne early_boot                 /* Preserve LR and return to startup.S to set VTOR */
    subs r2, #1
    bne 1b
    movs r0, #12
    b boot_fault

/* r0 = blinks per group. Safe on power wait timeout: no stack, no RAM, no timer. */
.global boot_fault
.thumb_func
boot_fault:
    ldr r1, =0x580244e0            /* RCC_AHB4ENR */
    ldr r2, [r1]
    orr r2, #4                     /* GPIOCEN */
    str r2, [r1]
    ldr r2, [r1]
    ldr r1, =0x58020800            /* GPIOC */
    movs r2, #1
    str r2, [r1, #24]              /* BSRR: PC0 high (LED off) */
    ldr r2, [r1]
    bic r2, #3
    orr r2, #1
    str r2, [r1]                   /* MODER: PC0 output */
2:  mov r3, r0
3:  mov r2, #(1 << 16)
    str r2, [r1, #24]              /* PC0 low (LED on) */
    bl delay
    movs r2, #1
    str r2, [r1, #24]
    bl delay
    subs r3, #1
    bne 3b
    bl delay
    bl delay
    bl delay
    bl delay
    b 2b
.thumb_func
delay:
    ldr r2, =8000000
4:  subs r2, #1
    bne 4b
    bx lr
