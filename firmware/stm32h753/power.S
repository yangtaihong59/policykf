.syntax unified
.thumb
.section .text.power_on,"ax",%progbits
.global power_on
.thumb_func
power_on:
    /* RM0433 Run*: select internal LDO and wait for ACTVOSRDY before first SRAM write or stack push. */
    ldr r0, =0x58024800
    ldr r1, [r0, #12]
    bic r1, r1, #5
    orr r1, r1, #2
    str r1, [r0, #12]
1:  ldr r1, [r0, #4]
    tst r1, #(1 << 13)
    beq 1b
    bx lr
