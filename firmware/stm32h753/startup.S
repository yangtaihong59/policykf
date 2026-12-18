.syntax unified
.thumb
.section .vectors,"a",%progbits
.word _stack_top, Reset_Handler
.rept 14
.word fault
.endr

.section .text.Reset_Handler,"ax",%progbits
.global Reset_Handler
.thumb_func
Reset_Handler:
    cpsid i
    bl power_on
    ldr r0, =0xe000ed08
    ldr r1, =_vectors
    str r1, [r0]
    ldr r0, =0xe000ed88
    ldr r1, [r0]
    orr r1, r1, #(15 << 20)
    str r1, [r0]
    dsb
    isb
    ldr r0, =_load_data
    ldr r1, =_data
    ldr r2, =_edata
1:  cmp r1, r2
    bhs 2f
    ldr r3, [r0], #4
    str r3, [r1], #4
    b 1b
2:  ldr r2, =_ebss
    movs r3, #0
3:  cmp r1, r2
    bhs 4f
    str r3, [r1], #4
    b 3b
4:  bl main
    bl finish
.thumb_func
fault:
    b fault

/* AN500 does not require H753 power configuration. */
.weak power_on
.thumb_func
power_on:
    bx lr
