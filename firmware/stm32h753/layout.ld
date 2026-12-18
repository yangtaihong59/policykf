ENTRY(Reset_Handler)
MEMORY {
    FLASH (rx) : ORIGIN = image_base, LENGTH = 2M
    RAM (rw) : ORIGIN = 0x20000000, LENGTH = 128K
}
SECTIONS {
    .text : {
        _vectors = .;
        KEEP(*(.vectors))
        *(.text*) *(.rodata*)
        . = ALIGN(8);
    } > FLASH
    .ARM.exidx : { *(.ARM.exidx*) } > FLASH
    .data : {
        _data = .;
        *(.data*)
        . = ALIGN(8);
        _edata = .;
    } > RAM AT> FLASH
    _load_data = LOADADDR(.data);
    .bss (NOLOAD) : {
        *(.bss*) *(COMMON)
        . = ALIGN(8);
        _ebss = .;
    } > RAM
    .stack (NOLOAD) : {
        . += 32K;
        _stack_top = .;
    } > RAM
    .noinit (NOLOAD) : { *(.noinit) } > RAM
}
