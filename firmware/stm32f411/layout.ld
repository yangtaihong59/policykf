ENTRY(Reset_Handler)
MEMORY {
    FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 512K
    RAM (rw) : ORIGIN = 0x20000000, LENGTH = 128K
}
SECTIONS {
    .text : {
        KEEP(*(.vectors))
        *(.text*) *(.rodata*)
        . = ALIGN(8);
    } > FLASH
    .ARM.exidx : { *(.ARM.exidx*) } > FLASH
    .data : {
        _data = .;
        *(.data*)
        . = ALIGN(8);
        /* In round 2, objcopy tags the whole network object; Reset copies it before entering C. */
        _sram_net = .;
        *(.sram_net*)
        . = ALIGN(8);
        _edata = .;
    } > RAM AT> FLASH
    _load_data = LOADADDR(.data);
    .flash_net : {
        _flash_net = .;
        *(.flash_net*)
        _flash_net_end = .;
    } > FLASH
    .bss (NOLOAD) : {
        *(.bss*) *(COMMON)
        . = ALIGN(8);
        _ebss = .;
    } > RAM
    _stack_top = ORIGIN(RAM) + LENGTH(RAM);
    _stack_bottom = _stack_top - 32K;
    ASSERT(_ebss <= _stack_bottom, "SRAM overflow")
}
