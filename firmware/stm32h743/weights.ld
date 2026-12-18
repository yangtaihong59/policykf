/* Included after h753/layout.ld. Each image selects its runtime region via REGION_ALIAS.
 * All loadable sections of the network object move together, preserving internal pointer relocations. */
SECTIONS {
    .weights : ALIGN(32) {
        _weights = .;
        *(.net.*)
        . = ALIGN(8);
        _weights_end = .;
    } > NET AT> FLASH
    _load_weights = LOADADDR(.weights);
    _stack_low = ADDR(.stack);
}
