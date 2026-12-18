#include "board.h"
#include "data.h"

static char buffer[12288];
static unsigned used, overflow;

void send(const char *s)
{
    while (*s && used < sizeof buffer - 1)
        buffer[used++] = *s++;
    if (*s)
        overflow = 1;
}

#ifdef QEMU_DIAGNOSTIC
static int fd;
static int host(int op, const void *args)
{
    register int r0 __asm__("r0") = op;
    register const void *r1 __asm__("r1") = args;
    __asm__ volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

void board_init(void)
{
    fd = host(1, (unsigned[]){(unsigned)":tt", 5, 3});
    if (fd < 0)
        finish(1);
}

void emit_crc(uint32_t crc)
{
    if (host(5, (unsigned[]){fd, (unsigned)&crc, sizeof crc}))
        finish(1);
}
#endif

void finish(int status)
{
    extern volatile uint32_t _stack_bottom[], _stack_top[];
    volatile uint32_t *p = _stack_bottom;
    while (p < _stack_top && *p == 0xa55aa55au)
        ++p;
    unsigned free_bytes = (uintptr_t)p - (uintptr_t)_stack_bottom;
    send("STACK_FREE,");
    number(free_bytes);
    send("\r\nF411_DONE\r\n");
    if (overflow || free_bytes < 4096)
        status = 1;
    const char *s = status ? "ERROR\r\n" : buffer;
#ifdef QEMU_DIAGNOSTIC
    host(4, s);
    host(0x20, (unsigned[]){0x20026, status});
    for (;;) {}
#else
    publish(s);
#endif
}
