#include "timing.h"

/* Assemble the full pass in DTCM including the end marker; on overflow, drop the truncated line and report an explicit error. */
static char csv[16384];
static unsigned used;
static int overflow;

void send(const char *s)
{
    while (*s && used < sizeof csv - 1)
        csv[used++] = *s++;
    if (*s)
        overflow = 1;
}

#ifdef QEMU_DIAGNOSTIC
void board_init(void) {}

static void semihost(int op, const void *data)
{
    register int r0 __asm__("r0") = op;
    register const void *r1 __asm__("r1") = data;
    __asm__ volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
}
#else
void publish(const char *data, unsigned len) __attribute__((noreturn));
#endif

void finish(int status)
{
#ifndef QEMU_DIAGNOSTIC
    if (!isolated())
        status = 1;
#endif
    send(status ? "ERROR\r\n" : "H743PRO_DONE\r\n");
    if (overflow) {
        used = 0;
        send("ERROR\r\n");
        status = 1;
    }
#ifdef QEMU_DIAGNOSTIC
    csv[used] = 0;
    semihost(4, csv);
    semihost(0x20, (unsigned[]){0x20026, status});
    for (;;) {}
#else
    publish(csv, used);
#endif
}
