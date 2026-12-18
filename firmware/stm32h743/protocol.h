#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    char line[5];
    unsigned length;
} parser_t;

typedef enum { WAIT, READ_CSV, ENTER_DFU } command_t;

/* Frame each port independently. On overflow, discard until newline so trailing bytes are not parsed as a command. */
static inline command_t feed(parser_t *p, char ch)
{
    if (ch != '\n') {
        if (p->length < sizeof p->line)
            p->line[p->length++] = ch;
        else
            p->length = sizeof p->line + 1;
        return WAIT;
    }
    unsigned n = p->length;
    p->length = 0;
    if (n > sizeof p->line)
        return WAIT;
    if (n && p->line[n - 1] == '\r')
        --n;
    if (n == 3 && !memcmp(p->line, "DFU", n))
        return ENTER_DFU;
    if (n == 4 && !memcmp(p->line, "READ", n))
        return READ_CSV;
    return WAIT;
}

#define ROM_REQUEST 0x44465537u

static inline bool requested(uint32_t key, uint32_t check)
{
    return key == ROM_REQUEST && check == ~ROM_REQUEST;
}
