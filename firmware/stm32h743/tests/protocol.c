#include <assert.h>
#include "protocol.h"

static command_t line(parser_t *p, const char *s)
{
    while (*s) assert(feed(p, *s++) == WAIT);
    return feed(p, '\n');
}

int main(void)
{
    parser_t cdc = {0}, uart = {0};
    assert(line(&cdc, "READ") == READ_CSV);
    assert(line(&cdc, "READ\r") == READ_CSV);
    assert(line(&cdc, "xDFU") == WAIT);
    assert(line(&cdc, "DFU ") == WAIT);
    assert(line(&cdc, "DFU\r\r") == WAIT);
    assert(line(&cdc, "dfu") == WAIT);
    assert(line(&cdc, "") == WAIT);
    for (unsigned i = 0; i < 100000; ++i)
        assert(feed(&cdc, 'X') == WAIT);
    assert(line(&cdc, "DFU") == WAIT);
    assert(feed(&cdc, 'D') == WAIT);
    assert(line(&uart, "FU") == WAIT);
    assert(line(&cdc, "FU\r") == ENTER_DFU);
    assert(line(&uart, "DFU") == ENTER_DFU);
    assert(requested(ROM_REQUEST, ~ROM_REQUEST));
    assert(!requested(0, 0));
    for (unsigned i = 0; i < 32; ++i) {
        assert(!requested(ROM_REQUEST ^ (1u << i), ~ROM_REQUEST));
        assert(!requested(ROM_REQUEST, ~ROM_REQUEST ^ (1u << i)));
    }
    return 0;
}
