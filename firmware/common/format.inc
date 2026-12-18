/* Shared integer output and fixed-point decimal formatting for both H7 targets. */
void number(uint64_t n)
{
    char buf[21], *p = buf + sizeof buf;
    *--p = 0;
    do {
        *--p = '0' + n % 10;
        n /= 10;
    } while (n);
    send(p);
}

/* Format 6 decimal places using integers only, avoiding printf float formatting and heap usage. */
static void ratio(uint64_t ticks, unsigned divisor)
{
    uint64_t scaled = (ticks * 1000000u + divisor / 2) / divisor;
    char digits[8] = ".000000";
    for (int i = 6; i > 0; --i) {
        digits[i] += scaled % 10;
        scaled /= 10;
    }
    number(scaled);
    send(digits);
}

static inline void bench_header(void)
{
    send("build,method,track,steps,status,warmup,repeat,cycles_per_step_median,us_per_step_median"
#ifdef MAC_KIT
         ",crc32"
#endif
         "\r\n");
}
