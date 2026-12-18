/* Shared diagnostics, warmup, timing, and output formatting for both H7 targets. */
#ifndef QEMU_DIAGNOSTIC
static uint64_t once(filt_t *f, const trajectory_t *tr)
{
    if (filt_init(f))
        finish(1);
    const real_t (*z)[2] = tr->z;
    const unsigned n = tr->steps;
    uint32_t us = TIM2(0x24);
    barrier();
    uint32_t start = DWT_CYCCNT;
    /* Same as P7 run_once: dispatch outside the loop; diagnostics run separately. */
#define RUN(fn, field) for (unsigned t = 0; t < n; ++t) fn(&f->st.field, z[t], f->work)
    if (f->method >= M_EXT_START) {
        RUN(ext_step, ext);
    } else switch (f->method) {
    case M_POLICYKF:    RUN(policykf_step, policykf); break;
    case M_AORKF:   RUN(aorkf_step, aorkf); break;
    case M_SSMKF_S: RUN(ssmkf_s_step, ssmkf); break;
    case M_SWRKF:   RUN(swrkf_step, swrkf); break;
    case M_ASTF:    RUN(astf_step, astf); break;
    case M_RSTKF:   RUN(rstkf_step, rstkf); break;
    default: finish(1);
    }
#undef RUN
    barrier();
    uint32_t lo = DWT_CYCCNT - start;
    /* Read CYCCNT only twice per trajectory. TIM2 only resolves upper bits; one pass must be shorter than 2^32 us. */
    uint64_t coarse = (uint64_t)(TIM2(0x24) - us) * CYCLES_PER_US;
    uint64_t wraps = (coarse + (1ULL << 31) - lo) >> 32;
    uint64_t ticks = (wraps << 32) + lo;
    if (!ticks || (ticks > coarse ? ticks - coarse : coarse - ticks) > 10 * CYCLES_PER_US)
        finish(1);
    return ticks;
}

#endif

int visit(filt_t *f, const bench_case_t *item, const trajectory_t *tr)
{
#ifdef POLICYKF_FIXED_BUILD_LABEL
    /* v4 placement names vary in length; keep subsequent Flash constant addresses aligned across comparison images. */
    static const char label[32] = BUILD_TAG ",";
    send(label);
#else
    send(BUILD_TAG ",");
#endif
    send(item->name);
    send(",");
    send(tr->name);
    send(",");
    number(tr->steps);
    int32_t init = filt_init(f);
#ifdef MAC_KIT
    uint32_t crc = crc_bytes(UINT32_MAX, &init, sizeof init);
#endif
    if (init) {
        send(",ECONFIG,,,,");
#ifdef MAC_KIT
        send(",");
        number(~crc);
#endif
        send("\r\n");
        return 0;
    }
    for (unsigned t = 0; t < tr->steps; ++t) {
        int32_t status = filt_step(f, tr->z[t]);
#ifdef MAC_KIT
        crc = step_crc(crc, f, status);
#endif
        if (status != POLICYKF_OK) {
            send(",NONFINITE,,,,\r\n");
            return 0;
        }
    }
#ifdef QEMU_DIAGNOSTIC
    /* AN500 only validates the diagnostic pass, buffers, and CSV; fixed placeholder values do not enter expected files. */
    unsigned warm = 2;
    uint64_t times[7] = {[3] = 4800u * tr->steps};
#else
    uint32_t start = TIM2(0x24);
    unsigned warm = 0;
    do {
        once(f, tr);
        ++warm;
    } while (warm < 2 || TIM2(0x24) - start < 300000u);

    uint64_t times[7];
    for (int i = 0; i < 7; ++i)
        times[i] = once(f, tr);
    for (int i = 1; i < 7; ++i) {
        uint64_t value = times[i];
        int j = i;
        while (j && times[j - 1] > value) {
            times[j] = times[j - 1];
            --j;
        }
        times[j] = value;
    }
#endif
    send(",OK,");
    number(warm);
    send(",7,");
    ratio(times[3], tr->steps);
    send(",");
    ratio(times[3], tr->steps * CYCLES_PER_US);
#ifdef MAC_KIT
    send(",");
    number(~crc);
#endif
    send("\r\n");
    return 0;
}
