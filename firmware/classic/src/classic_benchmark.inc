/* Shared classic-filter diagnostics, warmup, timing, and output formatting for H743 and F411. */
#ifndef QEMU_DIAGNOSTIC
static uint64_t once(runner_t *r, const trajectory_t *tr)
{
    if (runner_init(r))
        finish(1);
    const real_t (*z)[2] = tr->z;
    const unsigned n = tr->steps;
    uint32_t us = TIM2(0x24);
    barrier();
    uint32_t start = DWT_CYCCNT;
    /* Same as P7 run_once: dispatch outside the loop; diagnostics run separately. */
    if (r->is_mb) {
        if (r->mb_method == M_CLASSIC_OIKF) {
            for (unsigned t = 0; t < n; ++t)
                oikf_step(&r->mb_st, z[t], r->mb_work);
        } else if (r->mb_method == M_CLASSIC_MCKF) {
            for (unsigned t = 0; t < n; ++t)
                mckf_step(&r->mb_st, z[t], r->mb_work);
        } else {
            finish(1);
        }
    } else {
        filt_t *f = &r->filt;
#define RUN(fn, field) for (unsigned t = 0; t < n; ++t) fn(&f->st.field, z[t], f->work)
        if (f->method >= M_EXT_START) {
            RUN(ext_step, ext);
        } else switch (f->method) {
        case M_KF:      RUN(kf_step, kf); break;
        case M_AORKF:   RUN(aorkf_step, aorkf); break;
        case M_SSMKF_S: RUN(ssmkf_s_step, ssmkf); break;
        case M_SWRKF:   RUN(swrkf_step, swrkf); break;
        case M_ASTF:    RUN(astf_step, astf); break;
        case M_RSTKF:   RUN(rstkf_step, rstkf); break;
        default: finish(1);
        }
#undef RUN
    }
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

int visit(runner_t *r, const bench_case_t *item, const trajectory_t *tr)
{
    send(BUILD_TAG ",");
    send(item->name);
    send(",");
    send(tr->name);
    send(",");
    number(tr->steps);
    int32_t init = runner_init(r);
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
        int32_t status = runner_step(r, tr->z[t]);
#ifdef MAC_KIT
        crc = step_crc(crc, r, status);
#endif
        if (status != POLICYKF_OK) {
            send(",NONFINITE,,,,");
#ifdef MAC_KIT
            send(",");
            number(~crc);
#endif
            send("\r\n");
            return 0;
        }
    }
#ifdef QEMU_DIAGNOSTIC
    unsigned warm = 2;
    uint64_t times[7] = {[3] = (uint64_t)CYCLES_PER_US * 10u * tr->steps};
#else
    uint32_t start = TIM2(0x24);
    unsigned warm = 0;
    do {
        once(r, tr);
        ++warm;
    } while (warm < 2 || TIM2(0x24) - start < 300000u);

    uint64_t times[7];
    for (int i = 0; i < 7; ++i)
        times[i] = once(r, tr);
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
