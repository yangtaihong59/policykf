#ifndef CLASSIC_DIGEST_H
#define CLASSIC_DIGEST_H

#include <stdint.h>
#include "classic_data.h"

static uint32_t crc_bytes(uint32_t crc, const void *data, unsigned size)
{
    const unsigned char *p = data;
    while (size--) {
        crc ^= *p++;
        for (unsigned i = 0; i < 8; ++i)
            crc = (crc >> 1) ^ ((0u - (crc & 1u)) & 0xedb88320u);
    }
    return crc;
}

static uint32_t step_crc(uint32_t crc, const runner_t *r, int32_t status)
{
    double x[4], P[16];
    real_t row[20];
    runner_get(r, x, P);
    for (unsigned i = 0; i < 4; ++i)
        row[i] = (real_t)x[i];
    for (unsigned i = 0; i < 16; ++i)
        row[i + 4] = (real_t)P[i];
    crc = crc_bytes(crc, &status, sizeof status);
    return crc_bytes(crc, row, 20 * sizeof(real_t));
}

#endif /* CLASSIC_DIGEST_H */
