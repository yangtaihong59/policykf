#ifndef MCU_H753_DATA_H
#define MCU_H753_DATA_H

#include "policykf_dispatch.h"

typedef struct {
    const char *name;
    unsigned steps;
    double model[FILT_MODEL_LEN];
    const real_t (*z)[2];
} trajectory_t;

typedef struct {
    const char *name;
    const policykf_net_t *net;
} bench_case_t;

extern const trajectory_t trajectories[4];
extern const bench_case_t cases[];
extern const unsigned case_count;

void begin(void);
int visit(filt_t *f, const bench_case_t *item, const trajectory_t *tr);
void finish(int status);

#endif
