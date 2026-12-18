#ifndef CLASSIC_DATA_H
#define CLASSIC_DATA_H

#include "classic_dispatch.h"
#include "mb_baselines.h"

enum {
    M_CLASSIC_OIKF = 100,
    M_CLASSIC_MCKF = 101
};

typedef struct {
    const char *name;
    unsigned steps;
    double model[FILT_MODEL_LEN];
    const real_t (*z)[2];
} trajectory_t;

typedef struct {
    const char *name;       /* CSV method tag, e.g. KF, OIKF-tuned, SWRKF@YH21 */
    const char *c_method;   /* classic_dispatch method name, or NULL for OIKF/MCKF */
    int mb_kind;            /* 0 = dispatch, MB_KIND_OIKF, MB_KIND_MCKF */
    int npar;               /* length of par[] for tuned VB */
    double par[8];          /* parameters for filt_setup */
    double mb_vals[4];      /* per-trajectory value for OIKF (I) / MCKF (sigma) */
} bench_case_t;

typedef struct {
    int is_mb;
    int mb_method;          /* M_CLASSIC_OIKF or M_CLASSIC_MCKF */
    filt_t filt;
    mb_cfg_t mb_cfg;
    mb_state_t mb_st;
    void *mb_work;
} runner_t;

extern const trajectory_t trajectories[4];
extern const bench_case_t cases[];
extern const unsigned case_count;

void begin(void);
int visit(runner_t *r, const bench_case_t *item, const trajectory_t *tr);
void finish(int status);

static inline int runner_init(runner_t *r)
{
    if (r->is_mb)
        return mb_init(&r->mb_cfg, &r->mb_st, r->mb_work);
    return filt_init(&r->filt);
}

static inline int runner_step(runner_t *r, const real_t z[2])
{
    if (r->is_mb) {
        if (r->mb_method == M_CLASSIC_OIKF)
            return oikf_step(&r->mb_st, z, r->mb_work);
        return mckf_step(&r->mb_st, z, r->mb_work);
    }
    return filt_step(&r->filt, z);
}

static inline void runner_get(const runner_t *r, double x[4], double P[16])
{
    if (r->is_mb) {
        int i, j;
        for (i = 0; i < 4; i++) {
            x[i] = (double)r->mb_st.x[i];
            for (j = 0; j < 4; j++)
                P[4 * i + j] = (double)r->mb_st.P[i][j];
        }
        return;
    }
    filt_get(&r->filt, x, P);
}

#endif /* CLASSIC_DATA_H */
