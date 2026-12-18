#ifndef POLICYKF_MB_H
#define POLICYKF_MB_H

#include <stddef.h>
#include "policykf_kf.h"

#define MB_KIND_OIKF 1
#define MB_KIND_MCKF 3

typedef struct {
    cv_model_t m;
    int kind;       /* MB_KIND_OIKF or MB_KIND_MCKF */
    real_t value;   /* OIKF: I (updates); MCKF: sigma */
    real_t tol;     /* MCKF: convergence tol (1e-6) */
    int cap;        /* MCKF: max iterations (1000) */
} mb_cfg_t;

typedef struct {
    const mb_cfg_t *cfg;
    real_t x[4];
    real_t P[4][4];
    real_t Br[4][4];
    real_t Bri[4][4];
    real_t Hw[2][4];
    int last_iter;
} mb_state_t;

typedef struct {
    real_t xp[4];
    real_t Pp[4][4];
    real_t FP[4][4];
    kf_tmp_t kf;
} mb_work_t;

int mb_init(const mb_cfg_t *cfg, mb_state_t *st, void *work);
int oikf_step(mb_state_t *st, const real_t z[2], void *work);
int mckf_step(mb_state_t *st, const real_t z[2], void *work);

#endif /* POLICYKF_MB_H */
