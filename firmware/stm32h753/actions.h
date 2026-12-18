/* Shared field order for trace and on-board digest. Mixed mode records actual KF actions to avoid cross-precision memcpy. */
#ifndef MCU_ACTIONS_H
#define MCU_ACTIONS_H
#include <string.h>
#include "data.h"

static inline void trace_actions(real_t *row, const filt_t *f)
{
#ifdef POLICYKF_NET_FLOAT
    const policykf_state_t *st = &f->st.policykf;
    for (int j = 0; j < 2; ++j) {
        row[20 + j] = st->lam[j];
        row[22 + j] = st->alpha[j];
        row[24 + j] = st->b[j];
        row[26 + j] = st->s[j];
        row[28 + j] = st->log_gamma[j];
    }
#else
    const policykf_net_out_t *a = &((policykf_work_t *)f->work)->out;
    memcpy(row + 20, a->log_lam, sizeof a->log_lam);
    memcpy(row + 22, a->log_alpha, sizeof a->log_alpha);
    memcpy(row + 24, a->db_unit, sizeof a->db_unit);
    memcpy(row + 26, a->log_s, sizeof a->log_s);
    memcpy(row + 28, a->log_gamma, sizeof a->log_gamma);
#endif
}
#endif
