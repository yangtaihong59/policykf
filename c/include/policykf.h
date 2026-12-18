/*
 * policykf.h -- C implementation for PolicyKF: baseline filters (C1) and PolicyKF inference (C2)
 *
 * Unified interface (where xxx is kf / gpb / aorkf / ssmkf_s / swrkf / astf / rstkf / policykf):
 *     xxx_default(&cfg, &model);             Author defaults (GPB has no default helper; set Kp/Kk/L directly)
 *     size_t n = xxx_work_bytes(&cfg);       Caller provides n bytes of workspace, at least 8-byte aligned
 *     xxx_init(&cfg, &st, work);             cfg must remain valid during filtering (state stores only a pointer)
 *     xxx_step(&st, z, work);                Called once per measurement step; outputs st.x[4], st.P[4][4]
 * For PolicyKF, first load weights into a caller buffer via policykf_net_load (see policykf_net.h)
 * and point cfg.net to it.
 * Step functions do no dynamic allocation and use no writable globals or static locals;
 * multiple instances can run concurrently with separate state and work buffers.
 * Except for GPB, work is per-step scratch; GPB's work holds persistent hypothesis slots owned by the instance.
 */
#ifndef POLICYKF_H
#define POLICYKF_H

#include "policykf_real.h"
#include "policykf_model.h"
#include "policykf_kf.h"
#include "policykf_gpb.h"
#include "policykf_aorkf.h"
#include "policykf_ssmkf.h"
#include "policykf_swrkf.h"
#include "policykf_astf.h"
#include "policykf_rstkf.h"
#include "policykf_net.h"
#include "policykf_learned.h"

#endif /* POLICYKF_H */
