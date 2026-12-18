/*
 * policykf_gpb.h -- Static hyperparameter label bank x per-label GPB-L (shared kernel for GPB1 and R-prior)
 *
 * Reference: gpb_bank (numba) in policykf/bayes_ref/kernels.py and build_bank in prior.py.
 *   GPB1     : Kp=3, Kk=3, L=1 (deployable multi-model filter)
 *   R-prior  : Kp=5, Kk=5, L=4 (GPB-L Bayesian reference)
 *
 * Model: each label s = (class, p_q, kappa_q, p_r, kappa_r) is fixed over time; at each step
 * every label has 4 branches k = 2*i_q + i_r, where i=1 scales that side's full covariance by
 * kappa (Q = sq*Q0, R = sr*R0).
 * Class F9 has p=0 on both sides (1 active branch), F1 on measurement only, F2 on process only
 * (2 active branches), and F10 on both sides (4 active branches).
 * Number of labels S = (Kp*Kk + 1)^2; each label keeps C = 4^L slots indexed by recent L-step
 * branch history. Each step expands every slot across 4 branches into candidates, then merges
 * back into C slots by recent L-step history (moment-preserving). Labels with total mass < prune_rel
 * are permanently pruned. Output is the mixture mean and covariance across all candidates.
 *
 * The kernel is specialized for H = [I_2 0] (matching the numba reference); init validates H.
 *
 * Workspace: GPB's work buffer also stores persistent hypothesis slots belonging to this instance
 * and must not be reused by another instance between steps. Size is gpb_work_bytes(cfg)
 * (see README: ~0.3 MB for GPB1, ~150 MB for R-prior in FP64).
 */
#ifndef POLICYKF_GPB_H
#define POLICYKF_GPB_H

#include <stddef.h>
#include "policykf_model.h"

#define GPB_K 4             /* Branches per label */

/* Static hyperparameter label: Q0/R0 scales and log probabilities for 4 branches, plus prior log weight */
typedef struct {
    real_t sq[GPB_K];       /* Process noise multiplier for branch k (Q = sq*Q0) */
    real_t sr[GPB_K];       /* Measurement noise multiplier for branch k (R = sr*R0) */
    real_t lp[GPB_K];       /* Log probability of branch k (-Inf for impossible branches) */
    real_t lw0;             /* Prior log weight of the label */
} gpb_label_t;

typedef struct {
    cv_model_t m;           /* H must be [I_2 0] */
    int Kp, Kk;             /* Gauss-Legendre points for p~U[0.01,0.20] and kappa~logU[50,2000] */
    int L;                  /* Recent branch history length used for merging */
    real_t prune_rel;       /* Label pruning threshold (reference: 1e-16) */
    const gpb_label_t *bank;/* Optional external label table (S entries); if NULL, init builds from Kp/Kk */
} gpb_cfg_t;

typedef struct {
    const gpb_cfg_t *cfg;
    int S;                  /* Number of labels (Kp*Kk + 1)^2 */
    int C;                  /* Slots per label 4^L */
    long SC;                /* Total slots S*C (total candidates 4*S*C) */
    /* Pointers into caller-provided workspace */
    gpb_label_t *lab;       /* Label table (S entries) */
    real_t (*cm)[4];        /* Slot means (persistent) */
    real_t (*cP)[4][4];     /* Slot covariances (persistent) */
    real_t *clw;            /* Slot log weights (persistent); -Inf marks empty slot */
    unsigned char *alive;   /* Label alive flags (persistent) */
    real_t *aw;             /* Slot weights during merging */
    real_t (*nm)[4];        /* Candidate means (overwritten each step) */
    real_t (*nP)[4][4];     /* Candidate covariances */
    real_t *nlw;            /* Candidate log weights; overwritten in place with exp(nlw - lse) after total evidence */
    /* Outputs */
    real_t x[4];            /* Mixture posterior mean */
    real_t P[4][4];         /* Mixture posterior covariance */
    real_t logZ;            /* Cumulative log evidence */
    long k;                 /* Steps processed */
    int failed;             /* Set to 1 once total evidence is non-finite; outputs NaN thereafter (matching numba _fail) */
    /* Per-step diagnostics */
    int n_alive;            /* Number of surviving labels */
    long n_parent;          /* Number of parent slots expanded */
    long n_cand;            /* Number of active candidates */
} gpb_state_t;

int    gpb_num_labels(int Kp, int Kk);
long   gpb_slots_per_label(int L);
size_t gpb_work_bytes(const gpb_cfg_t *cfg);

/* Build label bank matching prior.build_bank (computed in double then cast to real_t); returns label count */
int gpb_bank_build(int Kp, int Kk, gpb_label_t *bank);

int gpb_init(const gpb_cfg_t *cfg, gpb_state_t *st, void *work);
int gpb_step(gpb_state_t *st, const real_t z[2], void *work);

#endif /* POLICYKF_GPB_H */
