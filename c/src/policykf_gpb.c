/*
 * policykf_gpb.c -- Static hyperparameter label bank x per-label GPB-L (GPB1 / R-prior)
 *
 * Section-by-section match to policykf/bayes_ref/kernels.py:
 *     gpb_predict          <- _predict
 *     gpb_branch_update    <- _update (expanded for H = [I_2 0], mu = 0)
 *     gpb_step section 2   <- _logsumexp
 *     gpb_step section 4   <- _moments
 *     gpb_step sections 5-6 <- _merge and label pruning at end of gpb_bank
 * Operation order matches the numba reference (numba without fastmath does not reorder FP ops).
 * Two implementation differences leave all floating-point results unchanged:
 *   1. The reference recomputes exp(nlw - lse) four times per candidate in _moments and _merge;
 *      here we compute it once after lse and store it in place in nlw (bit-identical values);
 *   2. Pruned labels and -Inf candidates are looped over in the reference with zero contribution
 *      (adding 0.0 does not alter partial sums or max); here they are skipped directly.
 * Label bank matches prior.build_bank / p_nodes / kappa_nodes / class_log_weights.
 */
#include "policykf_gpb.h"
#include "policykf_kf.h"
#include "policykf_mat.h"

/* float(np.log(2*np.pi)), same double constant as the numba reference */
#define GPB_LOG2PI ((real_t)1.8378770664093453)

/* ============================ Label bank ============================ */

#define GPB_PI 3.141592653589793

int gpb_num_labels(int Kp, int Kk)
{
    int a = Kp * Kk;
    return (a + 1) * (a + 1);
}

long gpb_slots_per_label(int L)
{
    long C = 1;
    int i;
    for (i = 0; i < L; i++)
        C *= GPB_K;
    return C;
}

/* n-point Gauss-Legendre nodes (ascending) and weights on [-1, 1]: Newton to machine precision, mirrored by symmetry */
static void gauss_legendre(int n, double x[], double w[])
{
    int i, j, it;
    for (i = 0; i < (n + 1) / 2; i++) {
        double z = cos(GPB_PI * (i + 0.75) / (n + 0.5)), z1, p1 = 1, p2, p3, pp = 1;
        for (it = 0; it < 100; it++) {
            /* Three-term recurrence for P_n(z) and P_n'(z) */
            p1 = 1;
            p2 = 0;
            for (j = 1; j <= n; j++) {
                p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1);
            z1 = z;
            z = z1 - p1 / pp;
            if (fabs(z - z1) <= 1e-16)
                break;
        }
        if (2 * i + 1 == n)
            z = 0;                       /* Center node for odd n */
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = 2 / ((1 - z * z) * pp * pp);
        w[n - 1 - i] = w[i];
    }
}

/* K-point quadrature on [lo, hi]: linearly mapped nodes and normalized log weights log(w / sum(w)) */
static void quad_nodes(int K, double lo, double hi, double node[], double logw[])
{
    double x[16], w[16], wsum = 0;
    int i;
    gauss_legendre(K, x, w);
    for (i = 0; i < K; i++)
        wsum += w[i];
    for (i = 0; i < K; i++) {
        node[i] = 0.5 * (hi - lo) * x[i] + 0.5 * (hi + lo);
        logw[i] = log(w[i] / wsum);
    }
}

int gpb_bank_build(int Kp, int Kk, gpb_label_t *bank)
{
    /* Class shares in balanced_persistence (F9, F1, F2, F10) and contamination flags per side */
    static const double share[4] = {0.20, 0.05, 0.05, 0.05};
    static const int proc[4] = {0, 0, 1, 1};
    static const int meas[4] = {0, 1, 0, 1};
    double pn[16], pw[16], kn[16], kw[16], cw[4], ssum = 0;
    int a = Kp * Kk, c, j, iq, ir, nq, nr, s = 0;

    if (Kp < 1 || Kk < 1 || Kp > 16 || Kk > 16)
        return -1;

    /* p ~ U[0.01, 0.20]; kappa ~ logU[50, 2000] */
    quad_nodes(Kp, 0.01, 0.20, pn, pw);
    quad_nodes(Kk, log(50.0), log(2000.0), kn, kw);
    for (j = 0; j < Kk; j++)
        kn[j] = exp(kn[j]);

    /* Class log weights log(w / sum(w)) */
    for (c = 0; c < 4; c++)
        ssum += share[c];
    for (c = 0; c < 4; c++)
        cw[c] = log(share[c] / ssum);

    /* Labels: class -> process grid -> measurement grid; continuous index q = i*Kk + j (p outer, kappa inner)
     * takes (p_i, kappa_j, log w_i + log w_j); sides with p=0 have only the uncontaminated branch */
    for (c = 0; c < 4; c++) {
        nq = proc[c] ? a : 1;
        nr = meas[c] ? a : 1;
        for (iq = 0; iq < nq; iq++)
            for (ir = 0; ir < nr; ir++) {
                double pq = proc[c] ? pn[iq / Kk] : 0.0, kq = proc[c] ? kn[iq % Kk] : 1.0;
                double wq = proc[c] ? pw[iq / Kk] + kw[iq % Kk] : 0.0;
                double pr = meas[c] ? pn[ir / Kk] : 0.0, kr = meas[c] ? kn[ir % Kk] : 1.0;
                double wr = meas[c] ? pw[ir / Kk] + kw[ir % Kk] : 0.0;
                gpb_label_t *L = &bank[s++];
                int bq, br;
                for (bq = 0; bq < 2; bq++)
                    for (br = 0; br < 2; br++) {
                        int k = 2 * bq + br;
                        L->sq[k] = (real_t)(bq ? kq : 1.0);
                        L->sr[k] = (real_t)(br ? kr : 1.0);
                        L->lp[k] = (real_t)((bq ? log(pq) : log1p(-pq)) +
                                            (br ? log(pr) : log1p(-pr)));
                    }
                L->lw0 = (real_t)(cw[c] + wq + wr);
            }
    }
    return s;
}

/* ============================ Workspace ============================ */

typedef struct {
    size_t lab, cm, cP, clw, alive, aw, nm, nP, nlw, total;
} gpb_layout_t;

static size_t align64(size_t n)
{
    return (n + 63) & ~(size_t)63;
}

static void gpb_layout(long S, long SC, gpb_layout_t *Lo)
{
    long SCK = SC * GPB_K;
    size_t off = 0;
    Lo->lab = off;   off = align64(off + (size_t)S * sizeof(gpb_label_t));
    Lo->cm = off;    off = align64(off + (size_t)SC * 4 * sizeof(real_t));
    Lo->cP = off;    off = align64(off + (size_t)SC * 16 * sizeof(real_t));
    Lo->clw = off;   off = align64(off + (size_t)SC * sizeof(real_t));
    Lo->aw = off;    off = align64(off + (size_t)SC * sizeof(real_t));
    Lo->alive = off; off = align64(off + (size_t)S);
    Lo->nm = off;    off = align64(off + (size_t)SCK * 4 * sizeof(real_t));
    Lo->nP = off;    off = align64(off + (size_t)SCK * 16 * sizeof(real_t));
    Lo->nlw = off;   off = align64(off + (size_t)SCK * sizeof(real_t));
    Lo->total = off;
}

size_t gpb_work_bytes(const gpb_cfg_t *cfg)
{
    gpb_layout_t Lo;
    long S = gpb_num_labels(cfg->Kp, cfg->Kk);
    gpb_layout(S, S * gpb_slots_per_label(cfg->L), &Lo);
    return Lo.total;
}

/* ============================ Initialization ============================ */

int gpb_init(const gpb_cfg_t *cfg, gpb_state_t *st, void *work)
{
    unsigned char *base = (unsigned char *)work;
    gpb_layout_t Lo;
    long g;
    int s, i, j;

    /* Kernel is specialized for H = [I_2 0] */
    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++)
            if (cfg->m.H[i][j] != ((i == j) ? (real_t)1 : (real_t)0))
                return POLICYKF_ECONFIG;
    if (cfg->Kp < 1 || cfg->Kk < 1 || cfg->Kp > 16 || cfg->Kk > 16 || cfg->L < 0 || cfg->L > 8)
        return POLICYKF_ECONFIG;

    st->cfg = cfg;
    st->S = gpb_num_labels(cfg->Kp, cfg->Kk);
    st->C = (int)gpb_slots_per_label(cfg->L);
    st->SC = (long)st->S * st->C;
    gpb_layout(st->S, st->SC, &Lo);
    st->lab = (gpb_label_t *)(void *)(base + Lo.lab);
    st->cm = (real_t (*)[4])(void *)(base + Lo.cm);
    st->cP = (real_t (*)[4][4])(void *)(base + Lo.cP);
    st->clw = (real_t *)(void *)(base + Lo.clw);
    st->aw = (real_t *)(void *)(base + Lo.aw);
    st->alive = base + Lo.alive;
    st->nm = (real_t (*)[4])(void *)(base + Lo.nm);
    st->nP = (real_t (*)[4][4])(void *)(base + Lo.nP);
    st->nlw = (real_t *)(void *)(base + Lo.nlw);

    /* Label table */
    if (cfg->bank != 0) {
        for (s = 0; s < st->S; s++)
            st->lab[s] = cfg->bank[s];
    } else if (gpb_bank_build(cfg->Kp, cfg->Kk, st->lab) != st->S) {
        return POLICYKF_ECONFIG;
    }

    /* Only slot 0 (all-nominal history) gets prior weight per label, initialized to x0 and P0 */
    for (g = 0; g < st->SC; g++)
        st->clw[g] = REAL_NEG_INF;
    for (s = 0; s < st->S; s++) {
        g = (long)s * st->C;
        st->clw[g] = st->lab[s].lw0;
        for (i = 0; i < 4; i++) {
            st->cm[g][i] = cfg->m.x0[i];
            for (j = 0; j < 4; j++)
                st->cP[g][i][j] = cfg->m.P0[i][j];
        }
        st->alive[s] = 1;
    }

    for (i = 0; i < 4; i++) {
        st->x[i] = cfg->m.x0[i];
        for (j = 0; j < 4; j++)
            st->P[i][j] = cfg->m.P0[i][j];
    }
    st->logZ = 0;
    st->k = 0;
    st->failed = 0;
    st->n_alive = st->S;
    st->n_parent = 0;
    st->n_cand = 0;
    return POLICYKF_OK;
}

/* ============================ Step ============================ */

/* Time update (without Q): mp = F*m, Pp = F*P*F^T */
static void gpb_predict(real_t mp[4], real_t Pp[4][4], const real_t m[4], const real_t P[4][4],
                        const real_t F[4][4])
{
    real_t FP[4][4];
    mat_vec_44(mp, F, m);
    mat_mul_44_44(FP, F, P);
    mat_mul_44_44t(Pp, FP, F);
}

/*
 * Branch measurement update (H = [I_2 0]): P- = Pp + sq*Q0, S = top-left 2x2 of P- + sr*R0.
 * Returns log likelihood log N(z; H x-, S); returns -Inf without writing outputs if S is not PD.
 */
static real_t gpb_branch_update(real_t m_out[4], real_t P_out[4][4], const real_t mp[4],
                                const real_t Pp[4][4], const real_t Q[4][4], real_t sq,
                                const real_t R[2][2], real_t sr, const real_t z[2])
{
    real_t Pk[4][4], s00, s01, s10, s11, det, i00, i01, i10, i11, y0, y1, quad, ll, k0, k1, a;
    int i, j;

    /* Prior covariance P- = Pp + sq*Q0 */
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            Pk[i][j] = Pp[i][j] + sq * Q[i][j];

    /* Innovation covariance S = H P- H^T + sr*R0 and its determinant */
    s00 = Pk[0][0] + sr * R[0][0];
    s01 = Pk[0][1] + sr * R[0][1];
    s10 = Pk[1][0] + sr * R[1][0];
    s11 = Pk[1][1] + sr * R[1][1];
    det = s00 * s11 - s01 * s10;
    POLICYKF_MAC(2);
    if (!(det > 0) || !(s00 > 0))
        return REAL_NEG_INF;

    /* S^-1 */
    i00 = s11 / det;
    i01 = -s01 / det;
    i10 = -s10 / det;
    i11 = s00 / det;

    /* Innovation y = z - H x-, log-likelihood -0.5*y^T S^-1 y - 0.5*log|S| - log(2*pi) */
    y0 = z[0] - mp[0];
    y1 = z[1] - mp[1];
    quad = y0 * (i00 * y0 + i01 * y1) + y1 * (i10 * y0 + i11 * y1);
    ll = -(real_t)0.5 * quad - (real_t)0.5 * real_log(det) - GPB_LOG2PI;

    /* Gain K = P- H^T S^-1 (row-wise k0, k1), x = x- + K y, P = P- - K H P- */
    for (i = 0; i < 4; i++) {
        k0 = Pk[i][0] * i00 + Pk[i][1] * i10;
        k1 = Pk[i][0] * i01 + Pk[i][1] * i11;
        m_out[i] = mp[i] + k0 * y0 + k1 * y1;
        for (j = 0; j < 4; j++)
            P_out[i][j] = Pk[i][j] - (k0 * Pk[0][j] + k1 * Pk[1][j]);
    }

    /* Symmetrize */
    for (i = 0; i < 4; i++)
        for (j = i + 1; j < 4; j++) {
            a = (real_t)0.5 * (P_out[i][j] + P_out[j][i]);
            P_out[i][j] = a;
            P_out[j][i] = a;
        }
    POLICYKF_MAC(6 + 16 + 8 + 32);
    return ll;
}

static void gpb_fill_nan(gpb_state_t *st)
{
    int i, j;
    for (i = 0; i < 4; i++) {
        st->x[i] = REAL_NAN;
        for (j = 0; j < 4; j++)
            st->P[i][j] = REAL_NAN;
    }
}

int gpb_step(gpb_state_t *st, const real_t z[2], void *work)
{
    const cv_model_t *m = &st->cfg->m;
    const int S = st->S, C = st->C;
    const long CK = (long)C * GPB_K;
    real_t mp[4], Pp[4][4], ll, mx, ssum, lse, wsum, e, w, da, tot;
    long g, g0, c, c0, d;
    int s, j, k, a, b, r;
    (void)work;

    if (st->failed) {
        gpb_fill_nan(st);
        st->k++;
        return POLICYKF_NONFINITE;
    }

    /* ---- 1. Expand: predict live parent slots, update per branch; log weight = slot + branch + ll ---- */
    st->n_parent = 0;
    st->n_cand = 0;
    for (s = 0; s < S; s++) {
        const gpb_label_t *lab = &st->lab[s];
        if (!st->alive[s])
            continue;
        for (j = 0; j < C; j++) {
            g = (long)s * C + j;
            for (k = 0; k < GPB_K; k++)
                st->nlw[g * GPB_K + k] = REAL_NEG_INF;
            if (st->clw[g] == REAL_NEG_INF)
                continue;
            gpb_predict(mp, Pp, st->cm[g], st->cP[g], m->F);
            st->n_parent++;
            for (k = 0; k < GPB_K; k++) {
                if (lab->lp[k] == REAL_NEG_INF)
                    continue;
                c = g * GPB_K + k;
                ll = gpb_branch_update(st->nm[c], st->nP[c], mp, Pp, m->Q, lab->sq[k], m->R,
                                       lab->sr[k], z);
                st->nlw[c] = st->clw[g] + lab->lp[k] + ll;
                st->n_cand++;
            }
        }
    }

    /* ---- 2. Step evidence lse = log sum exp(nlw) (matching _logsumexp) ---- */
    mx = REAL_NEG_INF;
    for (s = 0; s < S; s++) {
        if (!st->alive[s])
            continue;
        c0 = (long)s * CK;
        for (c = c0; c < c0 + CK; c++)
            if (st->nlw[c] > mx)
                mx = st->nlw[c];
    }
    if (mx == REAL_NEG_INF) {
        lse = REAL_NEG_INF;
    } else {
        ssum = 0;
        for (s = 0; s < S; s++) {
            if (!st->alive[s])
                continue;
            c0 = (long)s * CK;
            for (c = c0; c < c0 + CK; c++)
                ssum += real_exp(st->nlw[c] - mx);
        }
        lse = mx + real_log(ssum);
    }
    if (lse == REAL_NEG_INF || !isfinite(lse)) {
        /* Matches numba _fail: output NaN on this and all subsequent steps */
        st->failed = 1;
        st->logZ = REAL_NEG_INF;
        gpb_fill_nan(st);
        st->k++;
        return POLICYKF_NONFINITE;
    }
    st->logZ += lse;

    /* ---- 3. Normalized candidate weights e = exp(nlw - lse), stored in place in nlw ---- */
    wsum = 0;
    for (s = 0; s < S; s++) {
        if (!st->alive[s])
            continue;
        c0 = (long)s * CK;
        for (c = c0; c < c0 + CK; c++) {
            e = real_exp(st->nlw[c] - lse);
            st->nlw[c] = e;
            wsum += e;
        }
    }

    /* ---- 4. Mixture moments: x = sum w m, P = sum w (P + (m-x)(m-x)^T), w = e/sum(e) (_moments) ---- */
    for (a = 0; a < 4; a++) {
        st->x[a] = 0;
        for (b = 0; b < 4; b++)
            st->P[a][b] = 0;
    }
    for (s = 0; s < S; s++) {
        if (!st->alive[s])
            continue;
        c0 = (long)s * CK;
        for (c = c0; c < c0 + CK; c++) {
            w = st->nlw[c] / wsum;
            if (w == 0)
                continue;
            for (a = 0; a < 4; a++)
                st->x[a] += w * st->nm[c][a];
            POLICYKF_MAC(4);
        }
    }
    for (s = 0; s < S; s++) {
        if (!st->alive[s])
            continue;
        c0 = (long)s * CK;
        for (c = c0; c < c0 + CK; c++) {
            w = st->nlw[c] / wsum;
            if (w == 0)
                continue;
            for (a = 0; a < 4; a++) {
                da = st->nm[c][a] - st->x[a];
                for (b = 0; b < 4; b++)
                    st->P[a][b] += w * (st->nP[c][a][b] + da * (st->nm[c][b] - st->x[b]));
            }
            POLICYKF_MAC(32);
        }
    }

    /* ---- 5. GPB-L merge: candidate (j,k) merges into slot (j*4 + k) mod C (matching _merge) ---- */
    /* ---- 6. Label pruning: permanently prune labels with total mass < prune_rel ---- */
    st->n_alive = 0;
    for (s = 0; s < S; s++) {
        if (!st->alive[s])
            continue;
        g0 = (long)s * C;
        for (r = 0; r < C; r++) {
            g = g0 + r;
            st->aw[g] = 0;
            st->clw[g] = REAL_NEG_INF;
            for (a = 0; a < 4; a++) {
                st->cm[g][a] = 0;
                for (b = 0; b < 4; b++)
                    st->cP[g][a][b] = 0;
            }
        }
        /* Weights and means */
        for (j = 0; j < C; j++)
            for (k = 0; k < GPB_K; k++) {
                c = (g0 + j) * GPB_K + k;
                e = st->nlw[c];
                if (e == 0)
                    continue;
                d = g0 + (j * GPB_K + k) % C;
                st->aw[d] += e;
                for (a = 0; a < 4; a++)
                    st->cm[d][a] += e * st->nm[c][a];
                POLICYKF_MAC(4);
            }
        for (r = 0; r < C; r++) {
            g = g0 + r;
            if (st->aw[g] > 0)
                for (a = 0; a < 4; a++)
                    st->cm[g][a] /= st->aw[g];
        }
        /* Covariances (including spread-of-means term) */
        for (j = 0; j < C; j++)
            for (k = 0; k < GPB_K; k++) {
                c = (g0 + j) * GPB_K + k;
                e = st->nlw[c];
                if (e == 0)
                    continue;
                d = g0 + (j * GPB_K + k) % C;
                for (a = 0; a < 4; a++) {
                    da = st->nm[c][a] - st->cm[d][a];
                    for (b = 0; b < 4; b++)
                        st->cP[d][a][b] += e * (st->nP[c][a][b] + da * (st->nm[c][b] - st->cm[d][b]));
                }
                POLICYKF_MAC(32);
            }
        tot = 0;
        for (r = 0; r < C; r++) {
            g = g0 + r;
            if (st->aw[g] > 0) {
                for (a = 0; a < 4; a++)
                    for (b = 0; b < 4; b++)
                        st->cP[g][a][b] /= st->aw[g];
                for (a = 0; a < 4; a++)
                    for (b = a + 1; b < 4; b++) {
                        real_t v = (real_t)0.5 * (st->cP[g][a][b] + st->cP[g][b][a]);
                        st->cP[g][a][b] = v;
                        st->cP[g][b][a] = v;
                    }
                st->clw[g] = real_log(st->aw[g]);
            }
            tot += st->aw[g];
        }
        /* Label pruning */
        if (tot < st->cfg->prune_rel) {
            st->alive[s] = 0;
            for (r = 0; r < C; r++)
                st->clw[g0 + r] = REAL_NEG_INF;
        } else {
            st->n_alive++;
        }
    }

    st->k++;
    return kf_all_finite(st->x, st->P) ? POLICYKF_OK : POLICYKF_NONFINITE;
}
