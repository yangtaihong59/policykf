"""General switching linear-Gaussian model (GSM) kernels: static label bank x per-label Markov mode chain.

Used for temporally correlated noise families (temporal-noise-confirmation-contract.md):
    * State dim n <= 6 (colored measurement noise uses augmented state x_tilde = [x; v] with R = 0).
    * Each label s has its own F_s, mode covariances Qm[s,k], Rm[s,k], per-step scales qsc[s,t],
      rsc[s,t], per-step transitions logA[s,t,j,k] (previous mode j -> current mode k), and initial
      distribution logpi0[s,k].
    * i.i.d. mixtures are the special case with identical rows in logA; deterministic schedules are K=1.

GPB-L: keeps K^L last-L mode-history slots per label and moment-matches by history after expansion
(for L >= 1, last mode = slot % K for Markov transitions). RBPF: particles carry a fixed label and
current mode, sample modes from the optimal proposal, and output pre-sampling RB-weighted moments.
Measurements follow z = Hm * x_tilde + r using the same KF update formulas as author kf.m.
"""

from __future__ import annotations

import numba as nb
import numpy as np

LOG2PI = float(np.log(2.0 * np.pi))
NEG_INF = -np.inf


@nb.njit(cache=True)
def _pred(n, m, P, F, mp, Pp, tmp):
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += F[i, j] * m[j]
        mp[i] = s
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += F[i, k] * P[k, j]
            tmp[i, j] = s
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += tmp[i, k] * F[j, k]
            Pp[i, j] = s


@nb.njit(cache=True)
def _upd(n, mp, Pp, Q, sq, R, sr, Hm, z0, z1, m_out, P_out, Pk, PH):
    """P^- = Pp + sq*Q; S = Hm P^- Hm^T + sr*R; returns log-likelihood, or -inf if non-PD."""
    for i in range(n):
        for j in range(n):
            Pk[i, j] = Pp[i, j] + sq * Q[i, j]
    # PH = P⁻ Hmᵀ  [n,2]
    for i in range(n):
        a0 = 0.0
        a1 = 0.0
        for k in range(n):
            a0 += Pk[i, k] * Hm[0, k]
            a1 += Pk[i, k] * Hm[1, k]
        PH[i, 0] = a0
        PH[i, 1] = a1
    s00 = sr * R[0, 0]
    s01 = sr * R[0, 1]
    s10 = sr * R[1, 0]
    s11 = sr * R[1, 1]
    for k in range(n):
        s00 += Hm[0, k] * PH[k, 0]
        s01 += Hm[0, k] * PH[k, 1]
        s10 += Hm[1, k] * PH[k, 0]
        s11 += Hm[1, k] * PH[k, 1]
    det = s00 * s11 - s01 * s10
    if not (det > 0.0) or not (s00 > 0.0):
        return NEG_INF
    i00 = s11 / det
    i01 = -s01 / det
    i10 = -s10 / det
    i11 = s00 / det
    hm0 = 0.0
    hm1 = 0.0
    for k in range(n):
        hm0 += Hm[0, k] * mp[k]
        hm1 += Hm[1, k] * mp[k]
    y0 = z0 - hm0
    y1 = z1 - hm1
    quad = y0 * (i00 * y0 + i01 * y1) + y1 * (i10 * y0 + i11 * y1)
    ll = -0.5 * quad - 0.5 * np.log(det) - LOG2PI
    # HP = Hm P^- = PH^T (P^- is symmetric)
    for i in range(n):
        k0 = PH[i, 0] * i00 + PH[i, 1] * i10
        k1 = PH[i, 0] * i01 + PH[i, 1] * i11
        m_out[i] = mp[i] + k0 * y0 + k1 * y1
        for j in range(n):
            P_out[i, j] = Pk[i, j] - (k0 * PH[j, 0] + k1 * PH[j, 1])
    for i in range(n):
        for j in range(i + 1, n):
            a = 0.5 * (P_out[i, j] + P_out[j, i])
            P_out[i, j] = a
            P_out[j, i] = a
    return ll


@nb.njit(cache=True)
def _lse(v, n):
    mx = NEG_INF
    for i in range(n):
        if v[i] > mx:
            mx = v[i]
    if mx == NEG_INF:
        return NEG_INF
    s = 0.0
    for i in range(n):
        s += np.exp(v[i] - mx)
    return mx + np.log(s)


@nb.njit(cache=True)
def _moments(n, ms, Ps, lw, cnt, g, out_x, out_P, t):
    for a in range(n):
        out_x[t, a] = 0.0
        for b in range(n):
            out_P[t, a, b] = 0.0
    for i in range(cnt):
        if lw[i] == NEG_INF:
            continue
        w = np.exp(lw[i] - g)
        for a in range(n):
            out_x[t, a] += w * ms[i, a]
    for i in range(cnt):
        if lw[i] == NEG_INF:
            continue
        w = np.exp(lw[i] - g)
        for a in range(n):
            da = ms[i, a] - out_x[t, a]
            for b in range(n):
                out_P[t, a, b] += w * (Ps[i, a, b] + da * (ms[i, b] - out_x[t, b]))


@nb.njit(cache=True)
def _fail(out_x, out_P, t):
    for k in range(t, out_x.shape[0]):
        out_x[k, :] = np.nan
        out_P[k, :, :] = np.nan


@nb.njit(cache=True)
def gsm_gpb(
    z,
    x0,
    P0,
    F,
    Hm,
    Qm,
    Rm,
    qsc,
    rsc,
    logA,
    logpi0,
    lw0,
    L,
    prune_rel,
    out_x,
    out_P,
    out_alive,
    out_logz,
):
    """GPB-L label bank. F:[S,n,n] Qm:[S,K,n,n] Rm:[S,K,2,2] qsc/rsc:[S,T] logA:[S,T,K,K]
    logpi0:[S,K] lw0:[S]. Requires L >= 1 when K > 1. Returns log-evidence; out_logz[t] records
    cumulative log-evidence up to step t (skipped when length is 0) for combining different-dim
    sub-banks by marginal likelihood in the family-unknown library."""
    T = z.shape[0]
    S = Qm.shape[0]
    K = Qm.shape[1]
    n = x0.shape[0]
    C = 1
    for _ in range(L):
        C *= K
    SC = S * C
    cm = np.zeros((SC, n))
    cP = np.zeros((SC, n, n))
    clw = np.full(SC, NEG_INF)
    aw = np.zeros(SC)
    alive = np.ones(S, dtype=np.bool_)
    for s in range(S):
        clw[s * C] = lw0[s]
        cm[s * C, :] = x0
        cP[s * C, :, :] = P0
    NB = SC * K
    nm = np.zeros((NB, n))
    nP = np.zeros((NB, n, n))
    nlw = np.full(NB, NEG_INF)
    keys = np.zeros(NB, dtype=np.int64)
    mp = np.empty(n)
    Pp = np.empty((n, n))
    tmp = np.empty((n, n))
    Pk = np.empty((n, n))
    PH = np.empty((n, 2))
    logZ = 0.0
    for t in range(T):
        for c in range(NB):
            nlw[c] = NEG_INF
        for s in range(S):
            if not alive[s]:
                continue
            base = s * C
            for j in range(C):
                g = base + j
                if clw[g] == NEG_INF:
                    continue
                _pred(n, cm[g], cP[g], F[s], mp, Pp, tmp)
                prev = j % K
                for k in range(K):
                    lp = logpi0[s, k] if t == 0 else logA[s, t, prev, k]
                    if lp == NEG_INF:
                        continue
                    c = g * K + k
                    ll = _upd(
                        n,
                        mp,
                        Pp,
                        Qm[s, k],
                        qsc[s, t],
                        Rm[s, k],
                        rsc[s, t],
                        Hm,
                        z[t, 0],
                        z[t, 1],
                        nm[c],
                        nP[c],
                        Pk,
                        PH,
                    )
                    if ll == NEG_INF:
                        continue
                    nlw[c] = clw[g] + lp + ll
                    keys[c] = base + (j * K + k) % C
        lse = _lse(nlw, NB)
        if lse == NEG_INF or not np.isfinite(lse):
            _fail(out_x, out_P, t)
            return NEG_INF
        logZ += lse
        if out_logz.shape[0] > 0:
            out_logz[t] = logZ
        _moments(n, nm, nP, nlw, NB, lse, out_x, out_P, t)
        # Merge by key
        for q in range(SC):
            aw[q] = 0.0
            clw[q] = NEG_INF
            cm[q, :] = 0.0
            cP[q, :, :] = 0.0
        for c in range(NB):
            if nlw[c] == NEG_INF:
                continue
            w = np.exp(nlw[c] - lse)
            if w == 0.0:
                continue
            q = keys[c]
            aw[q] += w
            for a in range(n):
                cm[q, a] += w * nm[c, a]
        for q in range(SC):
            if aw[q] > 0.0:
                for a in range(n):
                    cm[q, a] /= aw[q]
        for c in range(NB):
            if nlw[c] == NEG_INF:
                continue
            w = np.exp(nlw[c] - lse)
            if w == 0.0:
                continue
            q = keys[c]
            for a in range(n):
                da = nm[c, a] - cm[q, a]
                for b in range(n):
                    cP[q, a, b] += w * (nP[c, a, b] + da * (nm[c, b] - cm[q, b]))
        for q in range(SC):
            if aw[q] > 0.0:
                for a in range(n):
                    for b in range(n):
                        cP[q, a, b] /= aw[q]
                for a in range(n):
                    for b in range(a + 1, n):
                        v = 0.5 * (cP[q, a, b] + cP[q, b, a])
                        cP[q, a, b] = v
                        cP[q, b, a] = v
                clw[q] = np.log(aw[q])
        na = 0
        for s in range(S):
            if not alive[s]:
                continue
            tot = 0.0
            for j in range(C):
                tot += aw[s * C + j]
            if tot < prune_rel:
                alive[s] = False
                for j in range(C):
                    clw[s * C + j] = NEG_INF
            else:
                na += 1
        out_alive[t] = na
    return logZ


@nb.njit(cache=True)
def _systematic(lw, N, idx):
    w = np.empty(N)
    s = 0.0
    for i in range(N):
        w[i] = np.exp(lw[i])
        s += w[i]
    u = np.random.random() / N
    c = w[0] / s
    j = 0
    for i in range(N):
        target = u + i / N
        while target > c and j < N - 1:
            j += 1
            c += w[j] / s
        idx[i] = j


@nb.njit(cache=True)
def gsm_rbpf(
    z, x0, P0, F, Hm, Qm, Rm, qsc, rsc, logA, logpi0, lw0, N, seed, ess_frac, out_x, out_P
):
    """RBPF label bank: stratified allocation of particles to labels by prior (largest remainder), fixed label per particle, optimal mode proposal."""
    np.random.seed(seed)
    T = z.shape[0]
    S = Qm.shape[0]
    K = Qm.shape[1]
    n = x0.shape[0]
    # Stratified assignment of particles to labels
    lab = np.zeros(N, dtype=np.int64)
    mx = np.max(lw0)
    w0 = np.exp(lw0 - mx)
    w0 = w0 / w0.sum()
    cnt = np.floor(w0 * N).astype(np.int64)
    rem = w0 * N - cnt
    left = N - cnt.sum()
    order = np.argsort(-rem)
    for i in range(left):
        cnt[order[i]] += 1
    pos = 0
    for s in range(S):
        for _ in range(cnt[s]):
            lab[pos] = s
            pos += 1
    # Correct discretization error in particle allocation via importance weights: w proportional to prior / allocated_freq
    plw = np.empty(N)
    for i in range(N):
        plw[i] = np.log(w0[lab[i]]) - np.log(cnt[lab[i]] / N)
    g0 = _lse(plw, N)
    for i in range(N):
        plw[i] -= g0
    mode = np.full(N, -1, dtype=np.int64)
    pm = np.zeros((N, n))
    pP = np.zeros((N, n, n))
    for i in range(N):
        pm[i, :] = x0
        pP[i, :, :] = P0
    bm = np.zeros((N * K, n))
    bP = np.zeros((N * K, n, n))
    ba = np.full(N * K, NEG_INF)
    blw = np.full(N * K, NEG_INF)
    mp = np.empty(n)
    Pp = np.empty((n, n))
    tmp = np.empty((n, n))
    Pk = np.empty((n, n))
    PH = np.empty((n, 2))
    li = np.empty(N)
    idx = np.empty(N, dtype=np.int64)
    qm = np.empty((N, n))
    qP = np.empty((N, n, n))
    ql = np.empty(N, dtype=np.int64)
    qmode = np.empty(N, dtype=np.int64)
    for t in range(T):
        for i in range(N):
            s = lab[i]
            _pred(n, pm[i], pP[i], F[s], mp, Pp, tmp)
            for k in range(K):
                c = i * K + k
                lp = logpi0[s, k] if t == 0 else logA[s, t, mode[i], k]
                ba[c] = NEG_INF
                if lp == NEG_INF:
                    continue
                ll = _upd(
                    n,
                    mp,
                    Pp,
                    Qm[s, k],
                    qsc[s, t],
                    Rm[s, k],
                    rsc[s, t],
                    Hm,
                    z[t, 0],
                    z[t, 1],
                    bm[c],
                    bP[c],
                    Pk,
                    PH,
                )
                if ll == NEG_INF:
                    continue
                ba[c] = lp + ll
            li[i] = _lse(ba[i * K : (i + 1) * K], K)
            for k in range(K):
                blw[i * K + k] = plw[i] + ba[i * K + k]
        g = _lse(blw, N * K)
        if g == NEG_INF or not np.isfinite(g):
            _fail(out_x, out_P, t)
            return
        _moments(n, bm, bP, blw, N * K, g, out_x, out_P, t)
        for i in range(N):
            u = np.random.random()
            acc = 0.0
            pick = -1
            last = -1
            for k in range(K):
                c = i * K + k
                if ba[c] == NEG_INF:
                    continue
                last = k
                acc += np.exp(ba[c] - li[i])
                if u < acc:
                    pick = k
                    break
            if pick < 0:
                pick = last
            c = i * K + pick
            pm[i, :] = bm[c]
            pP[i, :, :] = bP[c]
            mode[i] = pick
            plw[i] = plw[i] + li[i] - g
        ess = 0.0
        for i in range(N):
            ess += np.exp(2.0 * plw[i])
        if 1.0 / ess < ess_frac * N:
            _systematic(plw, N, idx)
            for i in range(N):
                j = idx[i]
                qm[i, :] = pm[j]
                qP[i, :, :] = pP[j]
                ql[i] = lab[j]
                qmode[i] = mode[j]
            for i in range(N):
                plw[i] = -np.log(N)
                pm[i, :] = qm[i]
                pP[i, :, :] = qP[i]
                lab[i] = ql[i]
                mode[i] = qmode[i]
