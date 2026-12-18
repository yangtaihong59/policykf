"""Numba kernels for Gaussian-sum filtering (pruning / GPB-L) and Rao-Blackwellized particle filtering.

Notation: at step k (0-based), predict x^- = F x, P^- = F P F^T + Q_j, then update with z_k using
the exact formulas from author kf.m (xkk = xk1k + K(z - H xk1k), Pkk = Pk1k - K H Pk1k) plus
symmetrization of P. All homes satisfy H = [I_2 0] (asserted by homes.check_nominal), which is
specialized in the kernels.

Outputs are per-step moment-matched mixture posterior mean and covariance for metric evaluation.
Pruning policy (gsf_*): expand all surviving components across all noise hypotheses, retain the
top M by log-weight (deterministic argsort tie-breaking), discard pruned mass and renormalize
without merging.
"""

from __future__ import annotations

import numba as nb
import numpy as np

LOG2PI = float(np.log(2.0 * np.pi))
NEG_INF = -np.inf


@nb.njit(cache=True)
def _predict(m, P, F, mp, Pp, tmp):
    for i in range(4):
        s = 0.0
        for j in range(4):
            s += F[i, j] * m[j]
        mp[i] = s
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += F[i, k] * P[k, j]
            tmp[i, j] = s
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += tmp[i, k] * F[j, k]
            Pp[i, j] = s


@nb.njit(cache=True)
def _update(mp, Pp, Q, sq, R, sr, mu0, mu1, z0, z1, m_out, P_out, Pk):
    """P^- = Pp + sq*Q, S = H P^- H^T + sr*R; returns measurement log-likelihood, or -inf if non-PD."""
    for i in range(4):
        for j in range(4):
            Pk[i, j] = Pp[i, j] + sq * Q[i, j]
    s00 = Pk[0, 0] + sr * R[0, 0]
    s01 = Pk[0, 1] + sr * R[0, 1]
    s10 = Pk[1, 0] + sr * R[1, 0]
    s11 = Pk[1, 1] + sr * R[1, 1]
    det = s00 * s11 - s01 * s10
    if not (det > 0.0) or not (s00 > 0.0):
        return NEG_INF
    i00 = s11 / det
    i01 = -s01 / det
    i10 = -s10 / det
    i11 = s00 / det
    y0 = z0 - mp[0] - mu0
    y1 = z1 - mp[1] - mu1
    quad = y0 * (i00 * y0 + i01 * y1) + y1 * (i10 * y0 + i11 * y1)
    ll = -0.5 * quad - 0.5 * np.log(det) - LOG2PI
    for i in range(4):
        k0 = Pk[i, 0] * i00 + Pk[i, 1] * i10
        k1 = Pk[i, 0] * i01 + Pk[i, 1] * i11
        m_out[i] = mp[i] + k0 * y0 + k1 * y1
        for j in range(4):
            P_out[i, j] = Pk[i, j] - (k0 * Pk[0, j] + k1 * Pk[1, j])
    for i in range(4):
        for j in range(i + 1, 4):
            a = 0.5 * (P_out[i, j] + P_out[j, i])
            P_out[i, j] = a
            P_out[j, i] = a
    return ll


@nb.njit(cache=True)
def _moments(ms, Ps, lw, n, gmax, out_x, out_P, t):
    """Compute mixture mean and covariance from log-weights lw[:n] (exponentiated after subtracting gmax)."""
    wsum = 0.0
    for i in range(n):
        wsum += np.exp(lw[i] - gmax)
    for a in range(4):
        out_x[t, a] = 0.0
        for b in range(4):
            out_P[t, a, b] = 0.0
    for i in range(n):
        w = np.exp(lw[i] - gmax) / wsum
        if w == 0.0:
            continue
        for a in range(4):
            out_x[t, a] += w * ms[i, a]
    for i in range(n):
        w = np.exp(lw[i] - gmax) / wsum
        if w == 0.0:
            continue
        for a in range(4):
            da = ms[i, a] - out_x[t, a]
            for b in range(4):
                out_P[t, a, b] += w * (Ps[i, a, b] + da * (ms[i, b] - out_x[t, b]))


@nb.njit(cache=True)
def _logsumexp(v, n):
    mx = NEG_INF
    for i in range(n):
        if v[i] > mx:
            mx = v[i]
    if mx == NEG_INF:
        return NEG_INF, NEG_INF
    s = 0.0
    for i in range(n):
        s += np.exp(v[i] - mx)
    return mx + np.log(s), mx


@nb.njit(cache=True)
def _fail(out_x, out_P, t):
    for k in range(t, out_x.shape[0]):
        for a in range(4):
            out_x[k, a] = np.nan
            for b in range(4):
                out_P[k, a, b] = np.nan


# ---------------------------------------------------------------------------
# R-gen: per-step finite Gaussian mixture table
# ---------------------------------------------------------------------------


@nb.njit(cache=True)
def gsf_table(z, x0, P0, F, Qb, Rb, hq, hr, hmu, hlp, M, out_x, out_P, out_n):
    """Return (log_evidence, max_single_step_pruned_mass)."""
    T = z.shape[0]
    K = hq.shape[1]
    cm = np.zeros((M, 4))
    cP = np.zeros((M, 4, 4))
    clw = np.zeros(M)
    for a in range(4):
        cm[0, a] = x0[a]
        for b in range(4):
            cP[0, a, b] = P0[a, b]
    n = 1
    C = M * K
    nm = np.zeros((C, 4))
    nP = np.zeros((C, 4, 4))
    nlw = np.empty(C)
    mp = np.empty(4)
    Pp = np.empty((4, 4))
    tmp = np.empty((4, 4))
    Pk = np.empty((4, 4))
    logZ = 0.0
    max_pruned = 0.0
    for t in range(T):
        c = 0
        for j in range(n):
            _predict(cm[j], cP[j], F, mp, Pp, tmp)
            for k in range(K):
                lp = hlp[t, k]
                if lp == NEG_INF:
                    continue
                mu = hmu[t, k]
                ll = _update(
                    mp,
                    Pp,
                    Qb[hq[t, k]],
                    1.0,
                    Rb[hr[t, k]],
                    1.0,
                    mu[0],
                    mu[1],
                    z[t, 0],
                    z[t, 1],
                    nm[c],
                    nP[c],
                    Pk,
                )
                nlw[c] = clw[j] + lp + ll
                c += 1
        lse, mx = _logsumexp(nlw, c)
        if lse == NEG_INF or not np.isfinite(lse):
            _fail(out_x, out_P, t)
            return NEG_INF, 1.0
        logZ += lse
        if c > M:
            order = np.argsort(-nlw[:c])[:M]
        else:
            order = np.arange(c)
        n = order.shape[0]
        kept = 0.0
        for i in range(n):
            kept += np.exp(nlw[order[i]] - lse)
        if 1.0 - kept > max_pruned:
            max_pruned = 1.0 - kept
        lkept = np.log(kept)
        for i in range(n):
            o = order[i]
            clw[i] = nlw[o] - lse - lkept
            for a in range(4):
                cm[i, a] = nm[o, a]
                for b in range(4):
                    cP[i, a, b] = nP[o, a, b]
        out_n[t] = n
        _moments(cm, cP, clw, n, 0.0, out_x, out_P, t)
    return logZ, max_pruned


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
def rbpf_table(z, x0, P0, F, Qb, Rb, hq, hr, hmu, hlp, N, seed, ess_frac, out_x, out_P):
    """Optimal-proposal RBPF (samples component indicator proportional to pi_j * likelihood); outputs pre-sampling RB estimate.

    Returns (log_evidence_estimate, n_resamples).
    """
    np.random.seed(seed)
    T = z.shape[0]
    K = hq.shape[1]
    pm = np.zeros((N, 4))
    pP = np.zeros((N, 4, 4))
    plw = np.full(N, -np.log(N))
    for i in range(N):
        for a in range(4):
            pm[i, a] = x0[a]
            for b in range(4):
                pP[i, a, b] = P0[a, b]
    bm = np.zeros((N * K, 4))
    bP = np.zeros((N * K, 4, 4))
    ba = np.full(N * K, NEG_INF)
    blw = np.full(N * K, NEG_INF)
    mp = np.empty(4)
    Pp = np.empty((4, 4))
    tmp = np.empty((4, 4))
    Pk = np.empty((4, 4))
    li = np.empty(N)
    idx = np.empty(N, dtype=np.int64)
    qm = np.empty((N, 4))
    qP = np.empty((N, 4, 4))
    logZ = 0.0
    nres = 0
    for t in range(T):
        for i in range(N):
            _predict(pm[i], pP[i], F, mp, Pp, tmp)
            for k in range(K):
                c = i * K + k
                lp = hlp[t, k]
                if lp == NEG_INF:
                    ba[c] = NEG_INF
                    continue
                mu = hmu[t, k]
                ll = _update(
                    mp,
                    Pp,
                    Qb[hq[t, k]],
                    1.0,
                    Rb[hr[t, k]],
                    1.0,
                    mu[0],
                    mu[1],
                    z[t, 0],
                    z[t, 1],
                    bm[c],
                    bP[c],
                    Pk,
                )
                ba[c] = lp + ll
            l_i, _ = _logsumexp(ba[i * K : (i + 1) * K], K)
            li[i] = l_i
            for k in range(K):
                blw[i * K + k] = plw[i] + ba[i * K + k]
        g, _ = _logsumexp(blw, N * K)
        if g == NEG_INF or not np.isfinite(g):
            _fail(out_x, out_P, t)
            return NEG_INF, nres
        logZ += g
        _moments(bm, bP, blw, N * K, g, out_x, out_P, t)
        for i in range(N):
            u = np.random.random()
            acc = 0.0
            pick = K - 1
            for k in range(K):
                if ba[i * K + k] == NEG_INF:
                    continue
                acc += np.exp(ba[i * K + k] - li[i])
                if u < acc:
                    pick = k
                    break
            while ba[i * K + pick] == NEG_INF:
                pick -= 1
            c = i * K + pick
            for a in range(4):
                pm[i, a] = bm[c, a]
                for b in range(4):
                    pP[i, a, b] = bP[c, a, b]
            plw[i] = plw[i] + li[i] - g
        ess_den = 0.0
        for i in range(N):
            ess_den += np.exp(2.0 * plw[i])
        if 1.0 / ess_den < ess_frac * N:
            nres += 1
            _systematic(plw, N, idx)
            for i in range(N):
                for a in range(4):
                    qm[i, a] = pm[idx[i], a]
                    for b in range(4):
                        qP[i, a, b] = pP[idx[i], a, b]
            for i in range(N):
                plw[i] = -np.log(N)
                for a in range(4):
                    pm[i, a] = qm[i, a]
                    for b in range(4):
                        pP[i, a, b] = qP[i, a, b]
    return logZ, nres


# ---------------------------------------------------------------------------
# R-prior: analytical p-marginalization (sufficient count stats) + kappa quadrature labels
# ---------------------------------------------------------------------------


@nb.njit(cache=True)
def _lget(L, a, tt):
    if a >= L.shape[0]:
        return NEG_INF
    return L[a, tt]


@nb.njit(cache=True)
def _logI(L, logcw, aq, ar, tt):
    """log sum_c w_c int p_q^aq(1-p_q)^(tt-aq) int p_r^ar(1-p_r)^(tt-ar); class order F9, F1, F2, F10."""
    la = _lget(L, aq, tt)
    lr = _lget(L, ar, tt)
    v0 = logcw[0] if (aq == 0 and ar == 0) else NEG_INF
    v1 = logcw[1] + lr if aq == 0 else NEG_INF
    v2 = logcw[2] + la if ar == 0 else NEG_INF
    v3 = logcw[3] + la + lr
    mx = max(max(v0, v1), max(v2, v3))
    if mx == NEG_INF:
        return NEG_INF
    return mx + np.log(np.exp(v0 - mx) + np.exp(v1 - mx) + np.exp(v2 - mx) + np.exp(v3 - mx))


@nb.njit(cache=True)
def _prior_options(lab, knodes, klogw, opt_s, opt_l, opt_w, opt_i):
    """Branch options for one side: nominal; fixed kappa if already assigned; else expand over quadrature nodes."""
    KN = knodes.shape[0]
    opt_s[0] = 1.0
    opt_l[0] = lab
    opt_w[0] = 0.0
    opt_i[0] = 0
    if lab >= 0:
        opt_s[1] = knodes[lab]
        opt_l[1] = lab
        opt_w[1] = 0.0
        opt_i[1] = 1
        return 2
    for a in range(KN):
        opt_s[1 + a] = knodes[a]
        opt_l[1 + a] = a
        opt_w[1 + a] = klogw[a]
        opt_i[1 + a] = 1
    return 1 + KN


@nb.njit(cache=True)
def gsf_prior(z, x0, P0, F, Q0, R0, knodes, klogw, L, logcw, M, out_x, out_P, out_n):
    """R-prior Gaussian sum: components carry (process/meas outlier counts, kappa labels) with analytically marginalized prior weights."""
    T = z.shape[0]
    KN = knodes.shape[0]
    B = (1 + KN) * (1 + KN)
    cm = np.zeros((M, 4))
    cP = np.zeros((M, 4, 4))
    cll = np.zeros(M)
    caq = np.zeros(M, dtype=np.int64)
    car = np.zeros(M, dtype=np.int64)
    clq = np.full(M, -1, dtype=np.int64)
    clr = np.full(M, -1, dtype=np.int64)
    for a in range(4):
        cm[0, a] = x0[a]
        for b in range(4):
            cP[0, a, b] = P0[a, b]
    n = 1
    C = M * B
    nm = np.zeros((C, 4))
    nP = np.zeros((C, 4, 4))
    nll = np.empty(C)
    nlw = np.empty(C)
    naq = np.empty(C, dtype=np.int64)
    nar = np.empty(C, dtype=np.int64)
    nlq = np.empty(C, dtype=np.int64)
    nlr = np.empty(C, dtype=np.int64)
    mp = np.empty(4)
    Pp = np.empty((4, 4))
    tmp = np.empty((4, 4))
    Pk = np.empty((4, 4))
    qs = np.empty(1 + KN)
    ql = np.empty(1 + KN, dtype=np.int64)
    qw = np.empty(1 + KN)
    qi = np.empty(1 + KN, dtype=np.int64)
    rs = np.empty(1 + KN)
    rl = np.empty(1 + KN, dtype=np.int64)
    rw = np.empty(1 + KN)
    ri = np.empty(1 + KN, dtype=np.int64)
    for t in range(T):
        c = 0
        for j in range(n):
            _predict(cm[j], cP[j], F, mp, Pp, tmp)
            nq = _prior_options(clq[j], knodes, klogw, qs, ql, qw, qi)
            nr = _prior_options(clr[j], knodes, klogw, rs, rl, rw, ri)
            for a in range(nq):
                for b in range(nr):
                    ll = _update(
                        mp, Pp, Q0, qs[a], R0, rs[b], 0.0, 0.0, z[t, 0], z[t, 1], nm[c], nP[c], Pk
                    )
                    nll[c] = cll[j] + qw[a] + rw[b] + ll
                    naq[c] = caq[j] + qi[a]
                    nar[c] = car[j] + ri[b]
                    nlq[c] = ql[a]
                    nlr[c] = rl[b]
                    nlw[c] = nll[c] + _logI(L, logcw, naq[c], nar[c], t + 1)
                    c += 1
        lse, mx = _logsumexp(nlw, c)
        if lse == NEG_INF or not np.isfinite(lse):
            _fail(out_x, out_P, t)
            return NEG_INF
        if c > M:
            order = np.argsort(-nlw[:c])[:M]
        else:
            order = np.arange(c)
        n = order.shape[0]
        for i in range(n):
            o = order[i]
            cll[i] = nll[o] - mx
            caq[i] = naq[o]
            car[i] = nar[o]
            clq[i] = nlq[o]
            clr[i] = nlr[o]
            for a in range(4):
                cm[i, a] = nm[o, a]
                for b in range(4):
                    cP[i, a, b] = nP[o, a, b]
        # Compute full weights for output (cll is uniformly shifted, which does not affect normalization).
        for i in range(n):
            nlw[i] = cll[i] + _logI(L, logcw, caq[i], car[i], t + 1)
        g, _ = _logsumexp(nlw, n)
        out_n[t] = n
        _moments(cm, cP, nlw, n, g, out_x, out_P, t)
    return 0.0


@nb.njit(cache=True)
def rbpf_prior(z, x0, P0, F, Q0, R0, knodes, klogw, L, logcw, N, seed, ess_frac, out_x, out_P):
    """R-prior RBPF: branch prior = I(new_counts)/I(old_counts) * kappa_weight, sampled from optimal proposal."""
    np.random.seed(seed)
    T = z.shape[0]
    KN = knodes.shape[0]
    B = (1 + KN) * (1 + KN)
    pm = np.zeros((N, 4))
    pP = np.zeros((N, 4, 4))
    plw = np.full(N, -np.log(N))
    paq = np.zeros(N, dtype=np.int64)
    par = np.zeros(N, dtype=np.int64)
    plq = np.full(N, -1, dtype=np.int64)
    plr = np.full(N, -1, dtype=np.int64)
    for i in range(N):
        for a in range(4):
            pm[i, a] = x0[a]
            for b in range(4):
                pP[i, a, b] = P0[a, b]
    bm = np.zeros((N * B, 4))
    bP = np.zeros((N * B, 4, 4))
    ba = np.full(N * B, NEG_INF)
    blw = np.full(N * B, NEG_INF)
    baq = np.zeros(N * B, dtype=np.int64)
    bar = np.zeros(N * B, dtype=np.int64)
    blq = np.zeros(N * B, dtype=np.int64)
    blr = np.zeros(N * B, dtype=np.int64)
    mp = np.empty(4)
    Pp = np.empty((4, 4))
    tmp = np.empty((4, 4))
    Pk = np.empty((4, 4))
    qs = np.empty(1 + KN)
    ql = np.empty(1 + KN, dtype=np.int64)
    qw = np.empty(1 + KN)
    qi = np.empty(1 + KN, dtype=np.int64)
    rs = np.empty(1 + KN)
    rl = np.empty(1 + KN, dtype=np.int64)
    rw = np.empty(1 + KN)
    ri = np.empty(1 + KN, dtype=np.int64)
    li = np.empty(N)
    idx = np.empty(N, dtype=np.int64)
    qm = np.empty((N, 4))
    qP = np.empty((N, 4, 4))
    q1 = np.empty(N, dtype=np.int64)
    q2 = np.empty(N, dtype=np.int64)
    q3 = np.empty(N, dtype=np.int64)
    q4 = np.empty(N, dtype=np.int64)
    nres = 0
    for t in range(T):
        for i in range(N):
            _predict(pm[i], pP[i], F, mp, Pp, tmp)
            base = _logI(L, logcw, paq[i], par[i], t)
            nq = _prior_options(plq[i], knodes, klogw, qs, ql, qw, qi)
            nr = _prior_options(plr[i], knodes, klogw, rs, rl, rw, ri)
            c0 = i * B
            for c in range(c0, c0 + B):
                ba[c] = NEG_INF
            c = c0
            for a in range(nq):
                for b in range(nr):
                    ll = _update(
                        mp, Pp, Q0, qs[a], R0, rs[b], 0.0, 0.0, z[t, 0], z[t, 1], bm[c], bP[c], Pk
                    )
                    baq[c] = paq[i] + qi[a]
                    bar[c] = par[i] + ri[b]
                    blq[c] = ql[a]
                    blr[c] = rl[b]
                    lpri = _logI(L, logcw, baq[c], bar[c], t + 1) - base + qw[a] + rw[b]
                    ba[c] = lpri + ll
                    c += 1
            l_i, _ = _logsumexp(ba[c0 : c0 + B], B)
            li[i] = l_i
            for k in range(B):
                blw[c0 + k] = plw[i] + ba[c0 + k]
        g, _ = _logsumexp(blw, N * B)
        if g == NEG_INF or not np.isfinite(g):
            _fail(out_x, out_P, t)
            return nres
        _moments(bm, bP, blw, N * B, g, out_x, out_P, t)
        for i in range(N):
            c0 = i * B
            u = np.random.random()
            acc = 0.0
            pick = -1
            last = -1
            for k in range(B):
                if ba[c0 + k] == NEG_INF:
                    continue
                last = k
                acc += np.exp(ba[c0 + k] - li[i])
                if u < acc:
                    pick = k
                    break
            if pick < 0:
                pick = last
            c = c0 + pick
            for a in range(4):
                pm[i, a] = bm[c, a]
                for b in range(4):
                    pP[i, a, b] = bP[c, a, b]
            paq[i] = baq[c]
            par[i] = bar[c]
            plq[i] = blq[c]
            plr[i] = blr[c]
            plw[i] = plw[i] + li[i] - g
        ess_den = 0.0
        for i in range(N):
            ess_den += np.exp(2.0 * plw[i])
        if 1.0 / ess_den < ess_frac * N:
            nres += 1
            _systematic(plw, N, idx)
            for i in range(N):
                j = idx[i]
                q1[i] = paq[j]
                q2[i] = par[j]
                q3[i] = plq[j]
                q4[i] = plr[j]
                for a in range(4):
                    qm[i, a] = pm[j, a]
                    for b in range(4):
                        qP[i, a, b] = pP[j, a, b]
            for i in range(N):
                plw[i] = -np.log(N)
                paq[i] = q1[i]
                par[i] = q2[i]
                plq[i] = q3[i]
                plr[i] = q4[i]
                for a in range(4):
                    pm[i, a] = qm[i, a]
                    for b in range(4):
                        pP[i, a, b] = qP[i, a, b]
    return nres


# ---------------------------------------------------------------------------
# YH07: exact continuous-latent RBPF (no GMM discretization; quantifies discretization error)
# ---------------------------------------------------------------------------


@nb.njit(cache=True)
def rbpf_yh07(
    z, x0, P0, F, Q0, pq_out, kq, delta, sigma2, shape, scale, N, seed, ess_frac, out_x, out_P
):
    """Process indicator enumerated via optimal proposal; per-channel (lambda, |n|) drawn from generative prior (bootstrap)."""
    np.random.seed(seed)
    T = z.shape[0]
    K = 2
    pm = np.zeros((N, 4))
    pP = np.zeros((N, 4, 4))
    plw = np.full(N, -np.log(N))
    for i in range(N):
        for a in range(4):
            pm[i, a] = x0[a]
            for b in range(4):
                pP[i, a, b] = P0[a, b]
    bm = np.zeros((N * K, 4))
    bP = np.zeros((N * K, 4, 4))
    ba = np.full(N * K, NEG_INF)
    blw = np.full(N * K, NEG_INF)
    mp = np.empty(4)
    Pp = np.empty((4, 4))
    tmp = np.empty((4, 4))
    Pk = np.empty((4, 4))
    Rm = np.zeros((2, 2))
    li = np.empty(N)
    idx = np.empty(N, dtype=np.int64)
    qm = np.empty((N, 4))
    qP = np.empty((N, 4, 4))
    lpq = np.array([np.log(1.0 - pq_out), np.log(pq_out)])
    sqs = np.array([1.0, kq])
    nres = 0
    for t in range(T):
        for i in range(N):
            _predict(pm[i], pP[i], F, mp, Pp, tmp)
            lam0 = np.random.gamma(shape, scale)
            lam1 = np.random.gamma(shape, scale)
            a0 = abs(np.random.standard_normal())
            a1 = abs(np.random.standard_normal())
            mu0 = delta * a0 / np.sqrt(lam0)
            mu1 = delta * a1 / np.sqrt(lam1)
            Rm[0, 0] = sigma2 / lam0
            Rm[1, 1] = sigma2 / lam1
            for k in range(K):
                c = i * K + k
                ll = _update(
                    mp, Pp, Q0, sqs[k], Rm, 1.0, mu0, mu1, z[t, 0], z[t, 1], bm[c], bP[c], Pk
                )
                ba[c] = lpq[k] + ll
            l_i, _ = _logsumexp(ba[i * K : (i + 1) * K], K)
            li[i] = l_i
            for k in range(K):
                blw[i * K + k] = plw[i] + ba[i * K + k]
        g, _ = _logsumexp(blw, N * K)
        if g == NEG_INF or not np.isfinite(g):
            _fail(out_x, out_P, t)
            return nres
        _moments(bm, bP, blw, N * K, g, out_x, out_P, t)
        for i in range(N):
            u = np.random.random()
            pick = 0 if u < np.exp(ba[i * K] - li[i]) else 1
            if ba[i * K + pick] == NEG_INF:
                pick = 1 - pick
            c = i * K + pick
            for a in range(4):
                pm[i, a] = bm[c, a]
                for b in range(4):
                    pP[i, a, b] = bP[c, a, b]
            plw[i] = plw[i] + li[i] - g
        ess_den = 0.0
        for i in range(N):
            ess_den += np.exp(2.0 * plw[i])
        if 1.0 / ess_den < ess_frac * N:
            nres += 1
            _systematic(plw, N, idx)
            for i in range(N):
                for a in range(4):
                    qm[i, a] = pm[idx[i], a]
                    for b in range(4):
                        qP[i, a, b] = pP[idx[i], a, b]
            for i in range(N):
                plw[i] = -np.log(N)
                for a in range(4):
                    pm[i, a] = qm[i, a]
                    for b in range(4):
                        pP[i, a, b] = qP[i, a, b]
    return nres


# ---------------------------------------------------------------------------
# GPB-L merging: moment-matching merge grouped by last-L component history (primary)
# ---------------------------------------------------------------------------
#
# Note: pure pruning (gsf_table/gsf_prior) spends its budget on near-duplicate components differing
# only in ancient history on long horizons, systematically dropping current-step alternatives
# (on dev YH21, M=4096 still pruned up to 40% single-step mass and differed from RBPF by ~3% ARMSE
# while appearing converged across M). GPB-L merges candidates sharing the last L component indices
# into one Gaussian per slot (preserving exact first/second moments); L >= T gives the exact posterior.


@nb.njit(cache=True)
def _merge(nm, nP, nlw, keys, ncand, C, lse, cm, cP, clw, aw):
    """Merge candidates into C slots by keys: sum weights, weight means, include mean-spread term in covariance."""
    for s in range(C):
        aw[s] = 0.0
        clw[s] = NEG_INF
        for a in range(4):
            cm[s, a] = 0.0
            for b in range(4):
                cP[s, a, b] = 0.0
    for c in range(ncand):
        if nlw[c] == NEG_INF:
            continue
        w = np.exp(nlw[c] - lse)
        if w == 0.0:
            continue
        s = keys[c]
        aw[s] += w
        for a in range(4):
            cm[s, a] += w * nm[c, a]
    for s in range(C):
        if aw[s] > 0.0:
            for a in range(4):
                cm[s, a] /= aw[s]
    for c in range(ncand):
        if nlw[c] == NEG_INF:
            continue
        w = np.exp(nlw[c] - lse)
        if w == 0.0:
            continue
        s = keys[c]
        for a in range(4):
            da = nm[c, a] - cm[s, a]
            for b in range(4):
                cP[s, a, b] += w * (nP[c, a, b] + da * (nm[c, b] - cm[s, b]))
    for s in range(C):
        if aw[s] > 0.0:
            for a in range(4):
                for b in range(4):
                    cP[s, a, b] /= aw[s]
            for a in range(4):
                for b in range(a + 1, 4):
                    v = 0.5 * (cP[s, a, b] + cP[s, b, a])
                    cP[s, a, b] = v
                    cP[s, b, a] = v
            clw[s] = np.log(aw[s])


@nb.njit(cache=True)
def gpb_table(z, x0, P0, F, Qb, Rb, hq, hr, hmu, hlp, L, out_x, out_P):
    """R-gen GPB-L: maintains K^L slots indexed by last-L component history. Returns log-evidence."""
    T = z.shape[0]
    K = hq.shape[1]
    C = 1
    for _ in range(L):
        C *= K
    cm = np.zeros((C, 4))
    cP = np.zeros((C, 4, 4))
    clw = np.full(C, NEG_INF)
    aw = np.zeros(C)
    clw[0] = 0.0
    for a in range(4):
        cm[0, a] = x0[a]
        for b in range(4):
            cP[0, a, b] = P0[a, b]
    nm = np.zeros((C * K, 4))
    nP = np.zeros((C * K, 4, 4))
    nlw = np.full(C * K, NEG_INF)
    keys = np.zeros(C * K, dtype=np.int64)
    mp = np.empty(4)
    Pp = np.empty((4, 4))
    tmp = np.empty((4, 4))
    Pk = np.empty((4, 4))
    logZ = 0.0
    for t in range(T):
        for j in range(C):
            for k in range(K):
                nlw[j * K + k] = NEG_INF
            if clw[j] == NEG_INF:
                continue
            _predict(cm[j], cP[j], F, mp, Pp, tmp)
            for k in range(K):
                lp = hlp[t, k]
                if lp == NEG_INF:
                    continue
                c = j * K + k
                mu = hmu[t, k]
                ll = _update(
                    mp,
                    Pp,
                    Qb[hq[t, k]],
                    1.0,
                    Rb[hr[t, k]],
                    1.0,
                    mu[0],
                    mu[1],
                    z[t, 0],
                    z[t, 1],
                    nm[c],
                    nP[c],
                    Pk,
                )
                nlw[c] = clw[j] + lp + ll
                keys[c] = (j * K + k) % C
        lse, _ = _logsumexp(nlw, C * K)
        if lse == NEG_INF or not np.isfinite(lse):
            _fail(out_x, out_P, t)
            return NEG_INF
        logZ += lse
        _moments(nm, nP, nlw, C * K, lse, out_x, out_P, t)
        _merge(nm, nP, nlw, keys, C * K, C, lse, cm, cP, clw, aw)
    return logZ


@nb.njit(cache=True)
def gpb_bank(
    z,
    x0,
    P0,
    F,
    Q0,
    R0,
    lab_sq,
    lab_sr,
    lab_lp,
    lab_lw0,
    L,
    prune_rel,
    out_x,
    out_P,
    out_labels,
    out_pred=None,
):
    """R-prior: static hyperparameter label bank x per-label GPB-L.

    lab_sq/lab_sr/lab_lp: [S,K] branch scales (multiplying Q0/R0) and time-invariant log-probs per label;
    lab_lw0: [S] prior log-weights per label. Labels whose total posterior mass falls below prune_rel
    after a step are permanently pruned (numerically invisible mass); out_labels[t] records surviving
    label count. Returns log-evidence.
    """
    T = z.shape[0]
    S, K = lab_sq.shape
    C = 1
    for _ in range(L):
        C *= K
    SC = S * C
    cm = np.zeros((SC, 4))
    cP = np.zeros((SC, 4, 4))
    clw = np.full(SC, NEG_INF)
    aw = np.zeros(SC)
    alive = np.ones(S, dtype=np.bool_)
    for s in range(S):
        clw[s * C] = lab_lw0[s]
        for a in range(4):
            cm[s * C, a] = x0[a]
            for b in range(4):
                cP[s * C, a, b] = P0[a, b]
    nm = np.zeros((SC * K, 4))
    nP = np.zeros((SC * K, 4, 4))
    nlw = np.full(SC * K, NEG_INF)
    keys = np.zeros(SC * K, dtype=np.int64)
    mp = np.empty(4)
    Pp = np.empty((4, 4))
    tmp = np.empty((4, 4))
    Pk = np.empty((4, 4))
    lab_tot = np.zeros(S)
    logZ = 0.0
    for t in range(T):
        prior_sum = np.zeros(4)
        prior_mass = 0.0
        for s in range(S):
            base = s * C
            for j in range(C):
                for k in range(K):
                    nlw[(base + j) * K + k] = NEG_INF
            if not alive[s]:
                continue
            for j in range(C):
                g = base + j
                if clw[g] == NEG_INF:
                    continue
                _predict(cm[g], cP[g], F, mp, Pp, tmp)
                if out_pred is not None:
                    wg = np.exp(clw[g])
                    prior_mass += wg
                    prior_sum += wg * mp
                for k in range(K):
                    lp = lab_lp[s, k]
                    if lp == NEG_INF:
                        continue
                    c = g * K + k
                    ll = _update(
                        mp,
                        Pp,
                        Q0,
                        lab_sq[s, k],
                        R0,
                        lab_sr[s, k],
                        0.0,
                        0.0,
                        z[t, 0],
                        z[t, 1],
                        nm[c],
                        nP[c],
                        Pk,
                    )
                    nlw[c] = clw[g] + lp + ll
                    keys[c] = base + (j * K + k) % C
        if out_pred is not None:
            out_pred[t] = prior_sum / prior_mass
        lse, _ = _logsumexp(nlw, SC * K)
        if lse == NEG_INF or not np.isfinite(lse):
            _fail(out_x, out_P, t)
            return NEG_INF
        logZ += lse
        _moments(nm, nP, nlw, SC * K, lse, out_x, out_P, t)
        _merge(nm, nP, nlw, keys, SC * K, SC, lse, cm, cP, clw, aw)
        n_alive = 0
        for s in range(S):
            tot = 0.0
            for j in range(C):
                tot += aw[s * C + j]
            lab_tot[s] = tot
            if alive[s] and tot < prune_rel:
                alive[s] = False
                for j in range(C):
                    clw[s * C + j] = NEG_INF
            if alive[s]:
                n_alive += 1
        out_labels[t] = n_alive
    return logZ
