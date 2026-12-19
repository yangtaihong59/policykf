"""Guarded full-covariance Lorenz-96 recurrence and push03 loss, 40 states."""

import torch
import torch.nn.functional as F

from policykf.core.features import (
    evidence_features,
    evidence_init,
    evidence_threshold,
    evidence_update,
)
from policykf.core.net import PolicyKFNet
from policykf.train.loop import CAL_PREFIXES, push_label_weight
from policykf.train.loss import _prob, nll_value, scale_loss
from policykf_bench.l96.lorenz import DT, rk4

D, T, BATCH, WINDOW = 40, 400, 2048, 100
SEED = 2026121361
CAP, FLOOR = 1.0e3, 1.0e-9


def model(scaled=False, robust=False, leaky_bias=False):
    return PolicyKFNet(
        32,
        lorenz=True,
        lorenz_dim=D,
        feature_p_ref_diag=(1.0,) * D,
        bias_clip=3.0 if scaled else 50.0,
        leaky_bias=leaky_bias,
        alpha_max=100.0 if scaled else 1000.0,
        loss_mse_reference=1.0 if robust else 100.0,
    )


def diag(M):
    return M.diagonal(dim1=-2, dim2=-1)


def protect(M, lower, I):
    """Use a proven lower bound instead of differentiating eigenvectors at repeated roots.

    The caller supplies a positive lower bound for the exact PSD expression.
    When insufficient, add the full target to absorb FP64 product roundoff.
    """
    M = (M + M.mT) * 0.5
    target = FLOOR * diag(M.detach()).mean(-1, keepdim=True).clamp_min(1.0)
    add = lower.detach() < target
    return M + I * (add * target)[..., None], add


def initial(net, d):
    x = d["x0"]
    n = len(x)
    zeros = lambda k: x.new_zeros(n, k)
    return (
        x,
        d["var0"][..., None] * torch.eye(D, device=x.device, dtype=x.dtype),
        net.init_hidden(n, x.device),
        zeros(2),
        zeros(D),
        evidence_init(n, D, x.device),
        zeros(2 * D + 3),
        zeros(D),
        zeros(1).bool(),
        zeros(1).bool().logical_not(),
    )


def step(net, state, z, I):
    x, P, h, s, b, ev, prev, last, seen, live = state
    xp, J = rk4(x, tangent=True)
    ok = live & (xp.abs().amax(-1, True) <= CAP)
    xp = torch.where(ok, xp, x)
    J = torch.where(ok[..., None], J, I)
    q, r = s.exp().split(1, -1)
    qmin = DT**2 * q
    prior, shift1 = protect(J @ P @ J.mT + I * qmin[..., None], qmin, I)
    S = prior + r[..., None] * I
    nu = z - xp
    L, info1 = torch.linalg.cholesky_ex(S)
    u = torch.linalg.solve_triangular(L, nu[..., None], upper=False).squeeze(-1)
    nis = u.square().sum(-1, True)
    ev = evidence_update(ev, nis, evidence_threshold(D))
    dz = torch.where(seen, nu - (last - x), 0.0)
    feat = torch.cat(
        (u.asinh(), nis.log1p(), diag(S).log(), diag(prior).log(), prev, dz, evidence_features(ev)),
        -1,
    )
    a, h = net(feat.float(), h)
    al = a.log_alpha.double().clamp_min(0.0)
    ll = a.log_lam.double()
    s = s + (a.log_s.double() - s) / 20.0
    # db_tilde is already tanh(a). The nominal observation standard deviation is 1.
    db = a.db_tilde.double()
    b = (0.9 * b + 0.1 * db if net.leaky_bias else b + db).clamp(-net.bias_clip, net.bias_clip)
    A = prior * al.exp()[..., None]
    R = (s[:, 1:] - ll).exp()
    factor, info2 = torch.linalg.cholesky_ex(A + torch.diag_embed(R))
    tmp = torch.linalg.solve_triangular(factor, A, upper=False)
    solved = torch.linalg.solve_triangular(factor.mT, tmp, upper=True)
    K = solved.mT
    xt = xp + (K @ (nu - b)[..., None]).squeeze(-1)
    ok = ok & (xt.abs().amax(-1, True) <= CAP)
    U = I - K
    # Joseph form. For any K, P+ >= (A^-1 + R^-1)^-1 (complete the square).
    lower = 1.0 / (1.0 / (qmin * al.exp()) + 1.0 / R.amin(-1, True))
    post, shift2 = protect(U @ A @ U.mT + (K * R[:, None, :]) @ K.mT, lower, I)
    x = torch.where(ok, xt, x)
    P = torch.where(ok[..., None], post, P)
    flags = torch.cat(
        (ok, shift1 & live, shift2 & ok, live & ~ok, ((info1 != 0) | (info2 != 0))[:, None]), -1
    )
    state = (x, P, h, s, b, ev, torch.cat((ll, al, b, s), -1), z, torch.ones_like(seen), ok)
    return state, (x, P, ll, al, s.exp(), a.log_gamma.double(), flags)


def prepare(d):
    if "valid" not in d:
        d["valid"] = torch.ones_like(d["proc_contam"])
    d["weight"] = push_label_weight(d, 20)
    d["hit"] = d["push_t"][:, None] == torch.arange(T, device=d["z"].device)
    d["cal_weight"] = d["cal_mask"].double() * len(d["z"]) / d["cal_mask"].sum().clamp_min(1)
    return d


def chunk(d, start):
    return {
        k: (v[:, start : start + WINDOW] if v.ndim >= 2 and v.shape[1] == T else v)
        for k, v in d.items()
        if k not in ("x0", "var0", "push_t", "cal_mask")
    }


def run_window(net, state, d, *, mode="full"):
    if mode not in ("full", "short", "detach"):
        raise ValueError(mode)
    I = torch.eye(D, device=state[0].device, dtype=state[0].dtype)
    rows = []
    for z, hit, valid in zip(d["z"].unbind(1), d["hit"].unbind(1), d["valid"].unbind(1)):
        # Cut the recurrent path only. The current posterior still contributes to the loss.
        if mode == "detach":
            state = tuple(v if i == 2 else v.detach() for i, v in enumerate(state))
        elif mode == "short" and len(rows) % 10 == 0:
            state = tuple(v.detach() for v in state)
        state = (*state[:-1], state[-1] & valid[:, None])
        state, row = step(net, state, z, I)
        rows.append(row)
        x, P, *rest = state
        pushed = hit & rest[-1][:, 0]
        state = (
            x + pushed[:, None] * d["push"],
            P * torch.where(pushed, d["shrink"], 1.0)[:, None, None],
            *rest,
        )
    return tuple(v.detach() for v in state), tuple(torch.stack(v, 1) for v in zip(*rows))


def loss_terms(rows, d, *, robust=False):
    x, P, ll, al, s, lg, flags = rows
    live = flags[..., 0].double()
    label = d["weight"] * live
    meas, proc = d["meas_contam"], d["proc_contam"]
    e = d["x_true"] - x
    L, info = torch.linalg.cholesky_ex(P)
    y = torch.linalg.solve_triangular(L, e[..., None], upper=False)
    maha = y.square().sum((-1, -2))
    logdet = 2.0 * diag(L).log().sum(-1)
    total = lambda v: (live * v).sum(-1).mean()
    aux = lambda v: (label * v).sum(-1).mean()
    nll = total(nll_value(maha, logdet, D, "robust"))
    mse = total(e.square().log1p().sum(-1) if robust else e.square().sum(-1) / 100.0)
    # One scalar calibration block: reuse the detached factorization of P.
    g = lg[..., 0]
    if robust:
        cal_step = nll_value(maha.detach() * (-g).exp(), logdet.detach() + D * g, D, "robust")
    else:
        cal_step = 0.5 * (maha.detach() * (-g).exp() + logdet.detach() + D * g)
    cal = total(cal_step * d["cal_weight"][:, None])
    bce = lambda p, t: F.binary_cross_entropy(_prob(p), t.double(), reduction="none")
    lab = aux(bce(1.0 - ll.exp(), meas).sum(-1) + bce(1.0 - (-al[..., 0]).exp(), proc))
    reg = aux((~meas.any(-1) & ~proc) * (ll.square().sum(-1) + al[..., 0].square()))
    scale = scale_loss(s, meas, proc, d["q_scale"], d["r_scale"], label).mean()
    stats = torch.cat((flags.sum((0, 1)), (info != 0).sum().reshape(1)))
    return nll + mse + 0.5 * lab + 0.1 * reg + 0.5 * scale + cal, stats


def backward_window(net, state, d, scale, mode="full", robust=False):
    state, rows = run_window(net, state, d, mode=mode)
    loss, stats = loss_terms(rows, d, robust=robust)
    (loss * (scale * GRAD_SCALE)).backward()
    return state, loss.detach() * scale, stats


# Preserve exponent headroom through the FP32 network in unstable windows.
GRAD_SCALE = 2.0**-40


def clip(net, scale=1.0):
    norms = []
    for cal in (True, False):
        group = [p for n, p in net.named_parameters() if n.startswith(CAL_PREFIXES) == cal]
        norm = (
            torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in group]).double()) / scale
        )
        factor = (1.0 / (norm + 1.0e-6)).clamp_max(1.0) / scale
        for p in group:
            p.grad.mul_(factor)
        norms.append(norm)
    if not torch.stack(norms).isfinite().all():
        raise FloatingPointError("nonfinite gradients")
    return torch.stack(norms).tolist()
