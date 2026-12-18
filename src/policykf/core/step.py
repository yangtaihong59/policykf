"""Canonical PolicyKF reference step:
1) Predict, 2) Innovation & features, 3) Network, 4) Actuators, 5) KF update, 6) Report.

The KF path runs in FP64 using kfpredict / kfupdate from kf_primitives; the network runs in FP32.
The network modifies only three quantities: block inflation alpha on P-, per-channel downweighting lam on R,
and measurement bias b; s is EMA-smoothed; gamma only scales the reported covariance.
Each step k predicts first, then updates with z_k.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from policykf.core.features import evidence_update, features, whiten
from policykf.core.kf_primitives import kfpredict, kfupdate
from policykf.core.state import Consts, Out, RunConfig, State
from policykf.datagen.measurement import Measurement
from policykf.datagen.turn import turn


def report_cov(P: torch.Tensor, log_gamma: torch.Tensor, alpha_block: torch.Tensor) -> torch.Tensor:
    """P_rep = Gamma^(1/2) P Gamma^(1/2), Gamma = diag(gamma[alpha_block]); bit-identical to P when log_gamma = 0."""
    sg = torch.exp(0.5 * log_gamma)[..., alpha_block]
    return P * sg[..., :, None] * sg[..., None, :]

def step(state: State, z: torch.Tensor, net, consts: Consts, cfg: RunConfig) -> tuple[State, Out]:
    c, m = consts, consts.ops

    # 1) Predict: s = exp(prev EMA log s), Q_used = s_Q * Q0; x_hat- = F x_hat+, P- = F P+ F^T + Q_used
    s_prev = torch.exp(state.log_s)
    Q_used = s_prev[..., 0, None, None] * c.Q0
    if c.measurement is Measurement.RADAR:
        prior, J = turn(state.x, c.F[0,1], jacobian=True)
        kf = replace(c.kf0, xk=prior, Pxk=J @ state.P @ m.T(J) + Q_used)
    else:
        kf = kfpredict(m, replace(c.kf0, xk=state.x, Pxk=state.P), c.F, Q_used)

    # 2) Innovation & features: nu = z - H x_hat-, S = H P- H^T + s_R * R0 (uninflated P-);
    #    dz = nu_k - r_{k-1}, r_{k-1} = z_{k-1} - H x_hat+_{k-1} (0 on step 0);
    #    d = nu_tilde^T nu_tilde updates evidence stats before assembling 23-dim features.
    obs = c.measurement
    if obs is Measurement.RADAR and m.defer_errors:
        m.record_error("cholesky", (kf.xk[:, 0].square() + kf.xk[:, 2].square()) < 1.e-12)
    H = obs.jacobian(kf.xk, c.H)
    polar = obs is not Measurement.LINEAR
    hx = obs.h(kf.xk, c.H) if polar else m.mv(H, kf.xk)
    nu = obs.residual(z - hx)
    S = H @ kf.Pxk @ m.T(H) + s_prev[..., 1, None, None] * c.R0
    dz = torch.zeros_like(z)
    if state.z_prev is not None:
        prev = obs.h(state.x, c.H) if polar else m.mv(H, state.x)
        dz = obs.residual(nu - obs.residual(state.z_prev - prev))
    P_ref = c.P_ref
    if obs is Measurement.RADAR:
        # Inverse spherical map has orthogonal columns of length 1, rho, range.
        rho2 = kf.xk[..., :1].square() + kf.xk[..., 2:3].square()
        v = (c.S_ref[0] + rho2*c.S_ref[1] + hx[..., :1].square()*c.S_ref[2])/3
        P_ref = torch.cat((v*P_ref[:6], P_ref[6:].expand_as(v)), -1)
    elif polar:
        # Half the trace of the local inverse-chart covariance, in m².
        P_ref = P_ref * (0.5 * (c.S_ref[0] + hx[..., :1].square() * c.S_ref[1]))
    nu_w, d = whiten(m, nu, S)         # Re-whitened inside features(): preserves training-snapshot autograd graph (bit-exact grads)
    evidence = evidence_update(state.evidence, d, c.ev_threshold)
    feat = features(m, nu, S, kf.Pxk, state.prev_out, dz, evidence,
                    S_ref=c.S_ref, P_ref=P_ref, dz_scale=c.sigma_r)

    # 3) Network: FP64 features -> network dtype (FP32 active; FP64 allowed in C tests) -> GRU & 5 heads -> FP64
    feat32 = feat.to(state.h.dtype)
    out, h = net(feat32, state.h)
    log_lam = out.log_lam.to(torch.float64)
    log_alpha = out.log_alpha.to(torch.float64)
    # 4) Actuators: alpha <- max(alpha, 1); log s <- log s + (log s_net - log s)/20;
    #    b <- clip(b + db * sigma_R, +/-50 * sigma_R);
    #    P_infl = A^(1/2) P- A^(1/2) (A = diag alpha[block]);
    #    R_eff = D^(-1/2) (s_R R0) D^(-1/2) (D = diag lam); z_eff = z - b
    if net.actuator_mask is not None:
        # Single-knob retraining: disabled heads stay out of actions/loss/feedback,
        # and no hidden s or b state accumulates at the identity point.
        log_alpha = log_alpha * 0.0
        if net.actuator_mask == "s_only":
            log_lam = log_lam * 0.0
    if net.symgate:      # symgate variant: hard forward bounds lam <= 1, alpha >= 1 with straight-through backward grad 1
        log_lam = log_lam + (log_lam.clamp(max=0.0) - log_lam).detach()
        log_alpha = log_alpha + (log_alpha.clamp(min=0.0) - log_alpha).detach()
    # alpha >= 1: bit-identical to clamp(min=0) in forward while keeping gradient 1 at log alpha = 0.
    # Since torch 2.14, clamp gives 0 gradient at the boundary, starving the zero-initialized alpha head.
    log_alpha = torch.where(log_alpha < 0.0, torch.zeros_like(log_alpha), log_alpha)
    log_s = state.log_s + (out.log_s.to(torch.float64) - state.log_s) / 20.0
    b = state.b + out.db_unit.to(torch.float64) * c.sigma_r
    bound = net.bias_clip * c.sigma_r
    b = torch.clamp(b, min=-bound, max=bound)
    if net.actuator_mask is not None:
        b = b * 0.0
        if net.actuator_mask == "lam_only":
            log_s = log_s * 0.0
    sqrt_alpha = torch.exp(0.5 * log_alpha)[..., c.alpha_block]
    P_infl = kf.Pxk * sqrt_alpha[..., :, None] * sqrt_alpha[..., None, :]
    inv_sqrt_lam = torch.exp(-0.5 * log_lam)
    R_s = torch.exp(log_s[..., 1])[..., None, None] * c.R0
    R_eff = R_s * inv_sqrt_lam[..., :, None] * inv_sqrt_lam[..., None, :]
    z_eff = z - b
    if polar:
        # kfupdate subtracts H x⁻. Supply a tangent pseudo-measurement so its
        # innovation equals wrap(z - b - h(x⁻)), even across the branch cut.
        u = obs.residual(z_eff - hx)
        z_eff = m.mv(H, kf.xk) + u
    #    Guardrail c (eval only): a = diag P_infl[:2], r = diag R_s, u = z_eff - H x_hat-;
    #    for channels with u^2/(a+r) > c^2: R <- max(R_net, u^2/c^2 - a), and effective
    #    log lam_act = log(r/R) goes into outputs and next-step feedback.
    log_lam_net, guard_changed = log_lam, None
    if cfg.influence_cap is not None:
        if polar:
            a = (H @ P_infl @ m.T(H)).diagonal(dim1=-2, dim2=-1)
        else:
            a = P_infl.diagonal(dim1=-2, dim2=-1)[..., :2]
            u = z_eff - m.mv(H, kf.xk)
        r = R_s.diagonal(dim1=-2, dim2=-1)
        c2 = cfg.influence_cap * cfg.influence_cap
        R_net = R_eff.diagonal(dim1=-2, dim2=-1)
        above = u.square() / (a + r) > c2
        R_guard = torch.where(above, torch.maximum(R_net, u.square() / c2 - a), R_net)
        guard_changed = R_guard > R_net
        log_lam = torch.where(guard_changed, torch.log(r / R_guard), log_lam)
        if bool(guard_changed.any()):
            R_eff = R_eff + torch.diag_embed(R_guard - R_net)

    # 5) KF update: K = P_infl H^T (H P_infl H^T + R_eff)^(-1),
    #    x_hat+ = x_hat- + K (z_eff - H x_hat-), P+ = P_infl - K S K^T
    active = torch.ones(z.shape[0], dtype=torch.bool, device=z.device)
    post, diag = kfupdate(m, replace(kf, Pxk=P_infl), z_eff, active, Hk=H, Rk=R_eff,
                          diagnostics=True)

    # 6) Report: feedback [log lam_act, log alpha, b/sigma_R, log s]; P_rep = Gamma^(1/2) P+ Gamma^(1/2) is reported only, not carried recursively
    prev_out = m.cat((log_lam, log_alpha, b / c.sigma_r, log_s), axis=-1)
    log_gamma = out.log_gamma.to(torch.float64)
    new = State(x=post.xk, P=post.Pxk, h=h, log_s=log_s, b=b, evidence=evidence,
                prev_out=prev_out, z_prev=z)
    return new, Out(x=post.xk, P=post.Pxk, P_rep=report_cov(post.Pxk, log_gamma, c.alpha_block),
                    lam=torch.exp(log_lam), alpha=torch.exp(log_alpha), b=b, s=torch.exp(log_s),
                    log_lam=log_lam, log_lam_net=log_lam_net, log_alpha=log_alpha,
                    log_gamma=log_gamma, status=diag.status, feat=feat32,
                    feedback=prev_out, guard_changed=guard_changed)
