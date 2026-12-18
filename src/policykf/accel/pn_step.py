"""PolyNav single-step and full forward pass for PolicyKF (KF in FP64, network in FP32): pn port of the 6 stages in core/step.py.

Source: PolyNav main e900125a examples/learned/robust_tracking.py
(sha256 9d0f8571...19e9).
The 6 stage formulas are preserved line-for-line; the only difference from the example is constant sourcing
so it matches core.run.make_consts on real checkpoints and data pools:

- R0/Q0/F/H/P0 come from the scenario model; S_ref = diag R0, sigma_R = sqrt(diag R0);
- P_ref = net.feature_p_ref_diag (multiplied by r_scen/r_train when pref_r0_scale=True, i.e., P_ref_eff);
- evidence threshold comes from core.features.evidence_threshold (chi2_{2,0.99});
  bias_clip/symgate/actuator_mask come from the network;
- each x0 row is [x_hat0(4), candidate_id, P0(16)], supporting per-trajectory prior P0_filter in prior pools.

Used strictly for forward evaluation and multi-candidate scoring; training and gradients remain in core.step.
Guardrail cap has the same semantics as RunConfig.influence_cap.
Does not support EvalPush/TrainPush (which mutate state between steps); those pools still run via core.run.

Actuator-coupled sections (must be updated alongside core/step.py if actuators change): stage 4 "actions"
(block inflation alpha, per-channel R scaling lam, bias integration/clipping, s EMA, guardrail),
stage 6 feedback vector composition and order (8-dim prev_out fed into next step's features),
and the 5 head output transforms in pn_net. Stages 1, 2, and 5 (predict, features, KF update) depend only
on the KF and feature definitions.
"""
from __future__ import annotations

import math

import numpy as np
import polynav as pn

from policykf.core.features import evidence_threshold

from .pn_net import bank_from_nets, network, shared_weights

RECORD_FIELDS = ('x', 'P', 'P_rep', 'lam', 'alpha', 'b', 's', 'log_lam', 'log_lam_net',
                 'log_alpha', 'log_gamma', 'status', 'feat', 'feedback', 'guard_changed')


def configure(model, nets, *, influence_cap=None, pref_r0_scale=True):
    """Build pn cfg from scenario model and list of candidate networks (same width/layers/variant)."""
    net = nets[0]
    for other in nets[1:]:
        if (other.hidden, other.layers, other.symgate, other.actuator_mask, other.bias_clip,
                other.feature_p_ref_diag, other.r_train) != (
                net.hidden, net.layers, net.symgate, net.actuator_mask, net.bias_clip,
                net.feature_p_ref_diag, net.r_train):
            raise ValueError('All candidates must share architecture, variant flags, and feature references')
    R0 = np.asarray(model.R0, np.float64)
    P_ref = np.asarray(net.feature_p_ref_diag, np.float64)
    if pref_r0_scale:
        r_scen = float(R0[0, 0])
        if not (r_scen > 0 and np.array_equal(R0, np.eye(2)*r_scen) and (net.r_train or 0) > 0):
            raise ValueError('P_ref_eff requires positive isotropic R0 and net.r_train')
        P_ref = P_ref*(r_scen/net.r_train)
    nx = int(model.nx)
    half = nx // 2
    return pn.Struct(F=np.asarray(model.F, np.float64), H=np.asarray(model.H, np.float64),
                     Q0=np.asarray(model.Q0, np.float64), R0=R0, P_ref=P_ref,
                     sigma_r=np.sqrt(np.diag(R0)).copy(), S_ref=np.diag(R0).copy(),
                     alpha_block=np.array([0]*half + [1]*(nx-half), np.int64),
                     threshold=evidence_threshold(2),
                     weights=shared_weights(bank_from_nets(nets), net.hidden, layers=net.layers,
                                            cal_hidden=net.cal_hidden),
                     bias_clip=float(net.bias_clip),
                     use_guard=pn.static(influence_cap is not None),
                     cap=100. if influence_cap is None else float(influence_cap),
                     symgate=pn.static(bool(net.symgate)),
                     actuator_mask=pn.static(net.actuator_mask or 'all'))


def init(cfg, x0):
    return pn.Struct(x=pn.copy(x0[:4]), P=pn.reshape(x0[5:21], (4, 4)),
                     h=pn.zeros(len(cfg.weights.cells)*cfg.weights.width, dtype=pn.float32),
                     log_s=pn.zeros(2), b=pn.zeros(2), evidence=pn.asarray([2., 2., .01, 0.]),
                     prev_out=pn.zeros(8), z_prev=pn.zeros(2), has_previous=pn.asarray(False),
                     candidate=pn.astype(x0[4], pn.int64))


def advance(s, z, cfg):
    with pn.tools.profile.scope('kf_predict'):
        # 1) Predict: use only previous EMA Q scale; matches reference with no extra symmetrization on P-.
        s_prev = pn.exp(s.log_s)
        x_minus = cfg.F @ s.x
        P_minus = cfg.F @ s.P @ cfg.F.T + s_prev[0]*cfg.Q0

    with pn.tools.profile.scope('features'):
        # 2) Innovation, whitening, evidence statistics, and 23-dim features; evidence updates before feature assembly.
        nu = z - cfg.H @ x_minus
        S = cfg.H @ P_minus @ cfg.H.T + s_prev[1]*cfg.R0
        dz = pn.zeros(2)
        if s.has_previous:
            dz = nu - (s.z_prev - cfg.H @ s.x)
        L = pn.cholesky((S+S.T)*.5)
        white, _ = pn.linalg.triangular_solve(L, nu)
        d = pn.sum(white*white)
        exceed = d > cfg.threshold
        ev = s.evidence
        evidence = pn.asarray([ev[0]+(d-ev[0])/50., ev[1]+(d-ev[1])/200.,
                               ev[2]+(pn.astype(exceed, pn.float64)-ev[2])/100.,
                               pn.where(exceed, 0., ev[3]+1.)])
        # Reference feature function whitens a second time; keep the visible 6-segment structure without changing definitions.
        white_feature, _ = pn.linalg.triangular_solve(L, nu)
        d_feature = pn.sum(white_feature*white_feature)
        feat = pn.block([pn.asinh(white_feature), pn.reshape(pn.log1p(d_feature), (1,)),
                         pn.log(pn.diag(S)/cfg.S_ref), pn.log(pn.diag(P_minus)/cfg.P_ref),
                         s.prev_out, dz/cfg.sigma_r,
                         pn.asarray([pn.log1p(evidence[0]), pn.log1p(evidence[1]), evidence[2],
                                     pn.log1p(evidence[3])/math.log1p(400.)])])

    with pn.tools.profile.scope('network_call'):
        # 3) Network: dtype casts are explicit graph ops; entire network runs in FP32.
        feat32 = pn.astype(feat, pn.float32)
        out, hidden = network(feat32, s.h, cfg.weights, s.candidate)
        log_lam = pn.astype(out.log_lam, pn.float64)
        log_alpha = pn.astype(out.log_alpha, pn.float64)

    with pn.tools.profile.scope('actions'):
        # 4) Actions: block inflation, channel R scaling, bias integration, EMA, and optional eval guardrail. [coupled to actuator form]
        if cfg.actuator_mask != 'all':
            log_alpha = log_alpha*0.
            if cfg.actuator_mask == 's_only':
                log_lam = log_lam*0.
        if cfg.symgate:
            log_lam = pn.minimum(log_lam, 0.)
        log_alpha = pn.maximum(log_alpha, 0.)
        log_s = s.log_s + (pn.astype(out.log_s, pn.float64)-s.log_s)/20.
        b = pn.clip(s.b+pn.astype(out.db_unit, pn.float64)*cfg.sigma_r,
                    -cfg.bias_clip*cfg.sigma_r, cfg.bias_clip*cfg.sigma_r)
        if cfg.actuator_mask != 'all':
            b = b*0.
            if cfg.actuator_mask == 'lam_only':
                log_s = log_s*0.
        sqrt_alpha = pn.exp(.5*log_alpha)[cfg.alpha_block]
        P_infl = P_minus*sqrt_alpha[:, None]*sqrt_alpha[None, :]
        inv_sqrt_lam = pn.exp(-.5*log_lam)
        R_s = pn.exp(log_s[1])*cfg.R0
        R_eff = R_s*inv_sqrt_lam[:, None]*inv_sqrt_lam[None, :]
        z_eff = z-b
        log_lam_net = log_lam
        changed = pn.zeros(2, dtype=pn.bool)
        if cfg.use_guard:
            a, r = pn.diag(P_infl)[:2], pn.diag(R_s)
            u = z_eff - cfg.H @ x_minus
            R_net = pn.diag(R_eff)
            c2 = cfg.cap*cfg.cap
            R_guard = pn.where(u*u/(a+r) > c2, pn.maximum(R_net, u*u/c2-a), R_net)
            changed = R_guard > R_net
            log_lam = pn.where(changed, pn.log(r/R_guard), log_lam)
            if pn.any(changed):
                R_eff = R_eff + pn.diag(R_guard-R_net)

    with pn.tools.profile.scope('kf_update'):
        # 5) KF update: preserve reference P - K S K^T plus symmetrization and non-negative diagonal clamp (not Joseph form).
        PHt = P_infl @ cfg.H.T
        Sk = cfg.H @ PHt + R_eff
        solved, status = pn.linalg.solve_spd(Sk, PHt.T)
        K = solved.T
        x = x_minus + K @ (z_eff-cfg.H @ x_minus)
        raw = P_infl - K @ Sk @ K.T
        P = (raw+raw.T)*.5
        P = P + pn.diag(pn.maximum(pn.diag(P), 0.)-pn.diag(P))

    with pn.tools.profile.scope('report'):
        # 6) Report: gamma is not carried recursively; feedback must use post-guardrail actions. [feedback layout coupled to actuator form]
        feedback = pn.block([log_lam, log_alpha, b/cfg.sigma_r, log_s])
        log_gamma = pn.astype(out.log_gamma, pn.float64)
        sg = pn.exp(.5*log_gamma)[cfg.alpha_block]
        result = pn.Struct(x=x, P=P, P_rep=P*sg[:, None]*sg[None, :],
                           lam=pn.exp(log_lam), alpha=pn.exp(log_alpha), b=b, s=pn.exp(log_s),
                           log_lam=log_lam, log_lam_net=log_lam_net, log_alpha=log_alpha,
                           log_gamma=log_gamma, status=status, feat=feat32, feedback=feedback,
                           guard_changed=changed)
        s.x, s.P, s.h, s.log_s, s.b = x, P, hidden, log_s, b
        s.evidence, s.prev_out, s.z_prev, s.has_previous = evidence, feedback, z, pn.asarray(True)
        return s, result


def step(s, inputs, meas, cfg):
    s, out = advance(s, inputs.z[0], cfg)
    pn.record(**{name: getattr(out, name) for name in RECORD_FIELDS})
    return s


# -- Evaluation summary: per-step quantities for bench stats computed on-device; reducible channels reduced in-place --
# NEES matches bench/metrics.nees by definition: e^T C^(-1) e, recording +inf if inputs are non-finite or C is not SPD.
# Device-side unrolled lower-triangular Cholesky computes |L^(-1) e|^2 with SPD criterion (all pivots > 0),
# mathematically equivalent to symmetric eigenvalues > 0 in metrics.
# Pointwise agreement is verified in tests/test_pn_pair.py (including non-SPD, singular, and non-finite cases).
# Because PolyNav freezes a trajectory on solve failure or newly introduced non-finite values, we avoid solve_spd here,
# recording invalid points as NEES_INVALID (-1; valid NEES >= 0) and converting back to +inf on the host.
NEES_INVALID = -1.


def _nees(e, C):
    n = e.shape[0]
    ok = pn.logical_and(pn.all(pn.isfinite(e)), pn.all(pn.isfinite(C)))
    L = [[None]*n for _ in range(n)]
    for j in range(n):
        d = C[j, j]
        for k in range(j):
            d = d - L[j][k]*L[j][k]
        positive = d > 0.
        ok = pn.logical_and(ok, positive)
        L[j][j] = pn.sqrt(pn.where(positive, d, 1.))
        for i in range(j+1, n):
            v = C[i, j]
            for k in range(j):
                v = v - L[i][k]*L[j][k]
            L[i][j] = v/L[j][j]
    total = 0.
    y = []
    for i in range(n):
        v = e[i]
        for k in range(i):
            v = v - L[i][k]*y[k]
        y.append(v/L[i][i])
        total = total + y[i]*y[i]
    ok = pn.logical_and(ok, pn.isfinite(total))
    return pn.where(ok, total, NEES_INVALID)


def eval_step(s, inputs, meas, cfg):
    """For bench stats: err2 (squared position error), nees (4 channels: pos/full for P/P_rep, matching
    metrics.consistency_arrays), bad (non-finite x/P/err2), and guardrail trigger steps & channel hits."""
    s, out = advance(s, inputs.z[0], cfg)
    e = out.x - inputs.truth[0]
    err2 = pn.sum(e[:2]*e[:2])
    nees = pn.asarray([_nees(e[:2], out.P[:2, :2]), _nees(e, out.P),
                       _nees(e[:2], out.P_rep[:2, :2]), _nees(e, out.P_rep)])
    bad = pn.logical_not(pn.logical_and(pn.logical_and(pn.all(pn.isfinite(out.x)),
                                                       pn.all(pn.isfinite(out.P))),
                                        pn.isfinite(err2)))
    pn.record(err2=err2, nees=nees, bad=pn.astype(bad, pn.int64),
              guard_any=pn.astype(pn.any(out.guard_changed), pn.int64),
              guard_hits=pn.sum(pn.astype(out.guard_changed, pn.int64)))
    return s


def eval_plan():
    """Hybrid record plan: keep per-step scalar histories for err2/nees (ARMSE and median NEES are non-mergeable,
    computed on host), and reduce the remaining channels per trajectory on device."""
    from polynav.runtime import RecordPlan, RecordReduce
    return RecordPlan(default=RecordReduce('last'), channels={
        'err2': None, 'nees': None, 'bad': RecordReduce('max'),
        'guard_any': RecordReduce('sum'), 'guard_hits': RecordReduce('sum')})


def run_summary(nets, model, z, x0_hat, truth, *, P0=None, candidate=None, influence_cap=None,
                pref_r0_scale=True, backend='cuda', device='cuda:0', **options):
    """Bench summary forward pass: returns dict(err2_pos [B,T], finite [B], trigger_steps [B] int32,
    channel_hits [B] int32, nees [B,T,4]) and pn result object, matching bench/model_adapter._metrics."""
    cfg = cached_configure(model, list(nets), influence_cap=influence_cap,
                           pref_r0_scale=pref_r0_scale)
    data = dataset(z, x0_hat, model.P0 if P0 is None else P0, candidate)
    data.inputs['truth'] = np.ascontiguousarray(truth, np.float64)
    kw = dict(device=device) if backend == 'cuda' else {}
    r = pn.run(eval_step, init, data, cfg=cfg, backend=backend, precision='numpy2_explicit_v1',
               progress=False, record_plan=eval_plan(), **kw, **options)
    rec = {k: pn.struct.to_numpy(v) for k, v in r.records.items()}
    valid = np.asarray(r.record_valid['bad'], bool)
    finite = valid & (np.asarray(rec['bad']).reshape(len(z)) == 0)
    err2 = np.asarray(rec['err2'], np.float64).reshape(z.shape[:2])
    nees = np.asarray(rec['nees'], np.float64).reshape(*z.shape[:2], 4)
    return dict(err2_pos=err2, finite=finite,
                trigger_steps=np.asarray(rec['guard_any']).reshape(len(z)).astype(np.int32),
                channel_hits=np.asarray(rec['guard_hits']).reshape(len(z)).astype(np.int32),
                nees=np.where(nees < 0, np.inf, nees)), r


def dataset(z, x0_hat, P0, candidate=None) -> pn.NavData:
    """Pack z [B,T,2], x_hat0 [B,4], P0 [4,4] or [B,4,4], and candidate ids [B] (default all 0) into NavData."""
    z = np.ascontiguousarray(z, np.float64)
    B, T = z.shape[:2]
    P0 = np.broadcast_to(np.asarray(P0, np.float64), (B, 4, 4))
    cand = np.zeros(B) if candidate is None else np.asarray(candidate, np.float64)
    x0 = np.concatenate([np.asarray(x0_hat, np.float64).reshape(B, 4), cand[:, None],
                         P0.reshape(B, 16)], axis=1)
    t = np.broadcast_to(np.arange(1., T+1.), (B, T)).copy()
    return pn.NavData(t=t, t0=0., x0=x0, inputs={'z': z},
                      metadata={'candidate_axis': 'x0[4] -> int64', 'P0_axis': 'x0[5:21] -> 4x4'})


_CFG_CACHE: dict = {}


def cached_configure(model, nets, *, influence_cap=None, pref_r0_scale=True):
    """Reuse cfg by content: identical (scenario matrices, weight bytes, variant flags, guardrail, P_ref mode) returns the same object.

    PolyNav caches compiled programs by cfg object identity; constructing a fresh cfg per shard rebuilds (~0.6-1 s each).
    The key hashes state_dict bytes so weight updates never hit a stale cfg.
    """
    import hashlib

    h = hashlib.sha256()
    for a in (model.F, model.H, model.Q0, model.R0):
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    for net in nets:
        for k, v in net.state_dict().items():
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        h.update(repr((net.hidden, net.layers, net.symgate, net.actuator_mask, net.bias_clip,
                       net.feature_p_ref_diag, net.r_train)).encode())
    key = (h.hexdigest(), influence_cap, pref_r0_scale)
    if key not in _CFG_CACHE:
        if len(_CFG_CACHE) >= 16:
            _CFG_CACHE.pop(next(iter(_CFG_CACHE)))
        _CFG_CACHE[key] = configure(model, list(nets), influence_cap=influence_cap,
                                    pref_r0_scale=pref_r0_scale)
    return _CFG_CACHE[key]


def run(nets, model, z, x0_hat, *, P0=None, candidate=None, influence_cap=None,
        pref_r0_scale=True, backend='cuda', device='cuda:0', fields=None, **options):
    """Full forward rollout; returns (records {name: [B,T,...] numpy}, pn result object) with content-cached cfg.

    When fields is given, only those record channels are copied to host numpy arrays (others stay in result.records).
    """
    cfg = cached_configure(model, list(nets), influence_cap=influence_cap,
                           pref_r0_scale=pref_r0_scale)
    data = dataset(z, x0_hat, model.P0 if P0 is None else P0, candidate)
    kwargs = dict(cfg=cfg, backend=backend, precision='numpy2_explicit_v1', progress=False)
    if backend == 'cuda':
        kwargs['device'] = device
    result = pn.run(step, init, data, **kwargs, **options)
    keys = result.records.keys() if fields is None else fields
    return {k: pn.struct.to_numpy(result.records[k]) for k in keys}, result
