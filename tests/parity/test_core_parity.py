"""Zero-initialized network is bitwise identical to nominal KF (CPU, FP64).

Reads the first 16 trajectories of B3 (YH16) dev pool; skips if the pool is missing,
with a hint to generate it via ``python -m policykf pools --kind bench``.
"""

from __future__ import annotations

import numpy as np
import torch
from tests import _assets as P


def test_zero_init_equals_nominal_kf():
    """Zero-initialized network: per-step x and P match kf_primitives nominal KF (Q0, R0, zero bias) bitwise."""
    from policykf.core import PolicyKFNet, RunConfig, run
    from policykf.core.kf_primitives import kfcreate, kfpredict, kfupdate, matrix_ops

    torch.manual_seed(5)
    data = P.native("B3", 16)
    model = P._model(data)
    for hidden, layers in ((16, 1), (32, 2), (16, 4)):
        net = PolicyKFNet(hidden=hidden, layers=layers).eval()
        net.r_train = 100.0
        with torch.no_grad():
            out = run(net, model, data["z"], data["x0_hat"], RunConfig())
        ops = matrix_ops("torch", (16,), device="cpu", compile_steps=False)
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64))  # noqa: E731
        kf = kfcreate(ops, t(data["x0_hat"]), t(model.P0))
        active = torch.ones(16, dtype=torch.bool)
        for k in range(data["z"].shape[1]):
            kf = kfpredict(ops, kf, t(model.F), t(model.Q0))
            kf, _ = kfupdate(ops, kf, t(data["z"][:, k]), active, Hk=t(model.H), Rk=t(model.R0))
            assert torch.equal(out.x[:, k], kf.xk) and torch.equal(out.P[:, k], kf.Pxk)
        for name in ("lam", "alpha", "s"):
            assert torch.equal(getattr(out, name), torch.ones_like(getattr(out, name)))
        assert torch.equal(out.b, torch.zeros_like(out.b))
        assert torch.equal(out.P_rep, out.P)
