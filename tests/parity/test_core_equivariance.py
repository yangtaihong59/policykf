"""R7: Amplitude-scaling equivariance (supplementary proposition and D2 finite numerical check) on core reference step.

Two seeds of W32-L2 on the first 64 trajectories x 100 steps of YH09, c = 0.1: scale state, measurement,
and initial estimate by sqrt(c), and scale Q0, R0, and actual filter initial covariance by c.
Under P_ref_eff: max diff across 23-D input features is ~1e-6 (gate < 1e-5), and ARMSE ratio deviates from
sqrt(0.1) by < 1e-7; under an unscaled fixed reference (r_scen / r_train = 1), the ratio deviates noticeably
(> 1%), confirming the test distinguishes the two definitions.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import torch
from tests import _assets as P

from policykf.core import RunConfig, load_checkpoint, run

C = 0.1


def _armse(x: torch.Tensor, truth: np.ndarray) -> float:
    e2 = ((x[..., :2].numpy() - truth[..., :2]) ** 2).sum(-1)  # [N,T]
    return float(np.mean(np.sqrt(e2.mean(-1))))


def test_amplitude_equivariance_c01():
    torch.set_num_threads(4)
    data = P.native("B4", 64)
    assert data["z"].shape[1] == 100 and float(data["R0"][0, 0]) == 100.0
    model = P._model(data)
    a = np.sqrt(C)
    scaled = replace(model, Q0=model.Q0 * C, R0=model.R0 * C, P0=model.P0 * C, x0=model.x0 * a)
    for seed in (2026311101, 2026311201):
        net, _ = load_checkpoint(P.checkpoint(f"W32-L2-resln-push03-{seed}"))
        net.eval()
        with torch.no_grad():
            r = run(net, model, data["z"], data["x0_hat"], RunConfig())
            s = run(net, scaled, data["z"] * a, data["x0_hat"] * a, RunConfig())
            unscaled = copy.copy(net)
            unscaled.r_train = float(
                scaled.R0[0, 0]
            )  # forces r_scen / r_train = 1 (unscaled P_ref)
            old = run(unscaled, scaled, data["z"] * a, data["x0_hat"] * a, RunConfig())
        feat_diff = float((s.feat - r.feat).abs().max())
        ratio = _armse(s.x, data["truth"] * a) / _armse(r.x, data["truth"])
        ratio_old = _armse(old.x, data["truth"] * a) / _armse(r.x, data["truth"])
        print(
            f"seed {seed}: max feature diff {feat_diff:.3g}, ARMSE ratio - sqrt(0.1) = {ratio - a:.3g}, "
            f"legacy ref vs ideal {ratio_old / a - 1:+.2%}"
        )
        assert feat_diff < 1e-5
        assert abs(ratio - a) < 1e-7
        assert abs(ratio_old / a - 1) > 0.01
