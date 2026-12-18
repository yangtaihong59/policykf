"""GPU numerical gate comparing eager reference, fused-kf, and full-graph capture paths."""

from __future__ import annotations

import argparse
import json

import torch

from policykf.accel.contract import (
    GRAD_RTOL,
    assert_run_within_contract,
    grad_deviation,
    run_fields,
)
from policykf.core.net import PolicyKFNet
from policykf.core.run import RunConfig, run
from policykf.datagen.data import sample_batch
from policykf.datagen.model import trackset
from policykf.train.loop import cal_mask
from policykf.train.loss import LossWeights, policykf_loss

SEED = 2026311201


def checks(hidden=32, layers=2, *, batch=64, steps=400, net=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for numerical verification; no skip or CPU fallback")
    device, model = torch.device("cuda:0"), trackset()
    torch.manual_seed(SEED)
    net = (PolicyKFNet(hidden=hidden, layers=layers) if net is None else net).to(device)
    if net.r_train is None:
        net.r_train = float(model.R0[0, 0])

    def data(k):
        return sample_batch(
            model,
            batch,
            steps,
            SEED,
            0,
            k,
            mix="balanced_persistence_f10m_v1",
            p0_profile="random_p0_v1",
        ).to_torch(device)

    d = data(0)

    def execute(mode, truncate=None):
        return run(
            net,
            model,
            d["z"],
            d["x0_hat"],
            RunConfig(truncate=truncate),
            P0=d["P0_filter"],
            compiled=mode,
        )

    with torch.no_grad():
        out = execute("fused-kf")
        assert all(
            torch.equal(getattr(out, k), torch.ones_like(getattr(out, k)))
            for k in ("lam_act", "alpha", "s")
        )
        assert (out.b == 0).all() and (out.log_gamma == 0).all()
        g = torch.Generator().manual_seed(SEED + 5)
        for head in (net.head_lam, net.head_alpha, net.head_db, net.head_s, net.head_cal):
            head.weight.add_((torch.randn(head.weight.shape, generator=g) * 0.02).to(device))

    def grads(mode):
        net.zero_grad(set_to_none=True)
        out = execute(mode, 100)
        loss, parts = policykf_loss(
            out,
            d,
            LossWeights(),
            nll="robust",
            mse_reference=100.0,
            cal_mask=cal_mask(d, ("F5", "H3")),
            label_weight=None,
        )
        loss.backward()
        return parts, [
            None if p.grad is None else p.grad.detach().clone() for p in net.parameters()
        ]

    evidence = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    # Bare graph checks bitwise forward parity only; training verification uses the required fused-kf (full graph).
    for mode in ("graph", "fused-kf"):
        with torch.no_grad():
            a, b = execute("eager"), execute(mode)
            evidence[mode] = assert_run_within_contract(run_fields(a), run_fields(b))
            if mode == "graph":
                assert all(torch.equal(v, run_fields(b)[k]) for k, v in run_fields(a).items())
        if mode == "graph":
            continue
        ref, rg = grads("eager")
        first, fg = grads(mode)
        replay, pg = grads(mode)
        gd, rd = grad_deviation(rg, fg), grad_deviation(fg, pg)
        assert gd <= GRAD_RTOL and rd <= GRAD_RTOL, (gd, rd)
        assert all(g is None or torch.isfinite(g).all() for g in fg + pg)
        evidence[mode].update(
            grad_rel=gd, replay_grad_rel=rd, loss_ref=ref, loss_first=first, loss_replay=replay
        )
    d = data(1)
    ref, rg = grads("eager")
    new, ng = grads("fused-kf")
    gd = grad_deviation(rg, ng)
    assert gd <= GRAD_RTOL, gd
    with torch.no_grad():
        evidence["changed_batch"] = assert_run_within_contract(
            run_fields(execute("eager")), run_fields(execute("fused-kf"))
        )
    evidence["changed_batch"].update(grad_rel=gd, loss_ref=ref, loss_new=new)
    print(json.dumps(evidence, ensure_ascii=False, allow_nan=False), flush=True)
    print("Compiled-path smoke check: PASS", flush=True)
    return evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--gru-layers", type=int, default=2)
    a = p.parse_args()
    checks(a.hidden, a.gru_layers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
