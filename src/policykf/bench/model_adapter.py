"""Single model invocation point; bench calls active models via core.checkpoint and core.run."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .arms import Arm, get_arm, intervene
from .pools import load_registry, verify_file


def implementation_sources() -> list[Path]:
    """List core implementation and model constant files for shard provenance auditing."""
    root = Path(__file__).resolve().parents[1]
    return [root / "datagen/model.py", *sorted((root / "core").glob("*.py")),
        *sorted((root / "baselines/learned").glob("*.py"))]

@dataclass(frozen=True)
class _LearnedModel:
    kind: str
    net: Any


def load_checkpoint(entry: dict) -> Any:
    """Load CPU checkpoint after verifying registered SHA, preserving weight and sidecar checks."""
    from policykf.core.checkpoint import load_checkpoint as load

    path = verify_file(entry["path"], entry["sha256"])
    kind = entry.get("kind", "policykf")
    if kind != "policykf":
        from policykf.baselines import learned

        if kind not in learned.KINDS:
            raise ValueError(f"Unknown learned baseline kind: {kind}")
        return _LearnedModel(kind, learned.load_checkpoint(kind, path))
    net, _ = load(path, map_location="cpu")
    net.eval()
    return net

@lru_cache(maxsize=3)
def _gates(width: int) -> list[dict]:
    records = sorted((m for m in load_registry("models")["models"].values()
            if m["status"] == "active" and m["width"] == width), key=lambda m: m["seed"],)
    if len(records) != 5:
        raise ValueError("P5 gates require 5 active seeds per width")
    specs = []
    for record in records:
        gate = record["gate_policy"]
        # Read only registered, SHA-verified historical fits; never refit during evaluation.
        with verify_file(gate["path"], gate["sha256"]).open("rb") as stream:
            specs.append(pickle.load(stream))
    return specs

class _Policy:
    def __init__(self, net, arm: Arm):
        self.net, self.arm = net, arm
        self.gates = _gates(net.hidden) if arm.name in ("static", "gate_policy") else []

    def __getattr__(self, key):
        return getattr(self.net, key)

    def __call__(self, feat, h):
        if self.arm.call_network:
            out, h2 = self.net(feat, h)
        else:
            from policykf.core.net import NetOut

            zero = torch.zeros((len(feat), 2), dtype=torch.float32)
            out = NetOut(log_lam=zero, log_alpha=zero, db_unit=zero, log_s=zero, log_gamma=zero)
            h2 = h
        out = intervene(out, feat, self.arm, self.gates, math.log(1e-3), 5.0)
        return out, h2

EXECUTORS = ("torch_cpu", "polynav")


def check_executor(executor: str, pool_kind: str | None = None, arm: str | Arm | None = None,
                   kind: str = "policykf") -> None:
    """polynav only covers active PolicyKF on unperturbed pools with non-intervening arms; raise instead of falling back."""
    if executor not in EXECUTORS:
        raise ValueError(f"Unknown executor {executor!r}; valid choices are {EXECUTORS}")
    if executor == "torch_cpu":
        return
    if kind != "policykf":
        raise ValueError("polynav executor only supports PolicyKF checkpoints; use torch_cpu for learned baselines")
    if pool_kind in ("e8", "bias_step"):
        raise ValueError(f"Pool kind {pool_kind!r} includes push/step interventions unsupported by polynav; use torch_cpu")
    if arm is not None:
        a = get_arm(arm) if isinstance(arm, str) else arm
        if a.intervention or not a.call_network:
            raise ValueError(f"Arm {a.name!r} uses action intervention unsupported by polynav; use torch_cpu")


LAST_POLYNAV: dict = {}  # Diagnostic timings (init/build/kernel/d2h...) from most recent polynav forward pass


def _run_polynav(net, batch: dict, arm: Arm) -> dict[str, np.ndarray]:
    """PolyNav CUDA full forward pass (policykf.accel.pn_step); produces same keys as core.run then runs _metrics."""
    import os

    from policykf.accel import pn_step

    if batch.get("shift") is not None:
        raise ValueError("Batch contains EvalPush, unsupported by polynav; use torch_cpu")
    rec, res = pn_step.run([net], batch["model"], batch["z"], batch["x0"],
                           P0=batch.get("P0_filter"), influence_cap=arm.influence_cap,
                           backend="cuda", device=os.environ.get("POLICYKF_PN_DEVICE", "cuda:0"),
                           fields=("x", "P", "P_rep", "lam", "alpha", "b", "s", "feedback",
                                   "log_gamma", "guard_changed"))
    LAST_POLYNAV.clear()
    LAST_POLYNAV.update({k: v for k, v in res.execution.items()
                         if k.endswith("_s") and isinstance(v, (int, float))})
    result = {key: rec[field] for key, field in dict(x="x", P="P", P_rep="P_rep", lambda_act="lam",
              alpha="alpha", b="b", s="s", feedback="feedback").items()}
    result["gamma"] = np.exp(rec["log_gamma"])
    result["guard_trigger"] = np.asarray(rec["guard_changed"], dtype=bool)
    return _metrics(result, batch)


def run_summary(model: Any, batch: dict, arm: str | Arm) -> dict[str, np.ndarray]:
    """polynav summary forward pass: computes err2/NEES and reduces guardrail/non-finite counts on device, returning shard arrays only.

    Returns the same shard keys as _metrics (err2_pos/finite/trigger_steps/channel_hits) plus
    nees [n, T, 4], matching _metrics and metrics.consistency_arrays.
    """
    import os

    from policykf.accel import pn_step

    arm = get_arm(arm) if isinstance(arm, str) else arm
    check_executor("polynav", arm=arm,
                   kind="baseline" if isinstance(model, _LearnedModel) else "policykf")
    if batch.get("shift") is not None:
        raise ValueError("Batch contains EvalPush, unsupported by polynav; use torch_cpu")
    values, res = pn_step.run_summary([model], batch["model"], batch["z"], batch["x0"],
                                      batch["truth"], P0=batch.get("P0_filter"),
                                      influence_cap=arm.influence_cap,
                                      device=os.environ.get("POLICYKF_PN_DEVICE", "cuda:0"))
    LAST_POLYNAV.clear()
    LAST_POLYNAV.update({k: v for k, v in res.execution.items()
                         if k.endswith("_s") and isinstance(v, (int, float))})
    return values


def run(model: Any, batch: dict, arm: str | Arm, executor: str = "torch_cpu"
        ) -> dict[str, np.ndarray]:
    """Return per-step x/P/P_rep, effective lam/alpha/b/s/gamma, feedback, and triggers without writing artifacts.

    executor="torch_cpu" (default) uses core.run; "polynav" uses PolyNav CUDA forward pass, restricted to
    active PolicyKF on unperturbed pools with plain/c100_fb arms (all other combinations raise).
    """
    from policykf.core.run import EvalPush, RunConfig
    from policykf.core.run import run as core_run

    arm = get_arm(arm) if isinstance(arm, str) else arm
    check_executor(executor, arm=arm,
                   kind="baseline" if isinstance(model, _LearnedModel) else "policykf")
    if executor == "polynav":
        return _run_polynav(model, batch, arm)
    if isinstance(model, _LearnedModel):
        if arm.name != "plain":
            raise ValueError("Learned baselines only support the 'plain' arm; PolicyKF guardrails/actions do not apply")
        from policykf.baselines import learned

        with torch.inference_mode():
            result = learned.run(model.kind, model.net, batch)
        shape = (*batch["z"].shape[:2], 2)
        # Fill absent PolicyKF action fields with identity placeholders to preserve legacy shard schema.
        result = dict(result)
        result.setdefault("P_rep", result["P"])
        for key in ("lambda_act", "alpha", "s", "gamma"):
            result.setdefault(key, np.ones(shape))
        result.setdefault("b", np.zeros(shape))
        result.setdefault("feedback", np.zeros((*shape[:2], 8)))
        result.setdefault("guard_trigger", np.zeros(shape, dtype=bool))
        return _metrics(result, batch)
    net = _Policy(model, arm)
    push = (None if batch.get("shift") is None else EvalPush(
            99, torch.as_tensor(batch["shift"], dtype=torch.float64), batch.get("p_scale", 1.0)))
    with torch.inference_mode():
        out = core_run(net, batch["model"], batch["z"], batch["x0"],
            RunConfig(influence_cap=arm.influence_cap), P0=batch.get("P0_filter"), push=push,)
    result = {key: getattr(out, field).numpy() for key, field in dict(x="x", P="P", P_rep="P_rep",
            lambda_act="lam", alpha="alpha", b="b", s="s", feedback="feedback",).items()}
    result["gamma"] = out.log_gamma.exp().numpy()
    result["guard_trigger"] = (out.guard_changed.numpy() if out.guard_changed is not None
        else np.zeros((*batch["z"].shape[:2], 2), dtype=bool))
    return _metrics(result, batch)


def _metrics(result: dict, batch: dict) -> dict[str, np.ndarray]:
    """Shared error, finiteness, and trigger statistics across all methods, preserving fixed denominator."""
    errors = np.square(result["x"][..., :2] - batch["truth"][..., :2]).sum(-1)
    finite = (np.isfinite(result["x"]).all((1, 2)) & np.isfinite(result["P"]).all((1, 2, 3))
        & np.isfinite(errors).all(1))
    result.update(err2_pos=errors, finite=finite,
        trigger_steps=result["guard_trigger"].any(-1).sum(1).astype(np.int32),
        channel_hits=result["guard_trigger"].sum(1).astype(np.int32),)
    return result
