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

import policykf

from .arms import Arm, get_arm, intervene
from .pools import load_registry, verify_file


def implementation_sources() -> list[Path]:
    """List core implementation and model constant files for shard provenance auditing."""
    method = Path(policykf.__file__).resolve().parent
    learned = Path(__file__).resolve().parent / "baselines/learned"
    return [
        method / "datagen/model.py",
        *sorted((method / "core").glob("*.py")),
        *sorted(learned.glob("*.py")),
    ]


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
        from policykf_bench.baselines import learned

        if kind not in learned.KINDS:
            raise ValueError(f"Unknown learned baseline kind: {kind}")
        return _LearnedModel(kind, learned.load_checkpoint(kind, path))
    net, _ = load(path, map_location="cpu")
    net.eval()
    return net


@lru_cache(maxsize=3)
def _gates(width: int) -> list[dict]:
    records = sorted(
        (
            m
            for m in load_registry("models")["models"].values()
            if m["status"] == "active" and m["width"] == width
        ),
        key=lambda m: m["seed"],
    )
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
            out = NetOut(log_lam=zero, log_alpha=zero, db_tilde=zero, log_s=zero, log_gamma=zero)
            h2 = h
        out = intervene(out, feat, self.arm, self.gates, math.log(1e-3), 5.0)
        return out, h2


def run(model: Any, batch: dict, arm: str | Arm) -> dict[str, np.ndarray]:
    """Return per-step x/P/P_rep, effective lam/alpha/b/s/gamma, feedback, and triggers without writing artifacts."""
    from policykf.core.run import EvalPush, RunConfig
    from policykf.core.run import run as core_run

    arm = get_arm(arm) if isinstance(arm, str) else arm
    if isinstance(model, _LearnedModel):
        if arm.name != "plain":
            raise ValueError(
                "Learned baselines only support the 'plain' arm; PolicyKF guardrails/actions do not apply"
            )
        from policykf_bench.baselines import learned

        with torch.inference_mode():
            result = learned.run(model.kind, model.net, batch)
        shape = (*batch["z"].shape[:2], 2)
        # Fill absent PolicyKF action fields with identity placeholders to match the shard schema.
        result = dict(result)
        result.setdefault("P_rep", result["P"])
        for key in ("lambda_act", "alpha", "s", "gamma"):
            result.setdefault(key, np.ones(shape))
        result.setdefault("b", np.zeros(shape))
        result.setdefault("feedback", np.zeros((*shape[:2], 8)))
        result.setdefault("guard_trigger", np.zeros(shape, dtype=bool))
        return _metrics(result, batch)
    net = _Policy(model, arm)
    push = (
        None
        if batch.get("shift") is None
        else EvalPush(
            99, torch.as_tensor(batch["shift"], dtype=torch.float64), batch.get("p_scale", 1.0)
        )
    )
    with torch.inference_mode():
        out = core_run(
            net,
            batch["model"],
            batch["z"],
            batch["x0"],
            RunConfig(influence_cap=arm.influence_cap),
            P0=batch.get("P0_filter"),
            push=push,
        )
    result = {
        key: getattr(out, field).numpy()
        for key, field in dict(
            x="x",
            P="P",
            P_rep="P_rep",
            lambda_act="lam_act",
            alpha="alpha",
            b="b",
            s="s",
            feedback="feedback",
        ).items()
    }
    result["gamma"] = out.log_gamma.exp().numpy()
    result["guard_trigger"] = (
        out.guard_changed.numpy()
        if out.guard_changed is not None
        else np.zeros((*batch["z"].shape[:2], 2), dtype=bool)
    )
    return _metrics(result, batch)


def _metrics(result: dict, batch: dict) -> dict[str, np.ndarray]:
    """Shared error, finiteness, and trigger statistics across all methods, preserving fixed denominator."""
    errors = np.square(result["x"][..., :2] - batch["truth"][..., :2]).sum(-1)
    finite = (
        np.isfinite(result["x"]).all((1, 2))
        & np.isfinite(result["P"]).all((1, 2, 3))
        & np.isfinite(errors).all(1)
    )
    result.update(
        err2_pos=errors,
        finite=finite,
        trigger_steps=result["guard_trigger"].any(-1).sum(1).astype(np.int32),
        channel_hits=result["guard_trigger"].sum(1).astype(np.int32),
    )
    return result
