"""Inference arms: apply policy intervention before the guardrail; recurrent feedback uses final effective actions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class Arm:
    """An arm modifies only the policy; E8/bias-step belong to the pool and do not alter policy identity."""

    name: str
    influence_cap: float | None
    intervention: str = ""
    call_network: bool = True


ARMS = {
    "plain": Arm("plain", None),
    "c100_fb": Arm("c100_fb", 100),
    "lamcap": Arm("lamcap", 100, "lamcap"),
    **{k: Arm(k, 100, k) for k in ("ko_lam", "ko_alpha", "ko_b", "ko_s")},
    "static": Arm("static", 100, "static", False),
    "gate_policy": Arm("gate_policy", 100, "gate_policy"),
}


def get_arm(name: str) -> Arm:
    """Explicit registry lookup; raises KeyError on unknown arm without dynamic imports."""
    return ARMS[name]


def _hat(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    x = np.clip(x, knots[0], knots[-1])
    i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    u = (x - knots[i]) / (knots[i + 1] - knots[i])
    a = np.zeros((len(x), len(knots)))
    j = np.arange(len(x))
    a[j, i], a[j, i + 1] = 1 - u, u
    return a


def intervene(
    out: Any, feat: torch.Tensor, arm: Arm, gates: list[dict], log_min: float, shift_c: float
) -> Any:
    """Knockout zeroes the target head; ko_b starts at zero with db_tilde=0 so bias never integrates."""
    action = arm.intervention
    fields = {"ko_lam": "log_lam", "ko_alpha": "log_alpha", "ko_b": "db_tilde", "ko_s": "log_s"}
    if action in fields:
        key = fields[action]
        return replace(out, **{key: torch.zeros_like(getattr(out, key))})
    if action == "lamcap":
        # Preserve original tensor/LSBs when unclamped; the guardrail may further reduce lambda afterwards.
        return (
            replace(out, log_lam=out.log_lam.clamp(max=0)) if bool((out.log_lam > 0).any()) else out
        )
    if action in ("static", "gate_policy"):
        if not gates:
            raise ValueError(
                "static/gate_policy requires the 5-seed P5 distilled gates for this width"
            )
        logd = feat[:, 2].double().numpy()
        lam = 0.0
        for spec in gates:
            pred = _hat(logd, np.asarray(spec["knots"][0])) @ spec["coef"] + spec["intercept"]
            lam += np.exp(np.clip(pred[:, :2], log_min, -log_min * np.exp(-shift_c)))
        scalar = (lam / len(gates)).mean(1, keepdims=True)
        return replace(
            out, log_lam=torch.as_tensor(np.repeat(np.log(scalar), 2, 1), dtype=out.log_lam.dtype)
        )
    return out
