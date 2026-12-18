"""Training recipe: a single YAML (configs/recipes/*.yaml) specifies all training parameters;
CLI overrides only seed, output, and dotted overrides.

Overrides use ``section.key=value`` (values parsed as YAML, e.g. net.hidden=16, device=cpu)
and may only modify keys already present in the recipe.
When device is ``auto``, it resolves to ``cuda:0`` if CUDA is available else ``cpu`` upon loading.
Keys in the ``net`` section map directly to constructor arguments of core.net.PolicyKFNet.
"""

from __future__ import annotations

import copy
import inspect

import yaml

from policykf.core.net import PolicyKFNet
from policykf.paths import resource_path

SECTIONS = {
    "net": set(inspect.signature(PolicyKFNet).parameters),
    "model": {"q", "r", "T"},
    "data": {"mix", "p0_profile", "T", "batch", "steps_per_epoch", "push_prob", "bias_step_prob"},
    "val": {"seed", "per_family"},
    "optim": {"epochs", "lr", "weight_decay", "clip", "truncate", "microbatch"},
    "loss": {
        "nll",
        "w_mse",
        "w_label",
        "w_reg",
        "w_scale",
        "w_cal",
        "push_label_mask",
        "cal_exclude_families",
    },
}

# Optional keys (defaults preserve standard 2D linear tracking): measurement models and Lorenz variants.
OPTIONAL = {
    "model": {"polar", "radar"},
    "net": {"radar", "lorenz", "lorenz_dim", "alpha_max", "leaky_bias"},
}


def load_recipe(path, overrides=()) -> dict:
    recipe = copy.deepcopy(yaml.safe_load(resource_path(path).read_text()))
    for item in overrides:
        key, sep, raw = item.partition("=")
        *parents, leaf = key.strip().split(".")
        node = recipe
        for p in parents:
            node = node[p]
        if not sep or leaf not in node:
            raise KeyError(f"Override must be an existing key=value in recipe: {item!r}")
        node[leaf] = yaml.safe_load(raw)
    pool = recipe.get("data", {}).get("source") == "pool"
    sections = dict(SECTIONS)
    if pool:
        sections.pop("val")
        sections.update(
            init={"checkpoint", "sha256"},
            output={"holdout_errors"},
            early_stop={"metric", "arm", "patience", "min_delta"},
            data={
                "source",
                "pool",
                "split_seed",
                "train_count",
                "holdout_count",
                "T",
                "batch",
                "steps_per_epoch",
                "push_prob",
                "bias_step_prob",
            },
        )
    if pool and "window" in recipe["data"]:
        sections["data"] = sections["data"] | {"window"}
    if recipe.get("schema") not in ("policykf.recipe.v1", "lrkf.recipe.v1") or set(recipe) != {
        "schema",
        "name",
        "device",
        "compile",
        *sections,
    }:
        raise ValueError("Recipe top-level keys or schema mismatch")
    if recipe["device"] == "auto":
        import torch

        recipe["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    if recipe["compile"] not in ("eager", "graph", "fused-kf"):
        raise ValueError("compile must be one of eager, graph, or fused-kf")
    for section, keys in sections.items():
        extra = set(recipe[section]) - keys
        required = keys - OPTIONAL.get(section, set())
        if not required <= set(recipe[section]) or not extra <= OPTIONAL.get(section, set()):
            raise ValueError(
                f"Recipe section {section!r} keys must match {sorted(keys | OPTIONAL.get(section, set()))}"
            )
    if pool:
        if recipe["output"]["holdout_errors"] not in {"summary", "full"}:
            raise ValueError("holdout_errors must be 'summary' or 'full'")
        d, stop = recipe["data"], recipe["early_stop"]
        if "window" in d:
            w = d["window"]
            if (
                set(w) != {"length", "seed"}
                or not isinstance(w["length"], int)
                or w["length"] < 1
                or not isinstance(w["seed"], int)
                or w["seed"] < 0
            ):
                raise ValueError(
                    "Fixed window must specify positive integer length and non-negative seed"
                )
        if (
            d["T"] != "pool"
            or d["push_prob"] != 0
            or d["bias_step_prob"] != 0
            or d["train_count"] <= 0
            or d["holdout_count"] <= 0
            or d["batch"] <= 0
            or d["train_count"] % d["batch"]
            or d["steps_per_epoch"] != d["train_count"] // d["batch"]
        ):
            raise ValueError(
                "Fixed pool must use native length with no injected perturbations and train_count == batch * steps_per_epoch"
            )
        if stop["patience"] < 1 or stop["min_delta"] < 0:
            raise ValueError("Fixed-pool early stopping requires patience >= 1 and min_delta >= 0")
    return recipe
