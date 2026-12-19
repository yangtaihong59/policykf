"""Fixed-pool fine-tuning: warm-start a released model on a registered tune pool with holdout early stopping.

python -m policykf_bench finetune --recipe R.yaml --seed S --out DIR        (single candidate, data.source=pool)
python -m policykf_bench finetune --recipe R.yaml --pack M.json --out DIR   (vmap-packed candidate group)
"""

from __future__ import annotations

import argparse
import json


def main(argv=None) -> dict:
    from policykf.train.recipe import load_recipe

    p = argparse.ArgumentParser(
        prog="python -m policykf_bench finetune", description="PolicyKF fixed-pool fine-tuning"
    )
    p.add_argument("--recipe", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--pack",
        help="Candidate manifest JSON; explicit seed/overrides per entry, packed via vmap for matching architectures",
    )
    p.add_argument(
        "--resume", action="store_true", help="Packed training only: resume from group-last.pt"
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--max-updates",
        type=int,
        help="Short-run update cap (whole epochs), preserving original cosine period",
    )
    p.add_argument("--override", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--dry-run", action="store_true", help="Print the resolved plan only")
    a = p.parse_args(argv)
    if a.pack:
        from policykf_bench.finetune.group import load_candidates, train_group

        if a.seed is not None:
            p.error(
                "Seeds for --pack come from the candidate manifest; do not pass a shared --seed"
            )
        rows = load_candidates(a.pack, a.recipe, a.override)
        if a.dry_run:
            plan = dict(candidates=rows, out=a.out, max_updates=a.max_updates, resume=a.resume)
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return rows
        return train_group(rows, a.out, a.max_updates, a.resume)
    if a.seed is None or a.resume:
        p.error(
            "Single-candidate fine-tuning requires --seed; --resume is only supported with --pack"
        )
    recipe = load_recipe(a.recipe, a.override)
    if recipe["data"].get("source") != "pool":
        p.error(
            "finetune expects a recipe with data.source=pool; use python -m policykf train otherwise"
        )
    if a.dry_run:
        plan = {"recipe": recipe, "seed": a.seed, "out": a.out, "max_updates": a.max_updates}
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return recipe
    from policykf_bench.finetune.pool import train_pool

    return train_pool(recipe, a.seed, a.out, a.max_updates)
