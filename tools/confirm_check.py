"""Point B1-B8 at their confirmation pools and write configs/experiments/paper/confirm-check.yaml.

The script edits a copy of pools.manifest.json (in --manifest or $POLICYKF_ASSETS/pools.manifest.json)
and writes configs/experiments/paper/confirm-check.yaml inside the checkout given by --repo.
Run it in a separate copy (for example a ``git worktree``), never in your main checkout.

Record digests come from src/policykf/datagen/seeds/<B>/sha256-confirm.txt (B4/B7/B8) or
sha256-confirm-python.txt (B1/B2/B3/B5/B6), so every file is verified on load.

Example::

    python -m policykf datagen --bench B2 --split confirm --out $POLICYKF_ASSETS/pool-confirm-B2-native
    git worktree add --detach ../policykf-confirm-check
    python tools/confirm_check.py --repo ../policykf-confirm-check
    cd ../policykf-confirm-check
    python -m policykf eval   --exp configs/experiments/paper/confirm-check.yaml
    python -m policykf stats  --exp configs/experiments/paper/confirm-check.yaml
    python -m policykf report --exp configs/experiments/paper/confirm-check.yaml

To evaluate your own freshly trained checkpoint without manually editing ``configs/models.yaml``::

    python tools/confirm_check.py --repo ../policykf-confirm-check --no-baselines \
        --extra-ckpt my-w32=outputs/train-w32/epoch_200.pt --only-extra-ckpts
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

BENCHES = tuple(f"B{i}" for i in range(1, 9))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo", required=True, type=Path, help="checkout to modify (use a separate copy)"
    )
    parser.add_argument(
        "--bench", nargs="+", choices=BENCHES, help="only these benchmarks (default: all eight)"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="path to pools.manifest.json (default: $POLICYKF_ASSETS/pools.manifest.json)",
    )
    parser.add_argument(
        "--no-baselines",
        action="store_true",
        help="omit compare.baselines so confirm-check runs without baseline error arrays",
    )
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        help="local baselines directory to record under compare.baselines_dir",
    )
    parser.add_argument(
        "--baseline-source",
        choices=("auto", "local", "release"),
        help="baseline resolution policy to record under compare.baseline_source",
    )
    parser.add_argument(
        "--extra-ckpt",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="register a local PolicyKF checkpoint into <repo>/configs/models.yaml and add it to confirm-check.yaml (repeatable)",
    )
    parser.add_argument(
        "--only-extra-ckpts",
        action="store_true",
        help="evaluate only --extra-ckpt models in confirm-check.yaml (requires --extra-ckpt)",
    )
    args = parser.parse_args(argv)
    if args.only_extra_ckpts and not args.extra_ckpt:
        parser.error("--only-extra-ckpts requires at least one --extra-ckpt NAME=PATH")
    benches = [b for b in BENCHES if not args.bench or b in args.bench]
    root = args.repo.resolve()
    manifest_src = args.manifest or (
        Path(os.environ["POLICYKF_ASSETS"]) / "pools.manifest.json"
        if os.environ.get("POLICYKF_ASSETS")
        else root / "configs/manifests/pools.manifest.json"
    )
    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    for bench in benches:
        name = f"pool-confirm-{bench}-native"
        folder = root / f"src/policykf/datagen/seeds/{bench}"
        sha_file = folder / "sha256-confirm.txt"
        if not sha_file.exists():
            sha_file = folder / "sha256-confirm-python.txt"
        lines = sha_file.read_text(encoding="utf-8").split("\n")
        records = []
        for line in filter(None, lines):
            digest, rel = line.split("  ", 1)
            records.append({"path": f"$POLICYKF_ASSETS/{name}/{rel}", "sha256": digest})
        manifest[bench]["path"] = f"$POLICYKF_ASSETS/{name}"
        manifest[bench]["records"] = records
        print(f"{bench}: {len(records)} records -> $POLICYKF_ASSETS/{name}")
    manifest_dst = root / "configs/manifests/pools.manifest.json"
    manifest_dst.parent.mkdir(parents=True, exist_ok=True)
    manifest_dst.write_text(json.dumps(manifest), encoding="utf-8")
    exp = yaml.safe_load(
        (root / "configs/experiments/paper/paper-seeds5.yaml").read_text(encoding="utf-8")
    )
    exp["name"] = "confirm-check"
    exp["pools"] = list(benches)
    if args.extra_ckpt:
        from policykf.bench.pools import model_record_from_checkpoint, parse_extra_ckpt

        models_path = root / "configs/models.yaml"
        models_reg = yaml.safe_load(models_path.read_text(encoding="utf-8"))
        added_names: list[str] = []
        for item in args.extra_ckpt:
            ckpt_name, ckpt_path = parse_extra_ckpt(item)
            if ckpt_name in added_names:
                raise ValueError(f"Duplicate --extra-ckpt name: {ckpt_name!r}")
            record = model_record_from_checkpoint(
                ckpt_path,
                default_recipe=str(exp.get("recipe") or "push03"),
                config_dir=root / "configs",
            )
            record.pop("path_resolved", None)
            models_reg["models"][ckpt_name] = record
            added_names.append(ckpt_name)
            print(f"registered {ckpt_name} -> {record['path']} (sha256={record['sha256'][:12]}...)")
        models_path.write_text(yaml.safe_dump(models_reg, sort_keys=False), encoding="utf-8")
        if args.only_extra_ckpts:
            exp["models"] = added_names
        else:
            existing = list(exp["models"])
            exp["models"] = existing + [m for m in added_names if m not in existing]
    compare = exp.setdefault("compare", {})
    if args.no_baselines:
        compare["baselines"] = {}
    else:
        if "baselines" in compare:
            compare["baselines"] = {
                b: compare["baselines"][b] for b in benches if b in compare["baselines"]
            }
        if args.baselines_dir is not None:
            compare["baselines_dir"] = str(args.baselines_dir.expanduser().resolve())
        if args.baseline_source is not None:
            compare["baseline_source"] = args.baseline_source
    out = root / "configs/experiments/paper/confirm-check.yaml"
    out.write_text(yaml.safe_dump(exp, sort_keys=False), encoding="utf-8")
    print(f"wrote {out} and {manifest_dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
