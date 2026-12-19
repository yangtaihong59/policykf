"""Fixed CLI entry point: train / polar-preview / eval / stats / report / numbers / remote / tune / datagen / pools / baselines (static dispatch)."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "train",
            "polar-preview",
            "eval",
            "stats",
            "report",
            "numbers",
            "remote",
            "tune",
            "datagen",
            "pools",
            "baselines",
        ),
    )
    args = parser.parse_args(argv[:1])
    rest = argv[1:]
    if args.command == "polar-preview":
        from policykf.bench.polar_preview import main as preview

        preview(rest)
        return 0
    if args.command == "tune":
        from policykf.tune.cli import main as tune

        return tune(rest)
    if args.command == "datagen":
        from policykf.datagen.native_recipe import main as datagen

        return datagen(rest)
    if args.command == "pools":
        from policykf.datagen.pools import main as pools

        return pools(rest)
    if args.command == "baselines":
        from policykf.baselines.pool54 import main as baselines

        return baselines(rest)
    if args.command == "train":
        from policykf.train.loop import main as train

        train(rest)
        return 0
    if args.command == "remote":
        from policykf.remote.__main__ import main as remote

        return remote(rest)
    if args.command == "numbers":
        from policykf.bench.numbers import check_ledger_sources, read_ledger

        p = argparse.ArgumentParser(description="Verify N-key ledger and sources")
        p.add_argument("--ledger", required=True)
        p.add_argument("--dry-run", action="store_true")
        a = p.parse_args(rest)
        rows = read_ledger(a.ledger)
        result = (
            {"entries": len(rows), "writes": False} if a.dry_run else check_ledger_sources(rows)
        )
        print(json.dumps(result, ensure_ascii=False))
        return 0
    return bench_main([args.command, *rest])


def bench_main(argv: list[str] | None = None) -> int:
    from pathlib import Path

    from policykf.bench.rollout import apply_extra_ckpts, load_experiment, plan

    parser = argparse.ArgumentParser(description="Fixed PolicyKF bench experiment")
    parser.add_argument("command", choices=("eval", "stats", "report"))
    parser.add_argument("--exp", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--extra-ckpt",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Evaluate an ad-hoc local PolicyKF checkpoint without editing configs/models.yaml (repeatable)",
    )
    parser.add_argument(
        "--only-extra-ckpts",
        action="store_true",
        help="Evaluate only the --extra-ckpt checkpoints instead of the models listed in --exp",
    )
    parser.add_argument(
        "--out-name",
        default=None,
        help="Override the experiment output directory name under $POLICYKF_OUTPUT_ROOT",
    )
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        default=None,
        help="Optional directory with locally generated baselines (overrides $POLICYKF_BASELINES_DIR)",
    )
    parser.add_argument(
        "--baseline-source",
        choices=("auto", "local", "release"),
        default=None,
        help="Baseline resolution policy: auto (local-first, default), local, or release",
    )
    args = parser.parse_args(argv)
    spec = apply_extra_ckpts(
        load_experiment(args.exp),
        args.extra_ckpt,
        only_extra=args.only_extra_ckpts,
        name=args.out_name,
    )
    jobs = plan(spec)
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    command=args.command,
                    output=spec["output"],
                    shards=len(jobs),
                    plan=[j["identity"] for j in jobs],
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    from policykf.bench.aggregate import calculate
    from policykf.bench.report import render_experiment
    from policykf.bench.rollout import evaluate, write_json

    try:
        if args.command == "eval":
            evaluate(spec)
        if args.command in ("eval", "stats"):
            calculate(spec, baselines_dir=args.baselines_dir, baseline_source=args.baseline_source)
        render_experiment(spec)
        write_json(
            Path(spec["output"]) / "events/pipeline.json",
            dict(status="completed", command=args.command),
        )
    except BaseException as exc:
        write_json(
            Path(spec["output"]) / "events/pipeline.json",
            dict(status="failed", command=args.command, error=repr(exc)),
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
