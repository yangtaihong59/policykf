"""Unified CLI entry point for remote execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import load, read
from .watch import launch, pull, status, watch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PolicyKF remote launch/watch/pull/status")
    parser.add_argument("command", choices=("launch", "watch", "pull", "status"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read plan only with zero writes and no remote connection",
    )
    parser.add_argument("--once", action="store_true", help="Check once and exit (watch only)")
    a = parser.parse_args(argv)
    p = load(a.plan.absolute())
    if a.dry_run:
        result = dict(
            command=a.command,
            run_id=p["run_id"],
            host=p["connection"]["name"],
            remote_dir=p["remote_dir"],
            local_dir=p["local_dir"],
            socket=p["socket"],
            jobs=[j["name"] for j in p["jobs"]],
            cards=p["cards"],
            writes=False,
        )
    else:
        if a.command != "launch":
            # Later edits to the original YAML must not silently redirect an already-launched run.
            frozen = read(Path(p["local_dir"]) / "plan.json")
            if not frozen or frozen["run_id"] != p["run_id"]:
                raise ValueError("missing or mismatched frozen launch plan")
            p = frozen
        if a.command == "watch":
            result = watch(p, once=a.once)
        else:
            result = {"launch": launch, "pull": pull, "status": status}[a.command](p)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
