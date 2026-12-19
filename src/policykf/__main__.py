"""PolicyKF method CLI: python -m policykf train (benchmark commands live in python -m policykf_bench)."""

from __future__ import annotations

import sys

BENCH_COMMANDS = (
    "polar-preview",
    "eval",
    "stats",
    "report",
    "numbers",
    "tune",
    "datagen",
    "pools",
    "baselines",
)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] and argv[0] in BENCH_COMMANDS:
        print(f"use: python -m policykf_bench {argv[0]}", file=sys.stderr)
        return 2
    if argv[:1] != ["train"]:
        print("usage: python -m policykf train --recipe R.yaml --seed S --out DIR", file=sys.stderr)
        return 2
    from policykf.train.loop import main as train

    train(argv[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
