"""Run two independent follow-up batches on the original tuning-batch physical core after the main batch finishes, without modifying main batch outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import measure
from inputs import OUT, sha


def followup(preview: bool, cpu: int, sibling: int | None) -> None:
    assert len(list((OUT / "blocks").glob("main-*-ok.json"))) == 420
    assert (
        not any((OUT / "blocks").glob("anchor-*-ok.json"))
        or (OUT / "followup.sha256").exists()
    )
    digest = sha(Path(__file__))
    if not preview:
        fingerprint = OUT / "followup.sha256"
        if fingerprint.exists():
            assert digest == fingerprint.read_text().strip()
        else:
            fingerprint.write_text(digest + "\n")
    measure.CPU, measure.SIB = cpu, sibling
    if preview:
        measure.BUILD = measure.BUILD / "followup"
    measure.run(preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--cpu",
        type=int,
        default=int(os.environ.get("PC_TIMING_FOLLOWUP_CPU", str(measure.CPU))),
        help="Pinned logical CPU ID for follow-up batch",
    )
    parser.add_argument(
        "--sibling",
        type=int,
        default=(
            int(os.environ["PC_TIMING_FOLLOWUP_SIBLING"])
            if os.environ.get("PC_TIMING_FOLLOWUP_SIBLING")
            else None
        ),
        help="SMT sibling logical CPU ID (auto-detected from sysfs by default)",
    )
    args = parser.parse_args()
    followup(args.preview, args.cpu, args.sibling)
