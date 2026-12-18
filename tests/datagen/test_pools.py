"""Reference digests for `python -m policykf pools`: format and coverage of configs/l96-pools.sha256.

Reads configuration files only; does not generate data.
"""
from __future__ import annotations

import re
from pathlib import Path

from policykf.datagen import pools
from policykf.l96 import holdout as holdout40
from policykf.l96.splits import SPLITS

SHA_FILE = Path(__file__).resolve().parents[2] / "configs" / "l96-pools.sha256"
LINE = re.compile(r"[0-9a-f]{64}  (data-l96-\S+\.npz)")


def test_l96_sha256_covers_every_generated_file_once():
    names = []
    for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
        m = LINE.fullmatch(line)
        assert m, line
        names.append(m.group(1))
    expected = {f"data-l96-40c-pools/{s}/{i}.npz"
                for s in pools.L96C_SPLITS for i in range(SPLITS[s][1])}
    expected |= {f"data-l96-40d-{s}.npz" for s in holdout40.SETS}
    assert len(names) == len(set(names)) == 302
    assert set(names) == expected


def test_manifest_digests_include_l96_entries():
    known = pools._manifest_digests(require_pools_manifest=False)
    assert "data-l96-40d-tune.npz" in known
    assert "data-l96-40c-pools/eval/199.npz" in known
