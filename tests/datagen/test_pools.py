"""Reference digests for `python -m policykf_bench pools`: format and coverage of configs/l96-pools.sha256.

Reads configuration files only; does not generate data.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from policykf_bench import content_check
from policykf_bench.datagen import pools
from policykf_bench.l96 import holdout as holdout40
from policykf_bench.l96.splits import SPLITS

SHA_FILE = Path(__file__).resolve().parents[2] / "configs" / "l96-pools.sha256"
LINE = re.compile(r"[0-9a-f]{64}  (data-l96-\S+\.npz)")


def test_l96_sha256_covers_every_generated_file_once():
    names = []
    for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
        m = LINE.fullmatch(line)
        assert m, line
        names.append(m.group(1))
    expected = {
        f"data-l96-40c-pools/{s}/{i}.npz" for s in pools.L96C_SPLITS for i in range(SPLITS[s][1])
    }
    expected |= {f"data-l96-40d-{s}.npz" for s in holdout40.SETS}
    assert len(names) == len(set(names)) == 302
    assert set(names) == expected


def test_manifest_digests_include_l96_entries():
    known = pools._manifest_digests(require_pools_manifest=False)
    assert "data-l96-40d-tune.npz" in known
    assert "data-l96-40c-pools/eval/199.npz" in known


def test_content_manifest_covers_all_single_file_pools():
    man_path = content_check.content_manifest_path()
    assert man_path.is_file()
    raw = json.loads(man_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["sketch_version"] == content_check.SKETCH_VERSION
    files = raw["files"]
    expected = {f"pool-prior-{f}.npz" for f in pools.PRIOR_FAMILIES}
    expected |= {f"pool-long-{f}-T{T}.npz" for f, T in pools.LONG_CELLS}
    expected |= {f"pool-perturb-{b}.npz" for b in pools.PERTURB_EVENTS}
    expected |= {f"data-l96-40d-{s}.npz" for s in holdout40.SETS}
    assert expected.issubset(files)
    assert len(files) == 72
    # Every registered approx pool must have only its declared approx keys in approx mode.
    for name, spec in files.items():
        approx = {k for k, v in spec["arrays"].items() if v["mode"] == "approx"}
        assert approx == set(content_check.APPROX_ARRAYS_BY_POOL.get(name, ()))
    # l96d SHA-256 digests must match configs/l96-pools.sha256.
    known_l96 = pools._manifest_digests(require_pools_manifest=False)
    for split in holdout40.SETS:
        name = f"data-l96-40d-{split}.npz"
        assert files[name]["sha256"] in known_l96[name]
