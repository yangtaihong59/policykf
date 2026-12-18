"""Local fake device/command fixtures for remote-runner tests (no real GPU or pools).

Run from the repository root with third-party pytest plugins disabled if needed:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests/remote
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from policykf.remote import load

FAKE_SMI = """#!/usr/bin/env python3
import json, pathlib, sys
state=json.loads(pathlib.Path(__file__).with_name('gpu.json').read_text())
if any('query-compute-apps' in x for x in sys.argv):
    for i in state.get('busy',[]): print(f'GPU-fake-{i}, 1234, 12')
elif '--query-gpu=memory.free' in sys.argv:
    print(state.get('free', 24000))
else:
    uuid=sys.argv[sys.argv.index('-i')+1]; i=uuid.split('-')[-1]
    print(f'{i}, {uuid}, Fake GPU, {state.get("memory",0)}, fake-driver')
"""

FAKE_JOB = """
import json, os, pathlib, time
out=pathlib.Path(os.environ['POLICYKF_OUTPUT_DIR']); out.mkdir(parents=True)
progress=pathlib.Path(os.environ['POLICYKF_PROGRESS_PATH'])
start=time.time()
for i in range(1,4):
    tmp=progress.with_suffix('.tmp');tmp.parent.mkdir(parents=True,exist_ok=True)
    tmp.write_text(json.dumps(dict(updates=i,loss=1/i)));tmp.replace(progress)
    time.sleep(.07)
(out/'result.json').write_text(json.dumps(dict(start=start,end=time.time(),gpu=os.environ['CUDA_VISIBLE_DEVICES'])))
print('done',flush=True)
"""


@pytest.fixture
def fake_plan(tmp_path: Path):
    import yaml

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    smi = fake_bin / "nvidia-smi"
    smi.write_text(FAKE_SMI)
    smi.chmod(0o755)
    (fake_bin / "gpu.json").write_text(json.dumps(dict(memory=1024)))
    source = tmp_path / "frozen"
    source.mkdir()
    (source / "toy.py").write_text("# Fake job frozen source\n")
    plan = dict(
        # tmux socket name is derived from run_id; pytest-xdist workers can share tmp_path.name, so include the worker id.
        run_id="test-" + os.environ.get("PYTEST_XDIST_WORKER", "main") + "-" + tmp_path.name[:45],
        host="local",
        local_dir=str(tmp_path / "local"),
        local_host=dict(
            root=str(tmp_path / "remote"), python=sys.executable, lock_root=str(tmp_path / "locks")
        ),
        source=dict(root=str(source), frozen=True, include=["."]),
        cards=[dict(index=0, uuid="GPU-fake-0")],
        gpu_hours=1,
        disk_limit_bytes=100 * 1024**2,
        min_free_bytes=1,
        poll_seconds=0.05,
        watch_seconds=0.05,
        startup_grace_seconds=5,
        stop_grace_seconds=0.15,
        stall_seconds=3,
        controller_env=dict(PATH=str(fake_bin) + os.pathsep + os.environ["PATH"]),
        jobs=[dict(name="fake0", kind="command", command=["{python}", "-u", "-c", FAKE_JOB])],
    )
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    normalized = load(path)
    return normalized, path, fake_bin
