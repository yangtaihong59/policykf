"""Synthetic CPU checkpoint / fake training entry point only; verifies observation and verification boundaries without training models."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from policykf.remote import read, sha, write
from policykf.remote.controller import verify


@pytest.mark.parametrize("bad", [False, True])
def test_verify_checkpoint_and_archive_loss(fake_plan, bad):
    p, _, _ = fake_plan
    out = Path(p["remote_dir"]) / "training/model"
    out.mkdir(parents=True)
    source = Path(p["remote_dir"]) / "source"
    source.mkdir()
    (source / "loss.py").write_text("# Fake loss source, untrained\n")
    ckpt = out / "final.pt"
    torch.save(dict(updates=4, model=dict(w=torch.tensor([float("nan") if bad else 1.0]))), ckpt)
    digest = sha(ckpt)
    ckpt.with_suffix(".pt.sha256").write_text(digest)
    write(
        out / "summary.json",
        dict(
            updates=4, early_stopped=False, epochs_completed=2, final_checkpoint=dict(sha256=digest)
        ),
    )
    write(out / "config.json", dict(torch=torch.__version__))
    job = dict(
        name="model",
        kind="training",
        expected_updates=4,
        expected_epochs=2,
        checkpoint="final.pt",
        loss_files=["loss.py"],
        expected_config=dict(torch=torch.__version__),
    )
    if bad:
        with pytest.raises(FloatingPointError, match="nonfinite checkpoint"):
            verify(p, job, out)
    else:
        result = verify(p, job, out)
        assert result["checkpoint_tensors_finite"] and result["checkpoint_sha256"] == digest
        artifact = Path(p["remote_dir"]) / "artifacts/model"
        assert sha(artifact / "loss.py") == sha(source / "loss.py")
        assert read(artifact / "training-reference.json")["job"]["expected_updates"] == 4


@pytest.mark.parametrize("nan_gradient", [False, True])
def test_observer_counts_updates_and_rejects_gradient_nan(tmp_path, nan_gradient):
    package = tmp_path / "policykf"
    package.mkdir()
    import policykf as installed_policykf

    package_dir = Path(installed_policykf.__file__).resolve().parent
    package_root = package_dir.parent
    # Share the installed remote implementation with the fake train module.
    (package / "__init__.py").write_text(f"__path__.append({str(package_dir)!r})\n")
    (package / "train").mkdir()
    (package / "train/__init__.py").write_text("")
    (package / "train/loop.py").write_text("""
import json,os,pathlib,torch
def atomic_write_json(path,value):
 p=pathlib.Path(path);t=p.with_suffix('.tmp');t.write_text(json.dumps(value));t.replace(p)
def main(argv):
 p=pathlib.Path(os.environ['POLICYKF_PROGRESS_PATH'])
 t=torch.nn.Parameter(torch.tensor([1.]));t.grad=torch.tensor([float(os.environ['FAKE_GRAD'])])
 torch.nn.utils.clip_grad_norm_([t],1.)
 for i in (1,2):atomic_write_json(p,dict(status='training',updates=i,loss=1.))
""")
    job = tmp_path / "job.json"
    write(
        job,
        dict(
            name="fake",
            resolved_command=[sys.executable, "-m", "policykf.train"],
            expected_updates=2,
        ),
    )
    progress = tmp_path / "progress.json"
    # Override caller PYTHONPATH and resolve the explicitly specified policykf package from a temporary directory.
    env = dict(
        os.environ,
        PYTHONPATH=str(tmp_path) + os.pathsep + str(package_root),
        POLICYKF_PROGRESS_PATH=str(progress),
        FAKE_GRAD="nan" if nan_gradient else "1",
    )
    result = subprocess.run(
        [sys.executable, "-m", "policykf.remote.controller", "--job", str(job)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert (result.returncode != 0) == nan_gradient, result.stderr
    if nan_gradient:
        assert "nonfinite gradient norm" in result.stderr
    else:
        rows = [json.loads(x) for x in progress.with_suffix(".jsonl").read_text().splitlines()]
        assert [x["updates"] for x in rows] == [1, 2]
