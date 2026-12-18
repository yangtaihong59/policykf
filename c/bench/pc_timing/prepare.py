"""Build timing binaries from a read-only copy of the C source, preserving per-repeat init durations and raw step timings."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from inputs import (
    BAYES,
    BUILD,
    CT,
    MAIN,
    MODELS,
    OTHERS,
    OUT,
    P7,
    SL,
    C,
    sha,
    trajectories,
)

sys.path.insert(0, str(C / "tools"))
import export_weights as ex  # noqa: E402


def replace(path: Path, old: str, new: str) -> None:
    src = path.read_text()
    assert src.count(old) == 1
    path.write_text(src.replace(old, new))


def compile_timers() -> None:
    for src, label, precision in [
        (P7 / "c_snapshot", "p7", "fp64"),
        (C, "current", "mixed"),
    ]:
        dest = BUILD / label
        dest.mkdir()
        for sub in ["src", "include", "bench", "tests"]:
            shutil.copytree(
                src / sub,
                dest / sub,
                ignore=shutil.ignore_patterns("pc_timing", "__pycache__"),
            )
        shutil.copy(src / "Makefile", dest)
        bench = dest / "bench/bench.c"
        replace(bench, "runs_ns_per_step\\n", "runs_ns_per_step,init_runs_ns\\n")
        replace(
            bench,
            '        printf("\\n");\n        fflush(stdout);',
            "        for (r = warm; r < warm + rep; r++)\n"
            '            printf("%s%.0f", r == warm ? "," : ";", inits[r]);\n'
            '        printf("\\n");\n        fflush(stdout);',
        )
        targets = ["build/bench_o2_" + precision]
        if precision == "mixed":
            targets.append("build/libpolicykf_mixed.so")
        subprocess.run(["make", "CC=gcc", *targets], cwd=dest, check=True)
    mb = BUILD / "p7/mb-timing.c"
    shutil.copy(P7 / "c_snapshot/mb-timing.c", mb)
    replace(mb, "double mb_t0;", "double mb_start=mb_clock(),mb_t0;")
    replace(
        mb,
        "static double mb_elapsed_ns;",
        "static double mb_elapsed_ns,mb_init;\ndouble mb_init_ns(void){return mb_init;}",
    )
    replace(
        mb,
        "mb_elapsed_ns=mb_clock()-mb_t0;",
        "mb_elapsed_ns=mb_clock()-mb_t0;mb_init=mb_t0-mb_start;",
    )
    subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-Iinclude",
            "-shared",
            "-fPIC",
            "mb-timing.c",
            "src/policykf_kf.c",
            "-Wl,-z,defs",
            "-lm",
            "-o",
            "build/mb.so",
        ],
        cwd=mb.parent,
        check=True,
    )


def prepare() -> None:
    trajectories(MAIN)
    trajectories(BAYES)
    loader, threshold = ex.import_source(ex.SOURCE_FINAL)
    manifest = {}
    for tag in MODELS + OTHERS:
        if tag in MODELS:
            src = P7 / "weights"
        elif tag.startswith(("W16", "W32")):
            src = (
                SL
                / (
                    "cpu-W16-L1-seed" + tag[-10:]
                    if tag.startswith("W16")
                    else "cpu-W32-L1"
                )
                / "c-timing/weights"
            )
            assert sha(src.parent / "timing.bin") == sha(BAYES / "timing.bin")
        else:
            src = CT / "weights"
        old = json.loads((src / f"{tag}.json").read_text())
        blob = src / f"{tag}.pkfnet"
        if not blob.is_file():
            blob = src / f"{tag}.lrkfnet"
        assert sha(blob) == old["file_sha256"]
        ckpt = Path(old["checkpoint"])
        assert sha(ckpt) == old["checkpoint_sha256"]
        if tag in MODELS:
            meta = old
        else:
            meta = ex.export(
                ckpt,
                tag,
                BUILD / "weights",
                loader,
                threshold,
                old["checkpoint_sha256"],
            )
            assert blob.read_bytes()[320:] == Path(meta["file"]).read_bytes()[320:]
        manifest[tag] = {
            k: meta[k]
            for k in [
                "checkpoint",
                "checkpoint_sha256",
                "file",
                "file_sha256",
                "r_train",
            ]
        }
    (OUT / "weights.json").write_text(json.dumps(manifest, indent=2))
    compile_timers()


if __name__ == "__main__":
    prepare()
