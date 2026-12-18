"""Timing driver: fixed inputs, single-core CPU affinity, nice 10, invoking the C bench binary per method/input.

    python3 run_bench.py --out $POLICYKF_DATA/c-bench/timing [--cpu 56]

* Inputs: first trajectory of YH10 / YH16 / YH21 / YH22 from selection1000 (first three match
  paper evidence-B timing inputs), written to timing.bin with SHA-256 recorded.
* Gating: requires both the timing core and its SMT sibling to have < 5% load over 2 s before
  starting; records sibling load during the run (must be < 5% for runs >= 1 s; shorter runs also
  measure 2 s afterward), while the bench binary reports involuntary context switches (nivcsw).
  Failed gates are tagged contaminated and retried (up to 3 attempts) without discarding records.
* Builds: O2-fp64 (primary), O2-fp32 (reference), O3native-fp64 / O3native-fp32 (supplementary).
* Warmup/repeat counts: default 2+7; 1+3 for R-prior on T=5000 YH21 (~1 min per run).
* PolicyKF (C2): ``--policykf WEIGHTS_DIR`` benchmarks all exported models in manifest.json
  (filterable with ``--policykf-models``), using ``--builds`` (primary O2-fp64, O2-fp32, plus
  O2-mixed: KF FP64, network FP32); ``--methods`` can include C1 methods as same-session anchors:

    python3 run_bench.py --out .../timing_policykf --policykf .../weights --methods KF,AORKF \
        --builds bench_o2_fp64,bench_o2_fp32,bench_o2_mixed
  Append supplementary builds (-O3 -march=native, matching C1) to the same directory:

    python3 run_bench.py --out .../timing_policykf --policykf .../weights --methods KF,AORKF \
        --builds bench_o3n_fp64,bench_o3n_fp32 --append
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tests/python"))

BUILDS = ("bench_o2_fp64", "bench_o2_fp32", "bench_o3n_fp64", "bench_o3n_fp32")
NICE_INC = 10
METHODS = (
    ("KF", None),
    ("GPB1", "3,3,1,1e-16"),
    ("R-prior", "5,5,4,1e-16"),
    ("AORKF", None),
    ("SSMKF-S", None),
    ("SWRKF", None),
    ("ASTF", None),
    ("RSTKF", None),
)


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
    except FileNotFoundError:
        return ""


def read(p: str) -> str:
    try:
        return Path(p).read_text().strip()
    except OSError:
        return ""


def cpu_times(cpus):
    out = {}
    for line in Path("/proc/stat").read_text().splitlines():
        a = line.split()
        if a[0] in [f"cpu{c}" for c in cpus]:
            v = list(map(int, a[1:]))
            out[a[0]] = (sum(v[:8]), v[3] + v[4])
    return out


def load(cpus, secs=2.0):
    a = cpu_times(cpus)
    time.sleep(secs)
    b = cpu_times(cpus)
    return {k: round(100 * (1 - (b[k][1] - a[k][1]) / max(1, b[k][0] - a[k][0])), 2) for k in a}


def sibling(cpu: int) -> int:
    s = read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    sib = [int(x) for x in s.replace("-", ",").split(",") if x]
    return [c for c in sib if c != cpu][0]


def machine_info(cpu: int) -> dict:
    info = dict(
        time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        host=platform.node(),
        kernel=platform.release(),
        cpu_model=next(
            (
                ln.split(":", 1)[1].strip()
                for ln in read("/proc/cpuinfo").splitlines()
                if ln.startswith("model name")
            ),
            "",
        ),
        timing_cpu=cpu,
        sibling=sibling(cpu),
        governor=read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"),
        driver=read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_driver"),
        epp=read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/energy_performance_preference"),
        boost=read("/sys/devices/system/cpu/cpufreq/boost"),
        freq_min_khz=read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_min_freq"),
        freq_max_khz=read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_max_freq"),
        affinity=sorted(os.sched_getaffinity(0)),
        nice=os.nice(0),
        gcc_version=sh(["gcc", "--version"]).splitlines()[0] if sh(["gcc", "--version"]) else "",
        gcc_target=sh(["gcc", "-dumpmachine"]).strip(),
        gcc_configured=sh(["bash", "-c", "gcc -v 2>&1 | tail -n 2"]).strip(),
        gcc_O2_defaults=sh(
            [
                "bash",
                "-c",
                "gcc -Q -O2 --help=common 2>/dev/null | "
                "grep -E 'fp-contract|stack-protector|stack-clash|cf-protection|"
                "fast-math|unsafe-math|PIE|pie' | tr -s ' '",
            ]
        ).strip(),
        glibc=sh(["ldd", "--version"]).splitlines()[0] if sh(["ldd", "--version"]) else "",
        lscpu=sh(["lscpu"]),
        make_commands=sh(["make", "-C", str(ROOT), "-n", "-B", "bench"]),
    )
    return info


def build_inputs(out: Path) -> Path:
    import inputs as I

    items = [I.selection(h, 0, 1)[0] for h in ("YH10", "YH16", "YH21", "YH22")]
    p = out / "timing.bin"
    I.write_bin(p, items)
    meta = dict(
        file=str(p),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        items=[
            dict(index=i, name=it.name, T=it.T, source=it.source, sha256=it.sha256)
            for i, it in enumerate(items)
        ],
    )
    (out / "timing-inputs.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", type=int, default=56)
    ap.add_argument("--build-dir", type=Path, default=ROOT / "build")
    ap.add_argument(
        "--compare-influence-cap",
        type=float,
        default=None,
        help="Back-to-back comparison of guard off/on per input (PolicyKF only; same warmup/7-repeat protocol)",
    )
    ap.add_argument("--builds", default=",".join(BUILDS))
    ap.add_argument("--methods", default=",".join(m for m, _ in METHODS))
    ap.add_argument(
        "--policykf",
        default="",
        help="PolicyKF weights directory (output of c/tools/export_weights.py)",
    )
    ap.add_argument(
        "--policykf-models", default="", help="Benchmark only these models (comma-separated)"
    )
    ap.add_argument(
        "--append",
        action="store_true",
        help="Append to existing output directory (timing.csv, attempts.json); save machine info to "
        "machine-<timestamp>.json and verify timing-inputs.json SHA-256 matches",
    )
    args = ap.parse_args()
    if args.compare_influence_cap is not None:
        import math

        cap = args.compare_influence_cap
        if not args.policykf or not math.isfinite(cap) or cap <= 0 or not math.isfinite(cap * cap):
            ap.error("--compare-influence-cap requires --policykf and a positive finite cap")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cpu, sib = args.cpu, sibling(args.cpu)
    global NICE_INC
    NICE_INC = max(0, 10 - os.nice(0))  # Relative nice increment so timed process runs at nice 10
    mpath = out / "machine.json"
    old_inputs = None
    if args.append and mpath.exists():
        mpath = out / f"machine-{time.strftime('%Y%m%dT%H%M%S')}.json"
        old_inputs = json.loads((out / "timing-inputs.json").read_text())["sha256"]
    mpath.write_text(json.dumps(machine_info(cpu), ensure_ascii=False, indent=1))
    binp = build_inputs(out)
    if (
        old_inputs is not None
        and json.loads((out / "timing-inputs.json").read_text())["sha256"] != old_inputs
    ):
        raise SystemExit("Append mode error: timing.bin differs from existing run inputs")
    names = [it["name"] for it in json.loads((out / "timing-inputs.json").read_text())["items"]]
    Ts = [it["T"] for it in json.loads((out / "timing-inputs.json").read_text())["items"]]
    want = set(args.methods.split(",")) if args.methods else set()
    # Timing jobs: (tag, method arg, GPB params, weight file)
    jobs = [(m, "GPB" if par else m, par, None) for m, par in METHODS if m in want]
    if args.policykf:
        wdir = Path(args.policykf)
        only = set(args.policykf_models.split(",")) if args.policykf_models else None
        for m in json.loads((wdir / "manifest.json").read_text())["models"]:
            if only is None or m["name"] in only:
                jobs.append((m["name"], "PolicyKF", None, str(wdir / f"{m['name']}.pkfnet")))

    rows, attempts = [], []
    csvf = out / "timing.csv"
    header_done = csvf.exists()
    for build in args.builds.split(","):
        exe = args.build_dir / build
        for method, marg, par, wfile in jobs:
            if (
                method == "ASTF" and "fp32" in build
            ):  # ASTF does not support FP32 (see c/README.md design trade-off C1-2)
                continue
            if marg != "PolicyKF" and "mixed" in build:  # mixed build only applies to PolicyKF
                continue
            for ti, (name, T) in enumerate(zip(names, Ts, strict=True)):
                caps = (
                    [None, args.compare_influence_cap]
                    if marg == "PolicyKF" and args.compare_influence_cap is not None
                    else [None]
                )
                for influence_cap in caps:
                    warm, rep = (1, 3) if (method == "R-prior" and T > 1000) else (2, 7)
                    cmd = [
                        "nice",
                        "-n",
                        str(NICE_INC),
                        str(exe),
                        str(binp),
                        marg,
                        "--warmup",
                        str(warm),
                        "--repeat",
                        str(rep),
                        "--traj",
                        str(ti),
                        "--header",
                        "--tag",
                        method,
                    ]
                    if par:
                        cmd[cmd.index("--warmup") : cmd.index("--warmup")] = ["--par", par]
                    if wfile:
                        cmd[cmd.index("--warmup") : cmd.index("--warmup")] = ["--weights", wfile]
                    if influence_cap is not None:
                        cmd += ["--influence-cap", str(influence_cap)]
                    for attempt in range(1, 4):
                        # Gate: require < 5% load on both timing core and sibling over preceding 2 s
                        before = load([cpu, sib])
                        while max(before.values()) >= 5:
                            print(f"Waiting for idle CPU {before}", flush=True)
                            time.sleep(10)
                            before = load([cpu, sib])
                        f0 = read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
                        a = cpu_times([sib])
                        t0 = time.time()
                        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
                        wall = time.time() - t0
                        b = cpu_times([sib])
                        f1 = read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
                        k = f"cpu{sib}"
                        sib_during = round(
                            100 * (1 - (b[k][1] - a[k][1]) / max(1, b[k][0] - a[k][0])), 2
                        )
                        # For short runs (<1 s), tick-granularity sibling load is noisy; also measure 2 s after
                        after = load([cpu, sib]) if wall < 1.0 else {}
                        rec = next(csv.DictReader(io.StringIO(res.stdout)))
                        ok = (sib_during < 5 if wall >= 1.0 else True) and all(
                            v < 5 for v in after.values()
                        )
                        rec.update(
                            status="completed" if ok else "contaminated",
                            attempt=attempt,
                            cpu=cpu,
                            sibling=sib,
                            load_before=json.dumps(before),
                            sibling_load_during_run=sib_during,
                            load_after=json.dumps(after),
                            freq_khz_before=f0,
                            freq_khz_after=f1,
                            wall_s=round(wall, 2),
                            nice=os.nice(0) + NICE_INC,
                            command=" ".join(cmd),
                        )
                        if args.compare_influence_cap is not None:
                            rec["influence_cap"] = influence_cap if influence_cap is not None else 0
                        attempts.append(rec)
                        print(
                            f"{build:15s} {method:8s} {name:14s} {float(rec['ns_per_step_median']):14.1f} "
                            f"ns/step  {rec['status']}  {wall:.1f}s",
                            flush=True,
                        )
                        if rec["status"] == "completed":
                            break
                    rows.append(rec)
                    with open(csvf, "a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                        if not header_done:
                            w.writeheader()
                            header_done = True
                        w.writerow(rec)
    ap_path = out / "attempts.json"
    prev = json.loads(ap_path.read_text()) if (args.append and ap_path.exists()) else []
    ap_path.write_text(json.dumps(prev + attempts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
