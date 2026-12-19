"""Cross-scenario transfer evaluation with fixed source parameters; adapts only target nominal inputs
and invokes existing author evaluators.

This entry point is decoupled from the active tuning source closure and never searches parameters
or mutates source runs.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.io import savemat

from policykf_bench.metrics import position_metrics
from policykf_bench.pools import get_pool, verify_file
from policykf_bench.rollout import available_memory_bytes, load_batch, write_json
from policykf_bench.tune.evaluators import evaluate

_CELLS: dict = {}
Q_SCALES = [1, *range(5, 56, 5)]


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def guard(root: Path) -> None:
    if min(shutil.disk_usage(root).free, available_memory_bytes()) < 40 * 1024**3:
        raise RuntimeError("needs_decision: transfer disk/memory below 40GiB")


def nominal_input(
    model: dict, z: np.ndarray, x0: np.ndarray, truth: np.ndarray, p0: np.ndarray
) -> dict:
    """Provide both legacy native and regular input fields for the same target without any filter equations."""
    if z.ndim != 2 or z.shape[1] != 2 or truth.shape != (len(z), 4):
        raise ValueError("incompatible state/measurement dimensions")
    fields = {k: np.asarray(model[k]) for k in ("F", "H", "Q0", "R0")}
    if fields["F"].shape != (4, 4) or fields["H"].shape != (2, 4):
        raise ValueError("incompatible nominal model dimensions")
    fields.update(P0=p0, z=z.T, x0_hat=x0.reshape(4, 1))
    fields.update({f"lh_{k}": fields[k] for k in ("F", "H", "Q0", "R0", "P0", "z", "x0_hat")})
    fields["lh_truth"] = np.column_stack([np.asarray(model["x0"]).reshape(4), truth.T])
    # Structural Q candidate scales from the original mixture_STKF; base uses target nominal Q0, stacked 48x4.
    fields["Qk"] = np.concatenate([s * fields["Q0"] for s in Q_SCALES])
    return fields


def normalize(root: Path, name: str, pool: dict) -> dict:
    """Write target inputs once; preserve per-trajectory P0 and original record order, keeping source data read-only."""
    out = root / "derived/transfer/inputs" / name
    meta = out / "manifest.json"
    source = dict(
        kind=pool["kind"],
        n=pool["n"],
        T=pool["T"],
        input_shas=(
            [r["sha256"] for r in pool["records"]] if "records" in pool else [pool["sha256"]]
        ),
    )
    if meta.exists():
        saved = read(meta)
        assert saved["source"] == source
        return saved["cell"]
    guard(root)
    records = []
    batch = None if pool["kind"] == "native" else load_batch(pool, 0, pool["n"])
    for i in range(pool["n"]):
        if i % 100 == 0:
            guard(root)
        if batch is None:
            r = pool["records"][i]
            with np.load(verify_file(r["path"], r["sha256"]), allow_pickle=False) as a:
                model = {k: a[k] for k in ("F", "H", "Q0", "R0", "x0")}
                z = a["z"][0] if "x_true" in a else a["z"].T
                truth = a["x_true"][0] if "x_true" in a else a["truth"][:, 1:].T
                x0 = a["x0_hat"].reshape(4)
                p0 = a["P0"]
        else:
            m = batch["model"]
            model = {k: getattr(m, k) for k in ("F", "H", "Q0", "R0", "x0")}
            z, truth, x0 = (batch[k][i] for k in ("z", "truth", "x0"))
            # Prior populations must use per-trajectory prior P0 from file; never broadcast nominal P0.
            p0 = batch["P0_filter"][i] if pool["kind"] == "prior" else m.P0
        values = nominal_input(model, z, x0, truth, p0)
        mat = out / f"{i:04d}/generation/input.mat"
        mat.parent.mkdir(parents=True, exist_ok=True)
        savemat(mat, values, do_compression=False)
        npz = mat.parent.parent / "input.npz"
        np.savez(
            npz,
            **{k: values[k] for k in ("F", "H", "Q0", "R0", "P0")},
            x0=model["x0"],
            x0_hat=x0[None],
            z=z[None],
            x_true=truth[None],
        )
        records.append(
            dict(path=str(npz), sha256=digest(npz), mat=str(mat), mat_sha256=digest(mat))
        )
    cell = dict(
        kind="native", n=pool["n"], T=pool["T"], records=records, input_root=str(out), alpha=0
    )
    write_json(meta, dict(source=source, cell=cell, source_read_only=True))
    return cell


def initialize(cells: dict) -> None:
    global _CELLS
    _CELLS = cells
    # Each worker and its Octave child share an isolated process group so resource guards can cleanly terminate in-flight work.
    os.setsid()
    os.nice(19)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"


def trajectory(job: tuple) -> tuple:
    method, params, source_home, target, i = job
    cell = dict(_CELLS[target], home=source_home)
    started = time.monotonic()
    e = evaluate(method, params, cell, [i])
    return i, e, os.getpid(), time.monotonic() - started


def evaluate_cell(
    executor: ProcessPoolExecutor,
    root: Path,
    source: dict,
    variant: str,
    target: str,
    cell: dict,
    limit: int | None = None,
) -> dict:
    params = source["parameters"][variant]
    ident = identity(
        dict(
            source=source["key"],
            method=source["method"],
            params=params,
            target=target,
            inputs=[r["sha256"] for r in cell["records"]],
            evaluator_sha=digest(Path(__file__)),
        )
    )
    count = limit or cell["n"]
    tag = source["key"].replace("@", "-") + "/" + variant + "/" + target
    base = root / ("scratch/transfer-preflight-v2" if limit else "derived/transfer/errors") / tag
    final = root / "results/transfer/cells" / f"{tag}.json"
    if not limit and final.exists():
        saved = read(final)
        assert saved["identity"] == ident
        return saved
    base.mkdir(parents=True, exist_ok=True)
    err = np.empty((count, cell["T"]))
    futures = {}
    pids = set()
    durations = []
    started = time.monotonic()
    done = 0
    for i in range(count):
        file = base / f"{i:04d}.npz"
        if file.exists():
            with np.load(file, allow_pickle=False) as a:
                assert str(a["identity"]) == ident
                err[i : i + 1] = a["err2_pos"]
            done += 1
        else:
            futures[
                executor.submit(trajectory, (source["method"], params, source["home"], target, i))
            ] = file
    try:
        pending = set(futures)
        while pending:
            guard(root)
            completed, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in completed:
                i, e, pid, elapsed = future.result()
                assert e.shape == (1, cell["T"])
                err[i : i + 1] = e
                path = futures[future]
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp, err2_pos=e, identity=ident)
                temp.replace(path)
                pids.add(pid)
                durations.append(elapsed)
                done += 1
            if done % 10 == 0 or done == count:
                write_json(
                    root / "results/transfer/progress.json",
                    dict(
                        status="pending_running",
                        source=source["key"],
                        variant=variant,
                        target=target,
                        done=done,
                        total=count,
                        elapsed_seconds=time.monotonic() - started,
                        worker_pids=sorted(pids),
                        updated_unix=time.time(),
                    ),
                )
    except BaseException:
        for f in futures:
            f.cancel()
        for worker in executor._processes.values():
            try:
                os.killpg(worker.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise
    result = dict(
        source=source["key"],
        source_home=source["home"],
        variant=variant,
        target=target,
        parameters=params,
        identity=ident,
        metrics=position_metrics(err),
        worker_pids=sorted(pids),
        evaluation_seconds=sum(durations),
        wall_seconds=time.monotonic() - started,
        per_trajectory_seconds=durations,
        errors_path=str(base),
        complete=True,
    )
    if limit:
        result["errors_preview"] = err.tolist()
    else:
        # Compact final artifact stores per-trajectory RMSE; per-step errors remain rebuildable derived data.
        path = final.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, rmse=np.sqrt(err.mean(1)), tail_rmse=np.sqrt(err[:, -50:].mean(1))
        )
        result["per_trajectory_seconds"] = dict(
            n=len(durations), mean=float(np.mean(durations)) if durations else None
        )
        write_json(final, result)
    return result


def ready_sources(protocol: dict) -> list[dict]:
    sources = []
    for c in protocol["sources"]:
        path = Path(c["comparison"])
        if path.exists():
            result = read(path)
            params = result.get("selected_params", result.get("row", {}).get("chosen_params"))
            if isinstance(params, str):
                params = json.loads(params)
            assert isinstance(params, dict) and set(params) == set(c["parameters"]["default"])
            sources.append(
                dict(
                    c, parameters=dict(c["parameters"], new=params), comparison_sha256=digest(path)
                )
            )
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.workers <= min(12, len(os.sched_getaffinity(0)) - 1):
        raise ValueError("transfer workers must fit effective CPUs and be 2..12")
    protocol = read(args.protocol)
    root = Path(protocol["task_root"])
    guard(root)
    for name, sha in protocol["source_files"].items():
        assert digest(Path(name)) == sha, name
    lock_path = root / "results/transfer/controller.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ident = dict(
            pid=os.getpid(), start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().split()[21]
        )
        write_json(root / "results/transfer/controller.json", ident)
        write_json(
            root / "results/transfer/TASK_STATE.json",
            dict(
                status="pending_running",
                complete=False,
                stage="normalize_target_inputs",
                controller=ident,
                protocol_sha256=digest(args.protocol),
                preflight_only=args.preflight,
                updated_unix=time.time(),
            ),
        )
        cells = {name: normalize(root, name, get_pool(name)) for name in protocol["targets"]}
        seen = set()
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=get_context("spawn"),
            initializer=initialize,
            initargs=(cells,),
        ) as executor:
            while True:
                sources = ready_sources(protocol)
                for source in sources:
                    saved_source = root / "results/transfer/sources" / f"{source['key']}.json"
                    if saved_source.exists():
                        assert read(saved_source) == source
                    else:
                        write_json(saved_source, source)
                    if source["key"] in seen:
                        continue
                    if not args.preflight:
                        # Verify bitwise parity on each newly ready source's native input before starting transfer cells.
                        original = get_pool(source["home"])
                        if source["method"].get("protocol") == "regular":
                            original.update(
                                home=source["home"],
                                alpha=0,
                                input_root=protocol["regular_input_roots"][source["home"]],
                            )
                        check = evaluate_cell(
                            executor,
                            root,
                            source,
                            "new",
                            source["home"],
                            cells[source["home"]],
                            limit=2,
                        )
                        expected = np.concatenate(
                            [
                                evaluate(
                                    source["method"], source["parameters"]["new"], original, [i]
                                )
                                for i in range(2)
                            ]
                        )
                        np.testing.assert_array_equal(check["errors_preview"], expected)
                        write_json(
                            root
                            / "results/transfer/preflight"
                            / f"{source['key']}-original-input-parity.json",
                            dict(
                                source=source["key"],
                                bitwise_equal=True,
                                n=2,
                                source_comparison_sha256=source["comparison_sha256"],
                            ),
                        )
                    if args.preflight:
                        # Full duration covering native/regular sources and prior P0; native check runs serial reference.
                        targets = list(dict.fromkeys([source["home"], "prior-F1", "YH21"]))
                        for target in targets:
                            r = evaluate_cell(
                                executor, root, source, "new", target, cells[target], limit=2
                            )
                            serial = [
                                evaluate(
                                    source["method"],
                                    source["parameters"]["new"],
                                    dict(cells[target], home=source["home"]),
                                    [i],
                                )
                                for i in range(2)
                            ]
                            np.testing.assert_array_equal(
                                r["errors_preview"], np.concatenate(serial)
                            )
                            write_json(
                                root
                                / "results/transfer/preflight"
                                / f"{source['key']}-{target}.json",
                                r,
                            )
                    else:
                        for target in protocol["targets"]:
                            if target == source["home"]:
                                continue  # Home-cell column reuses existing post-selection results without duplicating completed runs.
                            for variant in ("new", "default", "old"):
                                evaluate_cell(
                                    executor, root, source, variant, target, cells[target]
                                )
                    seen.add(source["key"])
                state = dict(
                    status="pending_running",
                    complete=False,
                    controller=ident,
                    sources_done=sorted(seen),
                    sources_ready=len(sources),
                    sources_total=len(protocol["sources"]),
                    protocol_sha256=digest(args.protocol),
                    updated_unix=time.time(),
                )
                if args.preflight or len(seen) == len(protocol["sources"]):
                    state.update(status="completed", complete=True, preflight_only=args.preflight)
                    write_json(root / "results/transfer/TASK_STATE.json", state)
                    return
                write_json(root / "results/transfer/TASK_STATE.json", state)
                time.sleep(30)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        # Preserve full exception trace in logs; never disguise infrastructure failures as numerical divergence or success.
        import sys

        if "--protocol" in sys.argv:
            p = read(Path(sys.argv[sys.argv.index("--protocol") + 1]))
            write_json(
                Path(p["task_root"]) / "results/transfer/TASK_STATE.json",
                dict(
                    status="requires_review" if "needs_decision" in str(exc) else "failed",
                    complete=False,
                    error=repr(exc),
                    updated_unix=time.time(),
                ),
            )
        raise
