"""C implementation parity check (FP64 vs Python/numba reference, descriptive FP32 report), writing full outputs to the result directory.

Usage (cores 56-63, nice 10):
    python3 parity.py --out $POLICYKF_DATA/c-bench/parity

Each job is a (method, trajectory) pair executed in parallel via ProcessPoolExecutor (workers = available cores - 1).
Each job saves its own npz (per-step errors, iteration counts), and the parent merges summary.json and summary.md
in deterministic order.
FP64 criterion: full-tensor L2 relative difference <= 1e-10 for both x and P (unrelaxed). Failing items include
three diagnostics:
  * Teacher-forced single-step max relative difference (feeding Python's previous posterior into C step);
  * Whether per-step iteration counts match Python and the first mismatching step;
  * Python's own amplification of a 1-ulp perturbation to x0_hat (same L2 metric).
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TOL = 1e-10
HUANG = ("AORKF", "SSMKF-S", "SWRKF", "ASTF", "RSTKF")
TEACHER = ("KF", "AORKF", "SSMKF-S", "ASTF", "RSTKF")  # Methods whose full state is (x, P)
METHODS = ("KF", "GPB1", "R-prior") + HUANG


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------


def build_inputs(n_sel: int, n_oof: int):
    import inputs as I

    items = []
    for home in ("YH10", "YH16", "YH22"):
        items += I.selection(home, 0, n_sel)
    items += I.selection("YH21", 0, 1)
    for cell in I.oof_cells():
        items += I.oof(cell, 0, n_oof)
    return items


def build_jobs(items, n_sel_rprior: int):
    jobs = []
    for it in items:
        for m in METHODS:
            if m == "R-prior":
                sel = it.home in ("YH10", "YH16", "YH22") and int(it.name[-4:]) <= n_sel_rprior
                oof_ok = it.home == "GENERIC" and it.T == 200 and it.name.endswith("-000")
                if not (sel or oof_ok or it.home == "YH21"):
                    continue
            jobs.append((m, it.name))
    cost = {
        "R-prior": 100.0,
        "ASTF": 2.0,
        "RSTKF": 2.0,
        "SSMKF-S": 1.5,
        "SWRKF": 1.5,
        "AORKF": 1.0,
        "GPB1": 0.3,
        "KF": 0.1,
    }
    T = {it.name: it.T for it in items}
    jobs.sort(key=lambda j: -cost[j[0]] * T[j[1]])
    return jobs


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------


def l2rel(a: np.ndarray, b: np.ndarray) -> dict:
    """Full-tensor L2 relative difference over mutually finite entries, plus non-finite mismatch counts."""
    fa, fb = np.isfinite(a), np.isfinite(b)
    m = fa & fb
    den = float(np.linalg.norm(b[m])) if m.any() else 0.0
    num = float(np.linalg.norm((a - b)[m])) if m.any() else 0.0
    return dict(
        l2=(num / den) if den > 0 else (0.0 if num == 0 else float("inf")),
        nonfinite_ref=int((~fb).sum()),
        nonfinite_c=int((~fa).sum()),
        nonfinite_mismatch=int((fa != fb).sum()),
    )


def step_rel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-step relative difference ||a_k - b_k|| / ||b_k|| (NaN on non-finite steps)."""
    T = a.shape[0]
    A, B = a.reshape(T, -1), b.reshape(T, -1)
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    out = np.full(T, np.nan)
    num = np.linalg.norm(A[ok] - B[ok], axis=1)
    den = np.linalg.norm(B[ok], axis=1)
    out[ok] = np.where(den > 0, num / np.where(den > 0, den, 1), num)
    return out


def first_over(e: np.ndarray, tol: float) -> int:
    idx = np.flatnonzero(~(e <= tol))
    return int(idx[0]) if idx.size else -1


def pct(e: np.ndarray) -> dict:
    f = e[np.isfinite(e)]
    if f.size == 0:
        return dict(p50=None, p95=None, max=None)
    return dict(p50=float(np.median(f)), p95=float(np.percentile(f, 95)), max=float(f.max()))


def spd_steps(P: np.ndarray) -> np.ndarray:
    """Per step: P is finite and its symmetric part is positive definite (matching _spd in tests/matlab_compare)."""
    ok = np.isfinite(P).all(axis=(-1, -2))
    S = np.where(ok[..., None, None], (P + np.swapaxes(P, -1, -2)) / 2, np.eye(P.shape[-1]))
    return ok & (np.linalg.eigvalsh(S)[..., 0] > 0)


def first_false(v: np.ndarray) -> int:
    idx = np.flatnonzero(~v)
    return int(idx[0]) if idx.size else -1


def iter_hist(d: np.ndarray) -> dict:
    a = np.abs(d)
    return dict(
        eq=int((a == 0).sum()),
        diff1=int((a == 1).sum()),
        diff_ge2=int((a >= 2).sum()),
        max_abs=int(a.max()) if a.size else 0,
    )


def rmse(x: np.ndarray, truth: np.ndarray) -> float:
    d = x[:, :2] - truth[:, :2]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


# ----------------------------------------------------------------------------
# Worker job
# ----------------------------------------------------------------------------

_ITEMS: dict = {}
_CLIBS: dict = {}


def _worker_init(n_sel: int, n_oof: int):
    global _ITEMS
    _ITEMS = {it.name: it for it in build_inputs(n_sel, n_oof)}
    from policykf_c import CLib

    _CLIBS["fp64"] = CLib("fp64")
    _CLIBS["fp32"] = CLib("fp32")


def work(job, out_dir: str):
    import pyref
    from policykf_c import GPB1, RPRIOR, bank_from_python

    method, name = job
    it = _ITEMS[name]
    t0 = time.time()
    model = it.model64()
    c64, c32 = _CLIBS["fp64"], _CLIBS["fp32"]
    res = dict(
        method=method,
        input=name,
        home=it.home,
        T=it.T,
        source=it.source,
        sha256=it.sha256,
        pid=os.getpid(),
    )
    arrays = {}

    # ---- Reference ----
    if method in ("GPB1", "R-prior"):
        from policykf_bench.baselines.bayes_ref import prior

        Kp, Kk, L = pyref.GPB_CFG[method]
        bank = prior.build_bank(Kp, Kk)
        x_ref, P_ref, alive_ref, logZ_ref = pyref.run_gpb(method, it, bank)
        it_ref = alive_ref
        par = GPB1 if method == "GPB1" else RPRIOR
        cmethod = "GPB"
        res["reference"] = (
            f"policykf_bench.baselines.bayes_ref.kernels.gpb_bank (numba) Kp={Kp} Kk={Kk} L={L}"
        )
    else:
        x_ref, P_ref, it_ref = pyref.run_baseline(method, it)
        par = None
        cmethod = method
        res["reference"] = (
            f"policykf_bench.baselines {pyref.PY_NAME[method]} (NumPy, author defaults)"
        )

    # ---- C FP64 ----
    x64, P64, d64 = c64.run(cmethod, model, it.z, par=par)
    e = l2rel(x64, x_ref)
    eP = l2rel(P64, P_ref)
    ex_s, eP_s = step_rel(x64, x_ref), step_rel(P64, P_ref)
    fp64 = dict(
        x_l2=e["l2"],
        P_l2=eP["l2"],
        nonfinite_ref=e["nonfinite_ref"] + eP["nonfinite_ref"],
        nonfinite_c=e["nonfinite_c"] + eP["nonfinite_c"],
        nonfinite_mismatch=e["nonfinite_mismatch"] + eP["nonfinite_mismatch"],
        x_step_max=pct(ex_s)["max"],
        P_step_max=pct(eP_s)["max"],
        first_step_over_tol=min(
            [k for k in (first_over(ex_s, TOL), first_over(eP_s, TOL)) if k >= 0], default=-1
        ),
        exact_x=bool(np.array_equal(x64, x_ref)),
        exact_P=bool(np.array_equal(P64, P_ref)),
    )
    if method in ("GPB1", "R-prior"):
        fp64["alive_mismatch_steps"] = int((d64[:, 0].astype(np.int64) != alive_ref).sum())
        fp64["alive_end"] = int(d64[-1, 0])
        fp64["logZ_c"] = float(d64[-1, 3])
        fp64["logZ_ref"] = logZ_ref
        fp64["mean_parents"] = float(d64[:, 1].mean())
        fp64["mean_cands"] = float(d64[:, 2].mean())
        # Check bit-identity when using the exact same Python label bank
        xb, Pb, db = c64.run("GPB", model, it.z, par=par, bank=bank_from_python(bank))
        fp64["pybank_exact_x"] = bool(np.array_equal(xb, x_ref))
        fp64["pybank_exact_P"] = bool(np.array_equal(Pb, P_ref))
        fp64["pybank_x_l2"] = l2rel(xb, x_ref)["l2"]
        fp64["pybank_P_l2"] = l2rel(Pb, P_ref)["l2"]
    elif method != "KF":
        c_it = (
            np.stack([d64[:, 0], d64[:, 1]], 1)
            if method == "SSMKF-S"
            else np.stack([d64[:, 0], np.zeros(it.T)], 1)
        ).astype(np.int64)
        diff = (c_it != it_ref).any(1)
        fp64["iter_hist"] = iter_hist(c_it.sum(1) - it_ref.sum(1))
        fp64["iter_mismatch_steps"] = int(diff.sum())
        fp64["first_iter_mismatch"] = int(np.flatnonzero(diff)[0]) if diff.any() else -1
        fp64["iter_mean_c"] = c_it.sum(1).mean().item()
        fp64["iter_mean_ref"] = it_ref.sum(1).mean().item()
        fp64["iter_max_c"] = int(c_it.sum(1).max())
        arrays["iters_c64"] = c_it
        arrays["iters_ref"] = it_ref
    pd_ref, pd_c = spd_steps(P_ref), spd_steps(P64)
    fp64["first_nonpd_ref"] = first_false(pd_ref)
    fp64["first_nonpd_c"] = first_false(pd_c)
    kb = fp64["first_nonpd_ref"]
    if kb > 0:  # Window before the reference itself loses positive definiteness
        fp64["x_l2_pre_breakdown"] = l2rel(x64[:kb], x_ref[:kb])["l2"]
        fp64["P_l2_pre_breakdown"] = l2rel(P64[:kb], P_ref[:kb])["l2"]
    fp64["pass"] = bool(
        fp64["x_l2"] <= TOL and fp64["P_l2"] <= TOL and fp64["nonfinite_mismatch"] == 0
    )
    res["fp64"] = fp64
    arrays["ex64"], arrays["eP64"] = ex_s, eP_s
    arrays["diag64"] = d64

    # ---- KF: also compare against bayes_ref kf_nominal (numba, with symmetrization) ----
    if method == "KF":
        xk, Pk = pyref.run_kf_nominal_numba(it)
        res["kf_numba"] = dict(x_l2=l2rel(x64, xk)["l2"], P_l2=l2rel(P64, Pk)["l2"])

    # ---- Teacher-forced single step ----
    if method in TEACHER:
        T = it.T
        x_in = np.concatenate([it.x0_hat[None], x_ref[:-1]])
        P_in = np.concatenate([it.P0[None], P_ref[:-1]])
        tx, tP = np.full(T, np.nan), np.full(T, np.nan)
        t_it = np.zeros((T, 2), dtype=np.int64)
        for k in range(T):
            if not (np.isfinite(x_in[k]).all() and np.isfinite(P_in[k]).all()):
                continue
            xo, Po, dd = c64.step_from(method, model, x_in[k], P_in[k], it.z[k])
            tx[k] = np.linalg.norm(xo - x_ref[k]) / np.linalg.norm(x_ref[k])
            tP[k] = np.linalg.norm(Po - P_ref[k]) / np.linalg.norm(P_ref[k])
            t_it[k] = (dd[0], dd[1]) if method == "SSMKF-S" else (dd[0], 0)
        pd_in = spd_steps(P_in)
        ok = pd_in & np.isfinite(tx)
        res["teacher"] = dict(
            x_step_max=pct(tx[ok])["max"],
            P_step_max=pct(tP[ok])["max"],
            steps_checked=int(ok.sum()),
            steps_skipped_nonpd_input=int((~pd_in).sum()),
            x_step_max_nonpd=pct(tx[~pd_in])["max"],
            P_step_max_nonpd=pct(tP[~pd_in])["max"],
            **{"pass": bool(ok.any() and np.max(tx[ok]) <= TOL and np.max(tP[ok]) <= TOL)},
        )
        if method != "KF":
            dm = (t_it != it_ref).any(1)
            res["teacher"]["iter_mismatch_steps"] = int(dm[ok].sum())
            res["teacher"]["iter_hist"] = iter_hist((t_it.sum(1) - it_ref.sum(1))[ok])
            arrays["teacher_iters"] = t_it
        arrays["teacher_ex"], arrays["teacher_eP"] = tx, tP

    # ---- Python's own amplification of a 1-ulp perturbation to x0_hat ----
    if method != "R-prior":
        x0p = np.nextafter(it.x0_hat, np.inf)
        if method == "GPB1":
            from dataclasses import replace

            xs, Ps, _, _ = pyref.run_gpb(method, replace(it, x0_hat=x0p))
        else:
            xs, Ps, _ = pyref.run_baseline(method, it, x0_hat=x0p)
        res["self_sensitivity_1ulp"] = dict(
            x_l2=l2rel(xs, x_ref)["l2"],
            P_l2=l2rel(Ps, P_ref)["l2"],
            first_nonpd=first_false(spd_steps(Ps)),
        )
        arrays["self_ex"], arrays["self_eP"] = step_rel(xs, x_ref), step_rel(Ps, P_ref)

    # ---- C FP32 (descriptive; ASTF does not support FP32 build) ----
    if method == "ASTF":
        res["fp32"] = dict(provided=False)
        res["seconds"] = time.time() - t0
        arrays.update(x_ref=x_ref, P_ref=P_ref, x64=x64, P64=P64)
        fn = Path(out_dir) / "items" / f"{method}__{name}.npz"
        fn.parent.mkdir(parents=True, exist_ok=True)
        tmp = fn.with_name(fn.name + f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(fn)
        return res
    x32, P32, d32 = c32.run(cmethod, model, it.z, par=par)
    truth = it.truth()
    ex32, eP32 = step_rel(x32, x_ref), step_rel(P32, P_ref)
    fp32 = dict(
        x_l2=l2rel(x32, x_ref)["l2"],
        P_l2=l2rel(P32, P_ref)["l2"],
        x_l2_vs_c64=l2rel(x32, x64)["l2"],
        P_l2_vs_c64=l2rel(P32, P64)["l2"],
        nonfinite_c32=int((~np.isfinite(x32)).sum() + (~np.isfinite(P32)).sum()),
        x_step=pct(ex32),
        P_step=pct(eP32),
        rmse_ref=rmse(x_ref, truth),
        rmse_c64=rmse(x64, truth),
        rmse_c32=rmse(x32, truth),
    )
    fp32["rmse_rel_diff_c32_vs_ref"] = (
        abs(fp32["rmse_c32"] - fp32["rmse_ref"]) / fp32["rmse_ref"]
        if np.isfinite(fp32["rmse_ref"])
        else None
    )
    fp32["rmse_rel_diff_c64_vs_ref"] = (
        abs(fp32["rmse_c64"] - fp32["rmse_ref"]) / fp32["rmse_ref"]
        if np.isfinite(fp32["rmse_ref"])
        else None
    )
    if method in HUANG:
        c_it32 = d32[:, 0] + (d32[:, 1] if method == "SSMKF-S" else 0)
        fp32["iter_mean"] = float(c_it32.mean())
        arrays["iters_c32"] = c_it32
    if method in ("GPB1", "R-prior"):
        fp32["alive_mismatch_vs_ref"] = int((d32[:, 0].astype(np.int64) != it_ref).sum())
    res["fp32"] = fp32
    arrays["ex32"], arrays["eP32"] = ex32, eP32
    if method == "ASTF":  # Divergence evidence: keep full trajectories
        arrays.update(x_ref=x_ref, P_ref=P_ref, x64=x64, P64=P64, x32=x32, P32=P32)

    res["seconds"] = time.time() - t0
    fn = Path(out_dir) / "items" / f"{method}__{name}.npz"
    fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = fn.with_name(fn.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(fn)
    return res


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sel", type=int, default=8)
    ap.add_argument("--n-oof", type=int, default=2)
    ap.add_argument("--n-sel-rprior", type=int, default=3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    items = build_inputs(args.n_sel, args.n_oof)
    jobs = build_jobs(items, args.n_sel_rprior)
    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j[0] in keep]
    cpus = len(os.sched_getaffinity(0))
    workers = args.workers or max(2, cpus - 1)
    workers = min(workers, len(jobs))
    manifest = dict(
        inputs=[
            dict(name=it.name, home=it.home, T=it.T, source=it.source, sha256=it.sha256)
            for it in items
        ],
        jobs=[list(j) for j in jobs],
        workers=workers,
        cpus=sorted(os.sched_getaffinity(0)),
        tol=TOL,
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(
        f"{len(items)} inputs, {len(jobs)} jobs, {workers} workers ({cpus} available cores)",
        flush=True,
    )

    t0 = time.time()
    results = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_worker_init, initargs=(args.n_sel, args.n_oof)
    ) as ex:
        futs = {ex.submit(work, j, str(out)): j for j in jobs}
        done = 0
        for f in as_completed(futs):
            j = futs[f]
            try:
                results[j] = f.result()
            except Exception as err:  # Keep failed items in denominator
                import traceback

                results[j] = dict(
                    method=j[0], input=j[1], error=repr(err), traceback=traceback.format_exc()
                )
            done += 1
            el = time.time() - t0
            if done % 20 == 0 or done == len(jobs):
                print(
                    f"[{done}/{len(jobs)}] {el:.0f}s  ETA {el / done * (len(jobs) - done):.0f}s  "
                    f"pids={len({r.get('pid') for r in results.values()})}",
                    flush=True,
                )
    ordered = [results[j] for j in sorted(results, key=lambda j: (METHODS.index(j[0]), j[1]))]
    (out / "summary.json").write_text(
        json.dumps(ordered, ensure_ascii=False, indent=1, default=float)
    )
    print(
        f"Finished {len(ordered)} jobs in {time.time() - t0:.0f}s, distinct worker PIDs: "
        f"{len({r.get('pid') for r in ordered})}"
    )


if __name__ == "__main__":
    main()
