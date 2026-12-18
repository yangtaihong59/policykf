"""PolicyKF (C2) parity check: 3 C precision builds against PyTorch (source-final eager), with pre-calibrated criteria.

Usage (cores 56-63, nice 10):
    python3 parity_policykf.py --out $POLICYKF_DATA/c-bench/parity_policykf

References and builds:
    PT32   policykf.core.step (FP32 network, same path as E11 evaluation) -- official reference
    PT64   replica of policykf.core.step with FP64 network (tests/policykf_ref.py; first verified
           bit-identical to PT32 when run in FP32)
    PT64u  PT64 with 1-ulp perturbation to x0_hat (FP64 rounding amplification baseline only)
    C64    real_t = net_t = double; C32: all float; Cmixed: KF double, network float (PyTorch layout)
Metrics (per trajectory): full-tensor L2 relative diff for x, P+, P_rep; max|db|/sigma_R;
max|d log_lam|, max|d log_alpha|, max|d log_gamma|; relative position RMSE diff; non-finite count.
Criteria (fixed prior to inspecting C results; see CRITERIA):
    (1) C64 vs PT64 (both FP64): x, P, P_rep L2 <= 1e-10; db/sigma_R, d log_lam, d log_alpha, d log_gamma <= 1e-9.
    (2) Cmixed network precision error <= 3x PyTorch FP32 network's own error: for every metric q,
        q(Cmixed, PT64) <= 3 * max(q(PT32, PT64), model median of q(PT32, PT64) over all inputs).
    (3) C32 (KF also float) is descriptive only: reports the distribution of the same ratio.
    Raw differences of all C builds against PT32 are also reported.
Criterion (2) was revised post-hoc (2026-11-03): the strict per-trajectory form does not even hold
for PyTorch's own null distribution (PT32p in null_policykf.py), so the formal criterion is
"total Cmixed exceedances <= total PT32p exceedances" evaluated in report_policykf.py; CRITERIA and
pass_mixed here preserve and record the pre-registered per-trajectory form.
Diagnostics (non-gating, added post-hoc; see README):
    * Single-step network evaluation (teacher forcing): evaluate PT32, C64, Cmixed networks once on
      identical FP32 features and GRU states and measure error vs PT64 network (median, P99, max),
      unaffected by trajectory-level error amplification;
    * Mirror test: treat Cmixed as reference and PT32 as tested under the same 3x rule to count
      PyTorch's own exceedances.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WEIGHTS = Path(
    os.environ.get(
        "POLICYKF_C_WEIGHTS", os.environ.get("POLICYKF_DATA", "$POLICYKF_DATA") + "/weights"
    )
)
METRICS = (
    "x_l2",
    "P_l2",
    "Prep_l2",
    "db_max",
    "dloglam_max",
    "dlogalpha_max",
    "dloggamma_max",
    "rmse_rel",
)
CRITERIA = dict(
    c64_vs_pt64=dict(
        x_l2=1e-10,
        P_l2=1e-10,
        Prep_l2=1e-10,
        db_max=1e-9,
        dloglam_max=1e-9,
        dlogalpha_max=1e-9,
        dloggamma_max=1e-9,
    ),
    mixed_ratio=3.0,
)


def build_inputs(n_sel: int, n_oof: int, n_e8: int):
    import inputs as I
    import policykf_ref  # noqa: F401  (places source-final at front of sys.path)

    items = []
    for home in ("YH10", "YH16", "YH22"):
        items += I.selection(home, 0, n_sel)
    items += I.selection("YH21", 0, 1)
    for cell in I.oof_cells():
        items += I.oof(cell, 0, n_oof)
    for bg in ("B0", "B1", "B2"):
        items += I.e8_items(bg, 0, n_e8)
    return items


def l2rel(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    den = np.linalg.norm(b[m])
    return float(np.linalg.norm((a - b)[m]) / den) if den > 0 else 0.0


def rmse(x, truth):
    d = x[:, :2] - truth[:, :2]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def compare(a: dict, b: dict, sig_r: np.ndarray, truth: np.ndarray) -> dict:
    """Compute parity metrics for a against reference b."""
    ra, rb = rmse(a["x"], truth), rmse(b["x"], truth)
    out = dict(
        x_l2=l2rel(a["x"], b["x"]),
        P_l2=l2rel(a["P"], b["P"]),
        Prep_l2=l2rel(a["P_rep"], b["P_rep"]),
        db_max=float(np.nanmax(np.abs(a["b"] - b["b"]) / sig_r)),
        dloglam_max=float(np.nanmax(np.abs(np.log(a["lam"]) - np.log(b["lam"])))),
        dlogalpha_max=float(np.nanmax(np.abs(np.log(a["alpha"]) - np.log(b["alpha"])))),
        dloggamma_max=float(np.nanmax(np.abs(a["log_gamma"] - b["log_gamma"]))),
        rmse_rel=abs(ra - rb) / rb if rb > 0 else 0.0,
        nonfinite_a=int((~np.isfinite(a["x"])).sum()),
        nonfinite_b=int((~np.isfinite(b["x"])).sum()),
    )
    return out


SE_GROUPS = dict(log_lam=(0, 2), log_alpha=(2, 4), db_unit=(4, 6), log_s=(6, 8), log_gamma=(8, 10))


def single_eval_err(o, h, o_ref, h_ref) -> dict:
    """Single-eval errors: per-step max|delta| per output group and L2 rel diff for h (median, P99, max)."""
    per = {g: np.max(np.abs(o[:, a:b] - o_ref[:, a:b]), axis=1) for g, (a, b) in SE_GROUPS.items()}
    den = np.linalg.norm(h_ref, axis=1)
    per["h_l2"] = np.where(
        den > 0, np.linalg.norm(h - h_ref, axis=1) / np.where(den > 0, den, 1), 0
    )
    return {
        g: dict(median=float(np.median(v)), p99=float(np.quantile(v, 0.99)), max=float(v.max()))
        for g, v in per.items()
    }


_C: dict = {}
_ITEMS: dict = {}


def _init(n_sel: int, n_oof: int, n_e8: int):
    import policykf_ref  # noqa: F401
    from policykf_c import CLib

    for p in ("fp64", "fp32", "mixed"):
        _C[p] = CLib(p)
    _ITEMS.update({it.name: it for it in build_inputs(n_sel, n_oof, n_e8)})


def work(job, out_dir):
    import policykf_ref as R
    import torch

    model, name, check = job
    it = _ITEMS[name]
    t0 = time.time()
    meta = json.loads((WEIGHTS / f"{model}.json").read_text())
    blob = (WEIGHTS / f"{model}.pkfnet").read_bytes()
    ck = meta["checkpoint"]
    truth = it.truth()
    sig_r = np.sqrt(np.diag(it.R0))
    pt32 = R.run_official(it, ck)
    pt64 = R.run_replica(it, ck, torch.float64)
    x0u = np.nextafter(it.x0_hat, np.inf)
    pt64u = R.run_replica(replace(it, x0_hat=x0u), ck, torch.float64)
    res = dict(
        model=model,
        input=name,
        T=it.T,
        pid=os.getpid(),
        source=it.source,
        sha256=it.sha256,
        weights_sha256=meta["file_sha256"],
        checkpoint_sha256=meta["checkpoint_sha256"],
        push=dict(k=it.push_k, dx=list(it.push_dx), scale=it.push_scale),
    )
    if check:
        res["replica_fp32_bitwise"] = bool(R.check_replica(it, ck))
    res["pt64_vs_pt32"] = compare(pt64, pt32, sig_r, truth)
    res["pt64u_vs_pt64"] = compare(pt64u, pt64, sig_r, truth)
    res["rmse_pt32"] = rmse(pt32["x"], truth)
    # ---- Diagnostic (non-gating): single-step network eval (teacher forcing) on PT32 FP32 features & states ----
    feats = pt32["feat"]
    h_in = np.vstack([np.zeros((1, pt32["h"].shape[1])), pt32["h"][:-1]])
    o32, h32 = R.net_eval(ck, feats, h_in, torch.float32)
    o64, h64 = R.net_eval(ck, feats, h_in, torch.float64)
    res["single_eval_pt32_reproduces"] = bool(
        np.array_equal(h32, pt32["h"]) and np.array_equal(o32[:, 8:10], pt32["log_gamma"])
    )
    se = {"pt32": single_eval_err(o32, h32, o64, h64)}
    for p in ("fp64", "mixed"):
        oc, hc = _C[p].net_eval(blob, feats, h_in)
        se[f"c_{p}"] = single_eval_err(oc, hc, o64, h64)
    res["single_eval_vs_pt64net"] = se
    arrays = {}
    for p in ("fp64", "fp32", "mixed"):
        c = _C[p].policykf_run(blob, it.model64(), it.z, it.push_k, it.push_dx, it.push_scale)
        res[f"c_{p}_vs_pt32"] = compare(c, pt32, sig_r, truth)
        res[f"c_{p}_vs_pt64"] = compare(c, pt64, sig_r, truth)
        res[f"rmse_c_{p}"] = rmse(c["x"], truth)
        arrays[f"ex_{p}"] = np.linalg.norm(c["x"] - pt32["x"], axis=1) / np.linalg.norm(
            pt32["x"], axis=1
        )
    arrays["ex_pt64"] = np.linalg.norm(pt64["x"] - pt32["x"], axis=1) / np.linalg.norm(
        pt32["x"], axis=1
    )
    c64 = res["c_fp64_vs_pt64"]
    res["pass_c64_vs_pt64"] = bool(
        all(c64[k] <= v for k, v in CRITERIA["c64_vs_pt64"].items())
        and c64["nonfinite_a"] == c64["nonfinite_b"]
    )
    res["seconds"] = time.time() - t0
    fn = Path(out_dir) / "items" / f"{model}__{name}.npz"
    fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = fn.with_name(fn.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(fn)
    return res


def finalize(results: list[dict]) -> dict:
    """Criterion (2): compute Cmixed and C32 error ratios floored by each model's median q(PT32, PT64)."""
    by_model: dict = {}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)
    k = CRITERIA["mixed_ratio"]
    for rs in by_model.values():
        med = {q: float(np.median([r["pt64_vs_pt32"][q] for r in rs])) for q in METRICS}
        for r in rs:
            ratios = {}
            for p in ("mixed", "fp32"):
                ratios[p] = {
                    q: r[f"c_{p}_vs_pt64"][q] / max(r["pt64_vs_pt32"][q], med[q], 1e-300)
                    for q in METRICS
                }
            r["ratio_vs_pytorch_fp32_error"] = ratios
            r["floor_median_pt32_error"] = med
            r["pass_mixed"] = bool(all(v <= k for v in ratios["mixed"].values()))
        # Diagnostic (non-gating): mirror test treating Cmixed as reference and PT32 as tested under the same
        # 3x median-floored rule; similar exceedance counts confirm per-trajectory exceedances stem from rounding noise.
        medc = {q: float(np.median([r["c_mixed_vs_pt64"][q] for r in rs])) for q in METRICS}
        for r in rs:
            mir = {
                q: r["pt64_vs_pt32"][q] / max(r["c_mixed_vs_pt64"][q], medc[q], 1e-300)
                for q in METRICS
            }
            r["mirror_ratio_pt32_vs_cmixed_error"] = mir
            r["mirror_pass"] = bool(all(v <= k for v in mir.values()))
    return by_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--legacy-p-ref",
        action="store_true",
        help="Reproduce legacy fixed P_ref (must be enabled explicitly for legacy source)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sel", type=int, default=8)
    ap.add_argument("--n-oof", type=int, default=2)
    ap.add_argument("--n-e8", type=int, default=4)
    ap.add_argument("--models", default="")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    os.environ["POLICYKF_C_LEGACY_P_REF"] = "1" if args.legacy_p_ref else "0"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = build_inputs(args.n_sel, args.n_oof, args.n_e8)
    by_name = {it.name: it for it in items}
    models = [m["name"] for m in json.loads((WEIGHTS / "manifest.json").read_text())["models"]]
    if args.models:
        models = [m for m in models if m in args.models.split(",")]
    firsts = {"YH16-sel0001", "OOFA-O1a_t_meas_nu3_T200-000", "E8-B0-000-P2a"}
    jobs = [(m, it.name, it.name in firsts) for m in models for it in items]
    jobs.sort(key=lambda j: -by_name[j[1]].T)
    cpus = len(os.sched_getaffinity(0))
    workers = min(args.workers or max(2, cpus - 1), len(jobs))
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                inputs=[
                    dict(name=it.name, T=it.T, source=it.source, sha256=it.sha256, push_k=it.push_k)
                    for it in items
                ],
                models=models,
                jobs=len(jobs),
                workers=workers,
                cpus=sorted(os.sched_getaffinity(0)),
                criteria=CRITERIA,
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            ),
            ensure_ascii=False,
            indent=1,
        )
    )
    print(
        f"{len(items)} inputs x {len(models)} models = {len(jobs)} jobs, {workers} workers",
        flush=True,
    )
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(args.n_sel, args.n_oof, args.n_e8)
    ) as ex:
        futs = {ex.submit(work, j, str(out)): j for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                results.append(f.result())
            except Exception as err:
                import traceback

                results.append(
                    dict(model=j[0], input=j[1], error=repr(err), traceback=traceback.format_exc())
                )
            if n % 100 == 0 or n == len(jobs):
                el = time.time() - t0
                print(
                    f"[{n}/{len(jobs)}] {el:.0f}s ETA {el / n * (len(jobs) - n):.0f}s "
                    f"pids={len({r.get('pid') for r in results})}",
                    flush=True,
                )
    ok = [r for r in results if "error" not in r]
    finalize(ok)
    results.sort(key=lambda r: (r["model"], r["input"]))
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(
        f"Completed {len(results)} jobs (failed {len(results) - len(ok)}) in {time.time() - t0:.0f}s"
    )


if __name__ == "__main__":
    main()
