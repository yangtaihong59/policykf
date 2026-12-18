"""Independently expand official timings, load gates, rankings, and figure x-coordinates while preserving raw precision to the final step."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from inputs import (
    ANCHORS,
    BAYES,
    CASES,
    CT,
    MAIN,
    MODELS,
    OTHERS,
    OUT,
    P7,
    SL,
    TAGS,
    TRIO,
    TUNED,
    VB,
    sha,
    trajectories,
)
from measure import pass_gate, schedule


def scale(tag: str) -> str:
    return "-".join(tag.split("-")[:2])


def load_row(record: dict, file: str) -> dict:
    result = {
        k: record.get(k) for k in ("key", "utc", "cpu", "sibling", "wall", "status")
    }
    result["file"] = file
    for period in ("gate", "pre", "during", "post"):
        if record.get(period) is not None:
            for kind, v in zip(("global", "core", "smt"), record[period], strict=True):
                result[period + "_" + kind] = v
    return result


def expand() -> pd.DataFrame:
    for path, digest in json.loads((OUT / "timers.json").read_text()).items():
        assert sha(Path(path)) == digest
    followup = (OUT / "followup.sha256").exists()
    if followup:
        assert (
            sha(Path(__file__).with_name("followup.py"))
            == (OUT / "followup.sha256").read_text().strip()
        )
    plan = {
        f"{phase}-{i:02}-{r:02}": (phase, i, r, order)
        for phase, i, r, order in schedule(False)
    }
    seen = set()
    loads = []
    rows = []
    phase_cpus: dict[str, set[tuple[int, int]]] = {}
    labels = {p: [name for name, _, _ in trajectories(p)] for p in (MAIN, BAYES)}
    for path in sorted((OUT / "blocks").glob("*.json")):
        b = json.loads(path.read_text())
        key = b["key"]
        phase, i, r, order = plan[key]
        group = "followup" if followup and phase != "main" else "main"
        phase_cpus.setdefault(group, set()).add((b["cpu"], b["sibling"]))
        assert len(phase_cpus[group]) == 1
        assert [a["tag"] for a in b["rows"]] == order
        assert pass_gate(b["gate"]) and pass_gate(b["pre"])
        good = pass_gate(b["during"], True) and pass_gate(b["post"])
        assert good == (b["status"] == "ok")
        if good:
            assert key not in seen
            seen.add(key)
        loads.append(load_row(b, path.name))
        for j, a in enumerate(b["rows"]):
            assert a["name"] == labels[BAYES if phase == "bayes" else MAIN][i]
            assert len(a["step"]) == len(a["init"]) == 7 and a["warm"] >= 2
            assert a["build"] == (
                "O2-mixed" if a["tag"] in MODELS + OTHERS else "O2-fp64"
            )
            for rep, (step, init) in enumerate(zip(a["step"], a["init"], strict=True)):
                rows.append(
                    dict(
                        file=path.name,
                        phase=phase,
                        accepted=good,
                        index=i,
                        round=r,
                        order=j,
                        rep=rep,
                        **{
                            k: a[k]
                            for k in [
                                "tag",
                                "name",
                                "T",
                                "build",
                                "warm",
                                "final",
                                "value",
                            ]
                        },
                        step_ns=step,
                        init_ns=init,
                        total_ns=step + init / a["T"],
                    )
                )
    assert seen == set(plan) and len(seen) == 588
    waits = OUT / "waiting.jsonl"
    if waits.exists():
        for line in waits.read_text().splitlines():
            loads.append(load_row(dict(json.loads(line), status="wait"), waits.name))
    pd.DataFrame(loads).sort_values("utc").to_csv(OUT / "load.csv", index=False)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "runs.csv", index=False)
    ok = raw[raw.accepted].copy()
    assert ok.groupby("phase").size().to_dict() == {
        "main": 117600,
        "anchor": 2520,
        "bayes": 336,
    }
    return ok


def validate_parity(ok: pd.DataFrame) -> None:
    pt = pd.read_csv(OUT / "parity.csv", float_precision="round_trip")
    ar = pd.read_csv(OUT / "armse.csv")
    assert len(pt) == 948 and pt["T"].sum() == 426000 and len(ar) == 273
    timed = ok[ok.build == "O2-mixed"][["tag", "name", "final"]].drop_duplicates()
    matched = timed.merge(
        pt, left_on=["tag", "name"], right_on=["tag", "traj"], validate="1:1"
    )
    assert len(matched) == 948 and np.array_equal(
        matched.final.astype(float), matched.c_final0
    )
    for data in (pt, ar):
        data["scale"] = data.tag.map(scale)
        assert np.isfinite(data.select_dtypes("number")).all().all()
    a = ar.groupby(["scale", "family"])[["c_armse_m", "pt_armse_m"]].mean()
    a["abs_m"] = (a.c_armse_m - a.pt_armse_m).abs()
    a.to_csv(OUT / "armse_seed_mean.csv")
    s = pt.groupby("scale")[
        [
            "pos_max_m",
            "vel_max_mps",
            "x_max_abs",
            "x_rel_L2",
            "P_rel_L2",
            "P_rep_rel_L2",
        ]
    ].max()
    s["trajectories"] = pt.groupby("scale").size()
    s["max_armse_m"] = ar.groupby("scale").abs_m.max()
    s["max_relative_armse"] = ar.groupby("scale").rel.max()
    s["max_seed_mean_armse_m"] = a.groupby("scale").abs_m.max()
    s.to_csv(OUT / "parity_summary.csv")


def medians(ok: pd.DataFrame) -> tuple:
    cells = (
        ok.groupby(["phase", "tag", "name"])
        .agg(
            n=("total_ns", "size"),
            total_ns=("total_ns", "median"),
            step_ns=("step_ns", "median"),
            init_ns=("init_ns", "median"),
            cv=("total_ns", lambda v: v.std() / v.mean()),
        )
        .reset_index()
    )
    assert (cells.n == cells.phase.map({"main": 49, "anchor": 14, "bayes": 7})).all()
    cells["family"] = cells.name.str.split("-").str[0]
    cells.to_csv(OUT / "cells.csv", index=False)
    byfamily = cells[cells.phase != "bayes"].groupby(["phase", "tag", "family"])
    assert (byfamily.size() == 4).all()
    fam = byfamily[["total_ns", "step_ns"]].median() / 1000
    fam.to_csv(OUT / "families_us.csv", header=["total_us", "step_us"])
    assert (fam.groupby(["phase", "tag"]).size() == 15).all()
    results = fam.groupby(["phase", "tag"]).median()
    results.columns = ["new_us", "step_only_us"]
    main = results.loc["main"].copy()
    assert set(main.index) == set(TAGS)
    old = (
        pd.read_csv(P7 / "csv/P7-timing-summary.csv")
        .set_index("method")
        .ns_median_family
        / 1000
    )
    assert set(old.index) == set(TAGS) - {"KF"}
    main["old_us"] = old
    main.loc["KF", "old_us"] = 0.137
    main["delta_pct"] = (main.new_us / main.old_us - 1) * 100
    hist = pd.read_csv(TUNED / "anchor-timing.csv").set_index("method")
    main["tuned_batch_us"] = hist.loc[VB, "new_ns_median"] / 1000
    main["vs_tuned_batch_pct"] = (main.new_us / main.tuned_batch_us - 1) * 100
    main["anchor_retest_us"] = results.loc["anchor", "new_us"]
    main["anchor_vs_main_pct"] = (main.anchor_retest_us / main.new_us - 1) * 100
    main["anchor_vs_tuned_pct"] = (
        main.anchor_retest_us / main.tuned_batch_us - 1
    ) * 100
    assert main.loc[ANCHORS, "anchor_retest_us"].notna().all()
    main.loc[TAGS].to_csv(OUT / "main.csv")
    return main, cells[cells.phase == "bayes"]


def ranking(main: pd.DataFrame, tuned: pd.Series) -> pd.DataFrame:
    rows = []
    for label in TRIO:
        m = main.loc[[t for t in MODELS if scale(t) == label]]
        assert len(m) == 5
        row = dict(
            model=label,
            old_us=m.old_us.mean(),
            new_us=m.new_us.mean(),
            step_only_us=m.step_only_us.mean(),
        )
        for group, values in [("default", main.loc[VB, "new_us"]), ("tuned", tuned)]:
            faster = values[values > row["new_us"]].sort_values()
            row[group] = len(faster)
            row[group + "_slower_methods"] = ";".join(faster.index)
        rows.append(row)
    trio = pd.DataFrame(rows).set_index("model")
    trio.to_csv(OUT / "rank.csv")
    return trio


def ladder(trio: pd.DataFrame, bayes: pd.DataFrame, tuned: pd.Series) -> None:
    # The plotting script replaces only the three main models with P7 timings; all other methods retain their per-scenario timings.
    old = {}
    for path in (
        CT / "timing/timing.csv",
        BAYES / "timing.csv",
        SL / "csv/new-models-c-timing.csv",
    ):
        for r in pd.read_csv(path).itertuples():
            if r.build != "O2-fp64" or getattr(r, "status", "completed") != "completed":
                continue
            if path.parent == BAYES and r.method != "PolicyKF":
                continue
            key = (r.tag, r.traj.split("-")[0])
            assert key not in old
            old[key] = r.ns_per_step_median / 1000
    now = bayes.set_index(["tag", "family"]).total_ns / 1000
    rows = []

    def point(label, src, prev, new):
        row = dict(method=label, source=src)
        for prefix, values in [("old", prev), ("new", new)]:
            row.update({prefix + "_" + CASES[k]: v for k, v in values.items()})
            v = list(values.values())
            row[prefix + "_gmean"] = float(np.exp(np.mean(np.log(v))))
            row[prefix + "_min"] = min(v)
            row[prefix + "_max"] = max(v)
        rows.append(row)

    for m, r in trio.iterrows():
        point(m, "main", dict.fromkeys(CASES, r.old_us), dict.fromkeys(CASES, r.new_us))
    for m in dict.fromkeys(map(scale, OTHERS)):
        tags = [t for t in OTHERS if scale(t) == m]
        assert len(tags) == 2
        point(
            m,
            "bayes",
            *[
                {case: np.mean([d[t, case] for t in tags]) for case in CASES}
                for d in (old, now)
            ],
        )
    for t in ["GPB1", "R-prior", "KF"]:
        values = {k: old[t, k] for k in CASES if not (k == "YH21" and t == "R-prior")}
        point("GPB2" if t == "GPB1" else t, "C1", values, values)
    for t, k in [
        ("ASTF", "YH10"),
        ("RSTKF", "YH10"),
        ("SSMKF-S", "YH22"),
        ("AORKF", "YH16"),
        ("SWRKF", "YH21"),
    ]:
        values = {k: old[t, k]}
        point(t, "C1", values, values)
        if t != "RSTKF":
            name = t + "@" + k
            values = {k: tuned[name]}
            point(name, "tuned", values, values)
    assert len(rows) == 21
    pd.DataFrame(rows).to_csv(OUT / "ladder_us.csv", index=False)


if __name__ == "__main__":
    accepted = expand()
    validate_parity(accepted)
    main, bayes = medians(accepted)
    tuned = pd.read_csv(TUNED / "tuned-timing.csv").set_index("tag").us_per_step_median
    assert len(tuned) == 18 and tuned.index.is_unique
    trio = ranking(main, tuned)
    ladder(trio, bayes, tuned)
