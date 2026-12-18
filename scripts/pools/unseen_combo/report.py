"""Aggregate only the current preview shards; historical references come only from P3's per-cell summary table."""

import csv
import json
import os
import sys

import numpy as np
from generate import CELLS, N
from preview import OUT, P3, run_batch

sys.path.insert(0, str(P3 / "code/agg"))
import agg

VB = [c for c in json.loads((P3 / "code/vb/configs.json").read_text()) if c["pool54"]]
KF = "vb:KF-nominal:default"
GPB = "bayes:GPB2"
MODELS = [f"W{w}-L2" for w in agg.TIERS]
REF = ("O6a", "O6b", "O1a", "O2a", "O3a", "O3b", "O4a", "O1b")


def reduce_cell(cell, T, out=OUT, errors=None):
    rows = []
    by_track = {}

    def read(kind, src, directory):
        arrays, _ = agg.load(dict(kind=kind, dir=directory, n=N, T=T))
        if "problem" in arrays:
            raise ValueError((cell, src, arrays["problem"]))
        m = agg.position_metrics(arrays["err"])
        if errors is not None:
            errors[src] = arrays["err"]
        if "-A_T" in cell and (kind == "vb" or src in agg.pk3(64)):
            # Apply the same ARMSE definition with n=1 per trajectory.
            by_track[src] = np.sqrt(arrays["err"]).mean(axis=1)
        rows.append(
            dict(
                cell=cell,
                src=src,
                n=N,
                T=T,
                armse_m=m["armse_m"],
                n_nonfinite=m["n_nonfinite"],
                n_divergent=m["n_divergent"],
            )
        )

    for c in VB:
        key = c["id"].replace("@", "-").replace(":", "_")
        read("vb", "vb:" + c["id"], out / "vb" / key / cell)
    for w in agg.TIERS:
        for src in agg.pk3(w):
            _, model, arm = src.split(":")
            read("bench", src, out / "oofu-push03/shards" / model / cell / arm)
    read("bayes", GPB, out / "bayes" / cell / "GPB2")
    result = dict(cell=cell, rows=rows, pid=os.getpid())
    if by_track:
        best = Preview(rows).best54(cell)
        result["track_ratio"] = np.mean([by_track[s] for s in agg.pk3(64)], axis=0) / by_track[best]
    return result


class Preview(agg.Data):
    """Pass only current rows and P3's pool54 subset, reusing Data.best54/pick/mean."""

    def __init__(self, rows):
        self.rows = {(r["src"], r["cell"]): r for r in rows}
        self.vb = VB

    def summary(self, cell):
        best = self.best54(cell)
        row = dict(cell=cell, n=N, T=self.rows[best, cell]["T"], best54=best)
        for key, src in (("best54_armse", best), ("KF", KF), ("GPB2", GPB)):
            row[key] = self.a(src, cell)
        for w, key in zip(agg.TIERS, MODELS):
            srcs = agg.pk3(w)
            row[key] = self.mean(srcs, cell)
            counts = [self.rows[s, cell]["n_divergent"] for s in srcs]
            row[key + "_div_per_seed"] = sum(counts) / len(srcs)
        for key, src in (("best54", best), ("KF", KF), ("GPB2", GPB)):
            row[key + "_div"] = self.rows[src, cell]["n_divergent"]
        return row


def ratios(row):
    for key in MODELS + ["GPB2"]:
        row[key + "_over_best54"] = row[key] / row["best54_armse"]
    for key in MODELS:
        row[key + "_over_GPB2"] = row[key] / row["GPB2"]
    return row


def comparison(preview):
    columns = ["best54_armse", "KF", "GPB2", *MODELS, *(m + "_div_per_seed" for m in MODELS)]
    keep = ["cell", "n", "T", "best54", *columns]
    rows = [ratios({k: row[k] for k in keep}) for row in preview]
    with (P3 / "csv/tables/extended-per-cell.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["cell"].startswith(tuple(f"OOFC-{key}_" for key in REF)):
                cell = r["cell"]
                row = dict(cell=cell, n=1000, T=int(cell.rsplit("_T", 1)[1]), best54=r["best54"])
                row.update({k: float(r[k]) for k in columns})
                rows.append(ratios(row))
    return sorted(
        rows, key=lambda r: (r["T"], r["cell"].startswith("OOFC-"), r["cell"].split("-", 1)[1])
    )


if __name__ == "__main__":
    results = run_batch("reduce", reduce_cell, [(c, T) for c, (_, T) in CELLS.items()], 8)
    by_cell = {item["cell"]: item["rows"] for item in results}
    long = [r for cell in CELLS for r in by_cell[cell]]
    agg.write_csv(OUT / "cells-long.csv", long)
    data = Preview(long)
    preview = [ratios(data.summary(cell)) for cell in CELLS]
    agg.write_csv(OUT / "preview.csv", preview)
    combined = comparison(preview)
    agg.write_csv(OUT / "comparison.csv", combined)

    from figures import ratio_plot, sample_plot

    (OUT / "figs").mkdir(exist_ok=True)
    run_batch("figures", sample_plot, [(cell,) for cell, (_, T) in CELLS.items() if T == 200], 5)
    ratio_plot(combined, MODELS)
