#!/usr/bin/env python3
"""Summarize H743 (v5, FP64 -O3) and F411 (f411c, FP32 -O3) classic filter board results.

Given board result directories for H743 and F411, outputs:
  1. Per-method 4-trajectory median (us/step) table for all 23 methods;
  2. Table IV (tab:cost) grouped summary:
     - Nominal KF
     - NUV-OIKF / MCKF, tuned (2 values)
     - NUV-OIKF / MCKF, default (2 values)
     - VB, tuned (18 methods) min-max
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

TRACKS = ("YH10-sel0001", "YH16-sel0001", "YH21-sel0001", "YH22-sel0001")

TUNED_VB18 = [
    "RSTKF@YH07",
    "st_ghsst@YH07",
    "sl_ghsst@YH07",
    "vg_ghsst@YH07",
    "st_ghvg@YH07",
    "sl_ghvg@YH07",
    "vg_ghvg@YH07",
    "RSTKF_fixed@YH09",
    "RSTKF_adaptive@YH09",
    "ASTF@YH10",
    "RSTKF@YH10",
    "STKF@YH12",
    "mixture_STKF@YH12",
    "MORKF@YH13",
    "AORKF@YH16",
    "SWRKF@YH21",
    "SSMKF@YH22",
    "SSMKF-S@YH22",
]

METHODS = [
    ("KF", "Nominal KF"),
    ("OIKF-tuned", "NUV-OIKF/MCKF tuned"),
    ("MCKF-tuned", "NUV-OIKF/MCKF tuned"),
    ("OIKF-default", "NUV-OIKF/MCKF default"),
    ("MCKF-default", "NUV-OIKF/MCKF default"),
    *((m, "VB tuned (18)") for m in TUNED_VB18),
]

H743_BUILDS = {"fp64-O3-mb", "fp64-O3-vb17", "fp64-O3-swrkf"}
F411_BUILDS = {"fp32-O3-mb", "fp32-O3-vb17", "fp32-O3-swrkf"}


def load_board_dir(folder: Path, allowed_builds: set[str], label: str) -> tuple[dict, list[str]]:
    """Load latest CSV rows for allowed_builds from folder (recursively)."""
    if not folder.is_dir():
        raise FileNotFoundError(f"{label} result directory not found: {folder}")

    warnings: list[str] = []
    # Check F411 CLOCK lines if logs exist
    for log_path in sorted(folder.rglob("*.log")):
        try:
            text = log_path.read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("CLOCK,HSI,"):
                warnings.append(f"[{label}] Clock fallback detected ({log_path.name}): {line}")

    csv_files = sorted(
        (
            p
            for p in folder.rglob("*.csv")
            if p.name != "expected.csv" and not p.name.startswith("smoke")
        ),
        key=lambda p: (p.stat().st_mtime, str(p)),
    )
    records: dict[tuple[str, str], dict] = {}
    for path in csv_files:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "us_per_step_median" not in reader.fieldnames:
                continue
            for row in reader:
                if row.get("build") not in allowed_builds:
                    continue
                key = (row["method"], row["track"])
                records[key] = dict(
                    build=row["build"],
                    method=row["method"],
                    track=row["track"],
                    steps=int(row["steps"]),
                    status=row["status"],
                    us=float(row["us_per_step_median"]) if row["status"] == "OK" else None,
                    cycles=float(row["cycles_per_step_median"]) if row["status"] == "OK" else None,
                    crc32=row.get("crc32", ""),
                    source=str(path),
                )

    per_method: dict[str, dict] = {}
    for method, group in METHODS:
        tracks_data = {}
        missing = []
        for tr in TRACKS:
            rec = records.get((method, tr))
            if rec is None:
                missing.append(tr)
            else:
                tracks_data[tr] = rec
        if missing:
            per_method[method] = dict(
                method=method,
                group=group,
                status="MISSING",
                median_us=None,
                tracks=tracks_data,
                note=f"missing {len(missing)} ({', '.join(missing)})",
            )
            warnings.append(f"[{label}] {method} missing tracks: {', '.join(missing)}")
            continue

        statuses = [tracks_data[tr]["status"] for tr in TRACKS]
        if all(s == "OK" for s in statuses):
            vals = [tracks_data[tr]["us"] for tr in TRACKS]
            med = statistics.median(vals)
            per_method[method] = dict(
                method=method,
                group=group,
                status="OK",
                median_us=med,
                min_us=min(vals),
                max_us=max(vals),
                tracks=tracks_data,
                note="",
            )
        else:
            counts: dict[str, int] = {}
            for s in statuses:
                counts[s] = counts.get(s, 0) + 1
            desc = ", ".join(f"{k} {v}/4" for k, v in counts.items())
            ok_vals = [tracks_data[tr]["us"] for tr in TRACKS if tracks_data[tr]["status"] == "OK"]
            per_method[method] = dict(
                method=method,
                group=group,
                status=statuses[0] if len(counts) == 1 else "MIXED",
                median_us=None,
                ok_vals=ok_vals,
                tracks=tracks_data,
                note=desc,
            )
    return per_method, warnings


def fmt_num(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}"


def fmt_cell(entry: dict | None, digits: int = 2) -> str:
    if entry is None:
        return "—"
    if entry["status"] == "OK":
        return f"{entry['median_us']:.{digits}f}"
    return entry["note"]


def summarize_table4(data: dict | None, digits: int = 2) -> dict:
    if data is None:
        return {k: "—" for k in ("kf", "mb_tuned", "mb_default", "vb18", "vb18_detail")}

    kf = fmt_cell(data["KF"], digits)
    mb_tuned = f"{fmt_cell(data['OIKF-tuned'], digits)} / {fmt_cell(data['MCKF-tuned'], digits)}"
    mb_default = (
        f"{fmt_cell(data['OIKF-default'], digits)} / {fmt_cell(data['MCKF-default'], digits)}"
    )

    valid_vb = [(m, data[m]["median_us"]) for m in TUNED_VB18 if data[m]["status"] == "OK"]
    invalid_vb = [(m, data[m]["note"]) for m in TUNED_VB18 if data[m]["status"] != "OK"]
    if valid_vb:
        lo_m, lo_v = min(valid_vb, key=lambda x: x[1])
        hi_m, hi_v = max(valid_vb, key=lambda x: x[1])
        med_v = statistics.median(v for _, v in valid_vb)
        vb18 = f"{lo_v:.{digits}f}–{hi_v:.{digits}f}"
        detail = f"valid {len(valid_vb)}/18; min {lo_m} ({lo_v:.{digits}f}), median {med_v:.{digits}f}, max {hi_m} ({hi_v:.{digits}f})"
        if invalid_vb:
            detail += "; excluded: " + ", ".join(f"{m} ({n})" for m, n in invalid_vb)
    else:
        vb18 = "—"
        detail = "no valid data"
    return dict(kf=kf, mb_tuned=mb_tuned, mb_default=mb_default, vb18=vb18, vb18_detail=detail)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h743", type=Path, help="H743PRO v5 on-board result directory")
    ap.add_argument("--f411", type=Path, help="STM32F411 f411c on-board result directory")
    ap.add_argument("--digits", type=int, default=2, help="Decimal places in output (default 2)")
    ap.add_argument("--csv", type=Path, help="Optional: export 23-method detailed CSV")
    ap.add_argument("--json", type=Path, help="Optional: export summary JSON")
    args = ap.parse_args()

    if not args.h743 and not args.f411:
        ap.error("Please provide at least one of --h743 or --f411 result directories")

    all_warnings: list[str] = []
    h743_data = f411_data = None
    if args.h743:
        h743_data, w = load_board_dir(args.h743, H743_BUILDS, "H743")
        all_warnings.extend(w)
    if args.f411:
        f411_data, w = load_board_dir(args.f411, F411_BUILDS, "F411")
        all_warnings.extend(w)

    d = args.digits
    print("## 1. Per-Method 4-Trajectory Medians (µs/step)\n")
    print(
        "| # | Method | Group | H743 Median (µs/step) | H743 4 Tracks (YH10/16/21/22) | F411 Median (µs/step) | F411 4 Tracks (YH10/16/21/22) |"
    )
    print("|---:|---|---|---:|---|---:|---|")
    csv_out_rows = []
    for idx, (method, group) in enumerate(METHODS, 1):
        he = h743_data[method] if h743_data else None
        fe = f411_data[method] if f411_data else None

        def fmt_tracks(entry):
            if not entry or not entry["tracks"]:
                return "—"
            parts = []
            for tr in TRACKS:
                r = entry["tracks"].get(tr)
                if r is None:
                    parts.append("—")
                elif r["status"] == "OK":
                    parts.append(f"{r['us']:.{d}f}")
                else:
                    parts.append(r["status"])
            return " / ".join(parts)

        print(
            f"| {idx} | `{method}` | {group} | {fmt_cell(he, d)} | {fmt_tracks(he)} | {fmt_cell(fe, d)} | {fmt_tracks(fe)} |"
        )
        csv_out_rows.append(
            dict(
                method=method,
                group=group,
                h743_status=he["status"] if he else "",
                h743_median_us=f"{he['median_us']:.6f}"
                if he and he["median_us"] is not None
                else "",
                f411_status=fe["status"] if fe else "",
                f411_median_us=f"{fe['median_us']:.6f}"
                if fe and fe["median_us"] is not None
                else "",
            )
        )

    t4_h = summarize_table4(h743_data, d)
    t4_f = summarize_table4(f411_data, d)
    print("\n## 2. Table IV (tab:cost) Grouped Summary (µs/step)\n")
    print("| Table IV Row | H743 (-O3, FP64) | F411 (-O3, FP32) |")
    print("|---|---:|---:|")
    print(f"| Nominal KF | {t4_h['kf']} | {t4_f['kf']} |")
    print(f"| NUV-OIKF / MCKF, tuned | {t4_h['mb_tuned']} | {t4_f['mb_tuned']} |")
    print(f"| NUV-OIKF / MCKF, default | {t4_h['mb_default']} | {t4_f['mb_default']} |")
    print(f"| VB, tuned (18) | {t4_h['vb18']} | {t4_f['vb18']} |")

    print("\n### Tuned VB (18) Range Details")
    if h743_data:
        print(f"- **H743**: {t4_h['vb18_detail']}")
    if f411_data:
        print(f"- **F411**: {t4_f['vb18_detail']}")

    if all_warnings:
        print("\n### Warnings", file=sys.stderr)
        for w in all_warnings:
            print(f"- {w}", file=sys.stderr)

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_out_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_out_rows)
    if args.json:
        args.json.write_text(
            json.dumps(
                dict(
                    table4=dict(h743=t4_h, f411=t4_f),
                    methods=csv_out_rows,
                    warnings=all_warnings,
                ),
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
