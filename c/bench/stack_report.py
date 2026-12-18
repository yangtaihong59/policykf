"""Stack usage report: parse GCC -fstack-usage / -fcallgraph-info=su .ci files to compute worst-case call-chain stack depth.

Usage: python3 stack_report.py build/stack64 [build/stack32 ...]
Output: own stack frame and worst-case call-chain stack depth (bytes, x86-64 -O2) for each public entry
(*_init, *_step, *_work_bytes, gpb_bank_build, cv_model_trackset, policykf_net_load, policykf_net_forward).
External library calls (libm exp/log/sqrt/pow/cos, etc.) have unknown stack usage and are listed separately;
glibc implementations are typically well under 1 KB, and target libm should be verified when porting.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NODE = re.compile(r'node:\s*\{\s*title:\s*"([^"]+)"\s*label:\s*"([^"]*)"')
EDGE = re.compile(r'edge:\s*\{\s*sourcename:\s*"([^"]+)"\s*targetname:\s*"([^"]+)"')
BYTES = re.compile(r"(\d+) bytes \((static|dynamic|dynamic,bounded)\)")


def load(dirpath: Path):
    own, kind, edges, external = {}, {}, {}, set()
    for ci in sorted(dirpath.glob("*.ci")):
        text = ci.read_text()
        for title, label in NODE.findall(text):
            m = BYTES.search(label)
            if m:
                own[title] = int(m.group(1))
                kind[title] = m.group(2)
            else:
                external.add(title)
        for a, b in EDGE.findall(text):
            edges.setdefault(a, set()).add(b)
    return own, kind, edges, external - set(own)


def depth(fn, own, edges, memo, stack=()):
    if fn in memo:
        return memo[fn]
    if fn in stack:
        raise RuntimeError(f"Recursion detected: {' -> '.join(stack + (fn,))}")
    best, path = 0, ()
    for g in sorted(edges.get(fn, ())):
        if g in own:
            d, p = depth(g, own, edges, memo, stack + (fn,))
            if d > best:
                best, path = d, p
    memo[fn] = (own.get(fn, 0) + best, (fn,) + path)
    return memo[fn]


def report(dirpath: Path) -> dict:
    own, kind, edges, external = load(dirpath)
    memo: dict = {}
    entries = sorted(
        f
        for f in own
        if re.search(r"_(init|step|work_bytes)$", f)
        or f in ("gpb_bank_build", "cv_model_trackset", "policykf_net_load", "policykf_net_forward")
    )
    rows = []
    for f in entries:
        d, path = depth(f, own, edges, memo)
        ext = sorted({g for p in path for g in edges.get(p, ()) if g not in own})
        rows.append(
            dict(
                entry=f,
                own_bytes=own[f],
                kind=kind[f],
                chain_bytes=d,
                chain=" > ".join(path),
                external_calls=ext,
            )
        )
    dyn = sorted(f for f, k in kind.items() if k != "static")
    return dict(
        dir=str(dirpath),
        functions=len(own),
        dynamic_frames=dyn,
        max_own=max(own.values()),
        max_own_fn=max(own, key=own.get),
        entries=rows,
        external_functions=sorted(external),
    )


def main():
    out = {}
    for d in sys.argv[1:]:
        r = report(Path(d))
        out[d] = r
        print(
            f"== {d}: {r['functions']} functions, max single frame {r['max_own']} B ({r['max_own_fn']}), "
            f"non-static frames: {r['dynamic_frames'] or 'none'}"
        )
        for e in r["entries"]:
            print(
                f"  {e['entry']:22s} own {e['own_bytes']:5d} B  worst-chain {e['chain_bytes']:5d} B  "
                f"[{e['chain']}]  ext: {','.join(e['external_calls']) or '-'}"
            )
    Path(sys.argv[1]).parent.joinpath("stack_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    main()
