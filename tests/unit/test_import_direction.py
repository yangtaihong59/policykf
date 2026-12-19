"""The method package must not import the benchmark package (policykf_bench depends on policykf, never the reverse)."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src/policykf"


def imported_modules(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_policykf_never_imports_policykf_bench():
    files = sorted(SRC.rglob("*.py"))
    assert files
    offenders = {
        f"{p.relative_to(SRC.parent)}: {m}"
        for p in files
        for m in imported_modules(p)
        if m == "policykf_bench" or m.startswith("policykf_bench.")
    }
    assert not offenders, sorted(offenders)
