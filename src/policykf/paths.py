"""PolicyKF path resolution and root-variable expansion.

Data and asset paths in registries and manifests may start with a root variable:
``$POLICYKF_ASSETS/...`` (downloaded release assets), ``$POLICYKF_DATA/...``
(writable data/output root), or ``$POLICYKF_REPO/...`` (repository root).

Repository root resolution order:
1. ``POLICYKF_REPO`` environment variable, if set and non-empty.
2. Walk upwards from the current working directory (or an explicit ``start``
   path) until a directory containing ``pyproject.toml`` is found.
3. If installed in editable mode from a source tree, fall back to the parent
   source checkout containing both ``pyproject.toml`` and ``configs/``.
4. Otherwise raise ``FileNotFoundError`` with instructions.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ROOT_VARIABLES = ("POLICYKF_DATA", "POLICYKF_ASSETS", "POLICYKF_REPO")


def _find_pyproject(start: Path) -> Path | None:
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


def repo_root(start: str | os.PathLike | None = None) -> Path:
    """Locate the PolicyKF repository root directory.

    Resolution order:
    1. ``POLICYKF_REPO`` environment variable.
    2. Walk upwards from ``start`` (default: current working directory) for ``pyproject.toml``.
    3. Editable-checkout fallback (``src/policykf/paths.py`` -> repo root).
    """
    env = os.environ.get("POLICYKF_REPO", "").strip()
    if env:
        return Path(env).expanduser().resolve()

    found = _find_pyproject(Path(start) if start is not None else Path.cwd())
    if found is not None:
        return found

    editable = Path(__file__).resolve().parents[2]
    if (editable / "pyproject.toml").is_file() and (editable / "configs").is_dir():
        return editable

    raise FileNotFoundError(
        "Could not locate the PolicyKF repository root (no pyproject.toml found "
        "above the current working directory). Run from inside the repository or "
        "set POLICYKF_REPO=/path/to/policykf."
    )


def configs_dir(start: str | os.PathLike | None = None) -> Path:
    """Return the repository ``configs/`` directory."""
    return repo_root(start) / "configs"


def expand_root(path: str | os.PathLike) -> str:
    """Expand a leading root variable (``$POLICYKF_*``); leave unset variables intact."""
    text = os.fspath(path)
    for name in ROOT_VARIABLES:
        token = "$" + name
        if text == token or text.startswith(token + "/"):
            value = os.environ.get(name, "").strip()
            if not value and name == "POLICYKF_REPO":
                try:
                    value = str(repo_root())
                except FileNotFoundError:
                    value = ""
            return value + text[len(token) :] if value else text
    return text


def is_rooted(path: str | os.PathLike) -> bool:
    """Return True for absolute paths or paths starting with a root variable."""
    text = os.fspath(path)
    return Path(text).is_absolute() or any(
        text == "$" + n or text.startswith("$" + n + "/") for n in ROOT_VARIABLES
    )


def resource_path(path: str | os.PathLike) -> Path:
    """Expand leading root variables without checking existence or searching fallbacks."""
    return Path(expand_root(path))


def resource_text(path: str | os.PathLike) -> str:
    """Return expanded path string, preserving the original string if unchanged."""
    original = os.fspath(path)
    actual = resource_path(original)
    return original if actual == Path(original) else str(actual)


def with_resource_locations(record: dict[str, Any]) -> dict[str, Any]:
    """Attach a ``resource_locations`` map for expanded paths while keeping originals intact."""
    locations: dict[str, str] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, (str, Path)) and is_rooted(value):
            actual = resource_path(value)
            if actual != Path(value):
                locations[str(value)] = str(actual)

    visit(record)
    if not locations:
        return record
    return {**record, "resource_locations": locations}
