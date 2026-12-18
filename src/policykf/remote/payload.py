"""Source/controller payload freezing and remote bootstrap scripts."""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import tarfile
from collections.abc import Iterator
from pathlib import Path

from . import DENIED_COMPONENTS, inside, relative, sha, write

# Source/config only; never touches sealed eval data or private dirs, and excludes weights, data, and caches.
EXCLUDE = {
    "private",
    "test64",
    "confirm",
    "oof-b",
    ".git",
    "__pycache__",
    ".pytest_cache",
    "outputs",
    "node_modules",
    ".ruff_cache",
}
SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".c", ".h", ".cuh", ".cpp"}
REMOTE_REL = Path("src/policykf/remote")


def eligible(rel: str) -> bool:
    p = Path(rel)
    return (
        not any(x.lower() in EXCLUDE for x in p.parts)
        and p.suffix in SUFFIXES
        and not p.is_relative_to(REMOTE_REL)
        and not any(p.parts[i : i + 2] == ("policykf", "remote") for i in range(len(p.parts) - 1))
    )


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def committed_files(root: Path, commit: str, include: str) -> Iterator[tuple[str, bytes]]:
    """When an explicit include enters a submodule, read the gitlink pinned by the parent commit, never current HEAD."""
    if include != ".":
        parts = Path(include).parts
        for depth in range(1, len(parts) + 1):
            prefix = Path(*parts[:depth]).as_posix()
            row = _git(root, "ls-tree", "-z", commit, "--", prefix)
            if row.startswith(b"160000 "):
                sub = root / prefix
                actual = _git(sub, "rev-parse", "--show-toplevel").decode().strip()
                if Path(actual).resolve() != sub.resolve():
                    raise ValueError(f"submodule not initialized: {prefix}")
                sub_sha = row.split(b"\t", 1)[0].split()[2].decode()
                rest = Path(*parts[depth:]).as_posix()
                for rel, content in committed_files(sub, sub_sha, rest):
                    yield prefix + "/" + rel, content
                return
    listing = _git(root, "ls-tree", "-rz", "--full-tree", commit, "--", include)
    matched = False
    for row in listing.split(b"\0"):
        if not row:
            continue
        meta, raw = row.split(b"\t", 1)
        rel = raw.decode()
        if not eligible(rel):
            continue
        relative(rel)
        if meta.split()[0] not in {b"100644", b"100755"}:
            raise ValueError(f"source must be a regular file: {rel}")
        matched = True
        yield rel, _git(root, "show", commit + ":" + rel)
    if not matched:
        raise ValueError(f"source include matched no source files: {include}")


def source_files(source: dict) -> Iterator[tuple[str, bytes]]:
    """Enumerate explicit include subtrees only; filter paths before reading file contents."""
    root = Path(source["root"])
    if root.is_symlink() or any(x.lower() in DENIED_COMPONENTS for x in root.parts):
        raise ValueError("source root cannot enter a sealed/private directory or symlink")
    if "commit" in source:
        commit = (
            _git(root, "rev-parse", "--verify", "--end-of-options", source["commit"] + "^{commit}")
            .decode()
            .strip()
        )
        seen = set()
        for item in source["include"]:
            for rel, content in committed_files(root, commit, item):
                if rel not in seen:
                    seen.add(rel)
                    yield rel, content
    else:
        seen = set()
        for item in source["include"]:
            start = inside(root, item)
            if not start.exists():
                raise FileNotFoundError(start)
            if start.is_file():
                if eligible(item) and item not in seen:
                    seen.add(item)
                    yield item, start.read_bytes()
                continue
            for directory, dirs, files in os.walk(start, followlinks=False):
                dirs[:] = [d for d in dirs if d.lower() not in EXCLUDE]
                for filename in files:
                    rel = (Path(directory) / filename).relative_to(root).as_posix()
                    if rel not in seen and eligible(rel):
                        seen.add(rel)
                        yield rel, inside(root, rel).read_bytes()


def build(p: dict) -> dict:
    """Create a non-overwriting tar archive and SHA-256 manifest in the run's dedicated local directory."""
    local = Path(p["local_dir"])
    local.mkdir(parents=True, exist_ok=False)
    manifest = {}
    archive = local / "payload.tar"
    source = p["source"]
    commit = (
        _git(
            Path(source["root"]),
            "rev-parse",
            "--verify",
            "--end-of-options",
            source["commit"] + "^{commit}",
        )
        .decode()
        .strip()
        if "commit" in source
        else None
    )
    p["source_commit"] = (
        commit  # Frozen directories have no git commit identity; never fabricate one.
    )
    p["source_mode"] = "git" if commit else "frozen"
    runtime_root = Path(__file__).parent
    try:
        runtime_revision = dict(
            commit=_git(runtime_root, "rev-parse", "HEAD").decode().strip(),
            diff_stat=_git(runtime_root, "diff", "--stat", "HEAD", "--", ".").decode(),
            worktree_status=_git(runtime_root, "status", "--porcelain", "--", ".").decode(),
        )
    except subprocess.CalledProcessError:
        runtime_revision = dict(commit=None, note="runtime is an installed/frozen package")
    with tarfile.open(archive, "x") as tar:

        def add(rel: str, content: bytes) -> None:
            relative(rel)
            info = tarfile.TarInfo(rel)
            info.size, info.mode = len(content), 0o644
            tar.addfile(info, io.BytesIO(content))
            manifest[rel] = hashlib.sha256(content).hexdigest()

        count = 0
        for rel, content in source_files(source):
            add("source/" + rel, content)
            count += 1
        if not count:
            raise ValueError("source include matched no source files")
        # Single authoritative copy of the controller runtime; scientific source excludes a duplicate remote/.
        for path in sorted(Path(__file__).parent.glob("*.py")):
            add("runtime/remote/" + path.name, path.read_bytes())
        write(local / "plan.json", p)
        add("plan.json", (local / "plan.json").read_bytes())
    result = dict(
        runtime_revision=runtime_revision,
        source_mode=p["source_mode"],
        source_commit=commit,
        files=manifest,
        archive_sha256=sha(archive),
    )
    write(local / "payload-manifest.json", result)
    return result


RESERVE = r"""
import json, pathlib, sys
p=json.load(sys.stdin); root=pathlib.Path(p['root'])
root.mkdir(parents=True, exist_ok=False)
print(json.dumps({'created': str(root)}))
"""

EXTRACT = r"""
import hashlib, json, pathlib, sys, tarfile
p=json.load(sys.stdin); root=pathlib.Path(p['root']); m=p['manifest']
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()
archive=root/'payload.tar'
if sha(archive)!=m['archive_sha256']: raise ValueError('payload archive SHA256 mismatch')
with tarfile.open(archive) as t:
    names=[]
    for item in t.getmembers():
        rel=pathlib.PurePosixPath(item.name)
        if not item.isfile() or rel.is_absolute() or '..' in rel.parts:
            raise ValueError('unsafe tar entry')
        if item.name not in m['files'] or item.name in names:
            raise ValueError('undeclared or duplicate tar entry')
        names.append(item.name)
    if set(names)!=set(m['files']): raise ValueError('payload file set mismatch')
    for item in t.getmembers():
        dest=root/item.name; dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as out: out.write(t.extractfile(item).read())
for rel,h in m['files'].items():
    if sha(root/rel)!=h: raise ValueError('payload source SHA256 mismatch: '+rel)
(root/'payload-manifest.json').write_text(json.dumps(m,indent=2)+'\n')
print(json.dumps({'verified_files':len(m['files'])}))
"""

SNAPSHOT = r"""
import json, pathlib, sys, time
p=json.load(sys.stdin); e=pathlib.Path(p['root'])/'events'
def read(name):
    path=e/name
    return json.loads(path.read_text()) if path.exists() else {}
h=read('heartbeat.json'); pid=h.get('pid'); alive=None
if pid:
    try:
        fields=pathlib.Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()
        alive=fields[0]!='Z' and fields[19]==str(h.get('proc_start'))
    except (FileNotFoundError,ProcessLookupError): alive=False
print(json.dumps(dict(heartbeat=h,event=read('event.json'),pipeline=read('pipeline.json'),
    budget=read('budget.json'),disk=read('disk.json'),anomaly=read('anomaly.json'),
    controller_alive=alive,observed_at=time.time())))
"""

MANIFEST = r"""
import json, pathlib, sys
p=json.load(sys.stdin); root=pathlib.Path(p['root'])
print(json.dumps({'text':(root/'events/return-manifest.json').read_text()}))
"""
