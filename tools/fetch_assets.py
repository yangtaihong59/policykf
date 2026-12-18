#!/usr/bin/env python3
"""Download, verify and unpack the PolicyKF release assets into a local directory.

The trained checkpoints and stored evaluation results used in the paper are
published as GitHub Release assets (six ``.tar.zst`` volumes, each
below 2 GiB). This script

1. downloads the selected volumes into ``<dest>/_volumes/`` (or takes them from
   ``--from-dir`` when they were downloaded by hand),
2. checks each volume against the SHA-256 recorded in ``tools/release-assets.json``
   (skipped with a warning while that value is still ``null``),
3. unpacks every volume into ``<dest>/``,
4. unpacks the nested result archives to ``<dest>/<name>/`` and verifies every
   member against ``<dest>/archive-members/<name>.sha256``,
5. verifies every plain file (checkpoints, configs, result arrays) against
   ``tools/release-assets.json``,
6. writes the ``<checkpoint>.pt.sha256`` side files that the checkpoint loader expects.

Afterwards point the code at the directory::

    export POLICYKF_ASSETS=<dest>

Examples::

    python tools/fetch_assets.py --dest /data/policykf-assets
    python tools/fetch_assets.py --dest /data/policykf-assets --groups models results
    python tools/fetch_assets.py --dest /data/policykf-assets --from-dir ~/Downloads
    python tools/fetch_assets.py --list

Only the Python standard library and the ``zstd`` command-line tool are required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

INDEX = Path(__file__).resolve().with_name("release-assets.json")
DEFAULT_REPO = "yangtaihong59/policykf"
DEFAULT_TAG = "assets-v1"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, out: Path) -> None:
    tmp = out.with_suffix(out.suffix + ".part")
    print(f"  download {url}")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(out)


def untar_zst(archive: Path, dest: Path) -> None:
    """Unpack a .tar.zst archive with the zstd CLI (long-window mode) and tarfile."""
    if shutil.which("zstd") is None:
        sys.exit("error: the `zstd` command-line tool is required (e.g. apt install zstd)")
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["zstd", "-d", "-c", "--long=31", str(archive)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                p = Path(member.name)
                if p.is_absolute() or ".." in p.parts or not (member.isfile() or member.isdir()):
                    raise SystemExit(f"error: unsafe member {member.name!r} in {archive.name}")
                tar.extract(member, dest)
    finally:
        proc.stdout.close()
        if proc.wait() != 0:
            raise SystemExit(f"error: zstd failed on {archive}")


def check_sha_list(listing: Path, root: Path) -> int:
    bad = 0
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        target = root / name.strip()
        if not target.is_file() or sha256_file(target) != digest:
            print(f"  MISMATCH {target}")
            bad += 1
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dest", type=Path, help="local directory to fill (later exported as POLICYKF_ASSETS)"
    )
    ap.add_argument(
        "--repo", default=DEFAULT_REPO, help=f"GitHub repository (default {DEFAULT_REPO})"
    )
    ap.add_argument(
        "--tag",
        default=DEFAULT_TAG,
        help=f"release tag holding the volumes (default {DEFAULT_TAG})",
    )
    ap.add_argument(
        "--base-url", help="override the download URL prefix (default: GitHub release download URL)"
    )
    ap.add_argument(
        "--from-dir", type=Path, help="take volumes from this directory instead of downloading"
    )
    ap.add_argument(
        "--groups",
        nargs="*",
        help="only volumes containing these paper groups (e.g. models results prior54 l96)",
    )
    ap.add_argument(
        "--keep-volumes", action="store_true", help="keep the downloaded .tar.zst volumes"
    )
    ap.add_argument(
        "--keep-archives", action="store_true", help="keep nested result .tar.zst after unpacking"
    )
    ap.add_argument("--list", action="store_true", help="print the volume plan and exit")
    ap.add_argument("--index", type=Path, default=INDEX, help=argparse.SUPPRESS)
    args = ap.parse_args()

    index = json.loads(args.index.read_text())
    volumes = index["volumes"]
    if args.groups:
        wanted = set(args.groups)
        volumes = [v for v in volumes if wanted & set(v["paper_groups"])]
    if args.list or args.dest is None:
        for v in index["volumes"]:
            print(
                f"{v['name']}  ({v['size_bytes_uncompressed'] / 1e9:.2f} GB uncompressed; groups: {', '.join(v['paper_groups'])})"
            )
        if args.dest is None and not args.list:
            ap.error("--dest is required unless --list is given")
        return 0

    dest = args.dest.expanduser().resolve()
    vol_dir = dest / "_volumes"
    vol_dir.mkdir(parents=True, exist_ok=True)
    base = args.base_url or f"https://github.com/{args.repo}/releases/download/{args.tag}"

    for v in volumes:
        print(f"[volume] {v['name']}")
        local = (args.from_dir.expanduser() / v["name"]) if args.from_dir else vol_dir / v["name"]
        if not local.is_file():
            if args.from_dir:
                return print(f"error: {local} not found") or 1
            download(f"{base.rstrip('/')}/{v['name']}", local)
        if v.get("sha256"):
            if sha256_file(local) != v["sha256"]:
                print(f"error: SHA-256 mismatch for {local}")
                return 1
        else:
            print("  warning: no volume SHA-256 recorded yet; relying on per-file checks")
        untar_zst(local, dest)
        if not args.from_dir and not args.keep_volumes:
            local.unlink()

    names = {v["name"] for v in volumes}
    bad = 0
    for a in index["assets"]:
        if a["volume"] not in names:
            continue
        path = dest / a["name"]
        if a["name"].endswith(".tar.zst"):
            stem = a["name"][: -len(".tar.zst")]
            if path.is_file():
                if a.get("sha256") and sha256_file(path) != a["sha256"]:
                    print(f"  MISMATCH {path}")
                    bad += 1
                    continue
                untar_zst(path, dest)
                if not args.keep_archives:
                    path.unlink()
            listing = dest / "archive-members" / f"{stem}.sha256"
            if listing.is_file():
                bad += check_sha_list(listing, dest)
            elif not (dest / stem).is_dir():
                print(f"  MISSING {dest / stem}")
                bad += 1
            continue
        if not path.is_file() or sha256_file(path) != a["sha256"]:
            print(f"  MISMATCH {path}")
            bad += 1
            continue
        if a["name"].endswith(".pt"):
            path.with_name(path.name + ".sha256").write_text(f"{a['sha256']}  {path.name}\n")

    if not any(vol_dir.iterdir()):
        vol_dir.rmdir()
    if bad:
        print(f"{bad} file(s) failed verification")
        return 1
    print(f"done. export POLICYKF_ASSETS={dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
