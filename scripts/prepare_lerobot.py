#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Install the pinned LeRobot dataset sources using only the standard library."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
REVISION = "a445d9c9da6bea99a8972daa4fe1fdd053d711d2"
PREFIX = "external_dependencies/lerobot/"
RECEIPT = "SOURCE_PROVENANCE.json"


def catalog(root):
    entries = json.loads((root / "config/runtime_resources.json").read_bytes())["entries"]
    files = {key[len(PREFIX):]: spec for key, spec in entries.items() if key.startswith(PREFIX)}
    if ({name for name in files if not name.endswith(".py")} !=
            {"LICENSE", "lerobot/common/datasets/card_template.md", RECEIPT} or len(files) != 18):
        raise ValueError("Incomplete LeRobot source catalog")
    for name, spec in files.items():
        if (Path(name).is_absolute() or ".." in name.split("/") or Path(name).as_posix() != name
                or spec["type"] != "file" or not 0 < spec["bytes"] <= 1024 * 1024):
            raise ValueError(f"Invalid LeRobot file entry: {name}")
    check(RECEIPT, provenance(files), files[RECEIPT])
    return files


def provenance(files):
    record = {"repository": "https://github.com/huggingface/lerobot", "commit": REVISION,
              "files_sha256": {name: spec["sha256"] for name, spec in files.items() if name != RECEIPT}}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


def check(name, data, spec):
    if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"LeRobot size or SHA256 mismatch: {name}")


def verify(folder, files):
    if folder.parent.is_symlink() or folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Expected a local LeRobot directory at {folder}")
    present = set()
    for path in folder.rglob("*"):
        rel = path.relative_to(folder)
        if path.is_symlink():
            raise ValueError(f"Unexpected LeRobot symlink: {rel}")
        if path.is_dir() or ("__pycache__" in rel.parts and path.suffix == ".pyc"):
            continue
        if rel.as_posix() not in files or not path.is_file():
            raise ValueError(f"Unexpected LeRobot file: {rel}")
        present.add(rel.as_posix())
    if present != set(files):
        raise ValueError(f"Missing LeRobot files: {sorted(set(files) - present)}")
    for name, spec in files.items():
        with (folder / name).open("rb") as stream:
            check(name, stream.read(spec["bytes"] + 1), spec)


def download(name, limit):
    url = f"https://raw.githubusercontent.com/huggingface/lerobot/{REVISION}/{name}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                return response.read(limit + 1)
        except (OSError, HTTPException) as error:
            if attempt == 2:
                raise OSError(f"Could not fetch {name}. Use --source-dir with a local LeRobot checkout.") from error
            time.sleep(1 + attempt)


def prepare(root=ROOT, *, source_dir=None, verify_only=False):
    files = catalog(root)
    folder = root / PREFIX
    if source_dir is None and os.environ.get("UV_OFFLINE", "").lower() in {"true", "1", "yes", "on"}:
        if not folder.exists():
            raise ValueError("Offline setup requires local sources. Run prepare_lerobot.py --source-dir PATH first.")
        verify_only = True
    if verify_only or folder.exists() or folder.is_symlink() or folder.parent.is_symlink():
        verify(folder, files)
        return

    def install(name):
        spec = files[name]
        if name == RECEIPT:
            data = provenance(files)
        elif source_dir is None:
            data = download(name, spec["bytes"])
        else:
            source = source_dir / name
            if not source.is_file() or not source.resolve().is_relative_to(source_dir.resolve()):
                raise ValueError(f"Missing or out-of-tree LeRobot source: {name}")
            with source.open("rb") as stream:
                data = stream.read(spec["bytes"] + 1)
        check(name, data, spec)
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lerobot-", dir=folder.parent) as temp:
        stage = Path(temp) / "lerobot"
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(install, files))
        verify(stage, files)
        stage.rename(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--source-dir", type=Path, help="Read files from an upstream checkout or prepared subset")
    options.add_argument("--verify-only", action="store_true", help="Check the installed sources without downloading")
    args = parser.parse_args()
    try:
        prepare(**vars(args))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"LeRobot setup failed: {error}\n")
    print(f"Verified 17 LeRobot files at {REVISION} and their provenance.")


if __name__ == "__main__":
    main()
