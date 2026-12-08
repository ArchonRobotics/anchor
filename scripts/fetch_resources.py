#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Restore separately distributed resources without replacing source-owned files."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CATALOG = "config/resource_downloads.json"


def relative_path(value, *, allow_empty=False):
    if allow_empty and value == "":
        return PurePosixPath(".")
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Resource paths must be nonempty relative POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "." in path.parts or path.as_posix() != value:
        raise ValueError(f"Unsafe resource path: {value}")
    return path


def checked_path(root, relative):
    """Reject links below an explicitly selected root, including dangling links."""
    path = root
    for part in relative_path(relative).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Resource path is a symlink: {relative}")
    return path


def fingerprint(path):
    value, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
            size += len(block)
    return {"sha256": value.hexdigest(), "bytes": size}


def verify_file(path, expected, label):
    if not path.is_file() or fingerprint(path) != expected:
        raise ValueError(f"Resource SHA256/size mismatch: {label}")


def load_group(root, group):
    catalog = json.loads(checked_path(root, CATALOG).read_text())
    if catalog.get("schema") != "anchor_resource_downloads_v1":
        raise ValueError("Unsupported resource download catalog")
    selected = group or catalog["default_group"]
    if selected not in catalog["groups"]:
        raise ValueError(f"Unknown resource group: {selected}")
    entry = catalog["groups"][selected]
    if entry.get("status") != "available":
        raise ValueError(f"Resource group {selected} is not published yet; see docs/resources.md")
    manifest_path = checked_path(root, entry["model_manifest"])
    manifest = json.loads(manifest_path.read_text())
    base = manifest_path.parent
    files = manifest["files"]
    if not files:
        raise ValueError("Empty model resource manifest")
    for name, info in files.items():
        relative_path(name)
        if set(info) != {"sha256", "bytes"} or not re.fullmatch(r"[0-9a-f]{64}", info["sha256"]):
            raise ValueError(f"Invalid resource identity: {name}")
        if type(info["bytes"]) is not int or info["bytes"] < 0:
            raise ValueError(f"Invalid resource size: {name}")
    fetched = entry["download_files"]
    if not fetched or len(set(fetched)) != len(fetched) or not set(fetched).issubset(files):
        raise ValueError("Download files must be unique entries in the model manifest")
    return selected, entry, base, files


def hf_fetcher(repo_id, revision, subdir):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id or ""):
        raise ValueError("Hugging Face requires an explicit owner/repository ID")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision or ""):
        raise ValueError("Pin --hf-revision to the full 40-character Hugging Face commit SHA")
    prefix = relative_path(subdir, allow_empty=True)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ValueError("Hugging Face download requires: python3 -m pip install huggingface_hub") from error

    def fetch(name, target):
        # Authentication uses the Hub login cache or HF_TOKEN; no credentials in config/CLI.
        cached = hf_hub_download(repo_id=repo_id, revision=revision,
                                 filename=(prefix / name).as_posix(), repo_type="model")
        shutil.copyfile(cached, target)
    return fetch


def restore(root=ROOT, *, group=None, source_dir=None, huggingface=False,
            hf_repo=None, hf_revision=None, hf_subdir=None, verify_only=False):
    root = Path(root).resolve(strict=True)
    selected, entry, base, files = load_group(root, group)
    fetched = set(entry["download_files"])
    missing = []
    for name, info in files.items():
        path = checked_path(base, name)
        if path.exists():
            verify_file(path, info, name)
        elif name not in fetched:
            raise ValueError(f"Missing source-owned model file: {name}; restore the matching source checkout")
        else:
            missing.append(name)
    result = {"schema": "anchor_resource_restore_v1", "group": selected,
              "installed": [], "verified_files": len(files), "passed": False}
    if verify_only:
        if missing:
            raise ValueError("Missing resource files: " + ", ".join(missing))
        return dict(result, passed=True)
    use_hf = huggingface or hf_repo is not None or hf_revision is not None or hf_subdir is not None
    if source_dir is not None and use_hf:
        raise ValueError("Choose either --source-dir or Hugging Face, not both")
    if not missing:
        return dict(result, passed=True)
    if source_dir is not None:
        source = Path(source_dir).resolve(strict=True)
        if not source.is_dir():
            raise ValueError("--source-dir must be the directory containing the model files")

        def fetch(name, target):
            path = checked_path(source, name)
            if not path.is_file():
                raise ValueError(f"Missing source resource: {name}")
            shutil.copyfile(path, target)
    elif use_hf:
        hf = entry.get("huggingface") or {}
        fetch = hf_fetcher(hf_repo or hf.get("repo_id"), hf_revision or hf.get("revision"),
                           hf_subdir if hf_subdir is not None else hf.get("subdir", ""))
    else:
        raise ValueError("Resources are missing. Supply --source-dir with the mounted NAS model directory. "
                         "Hugging Face is not configured by default; see docs/resources.md")
    # Stage all missing files on the destination filesystem and verify before publishing any.
    # Exclusive hard links publish complete bytes and refuse concurrent overwrite.
    created = []
    with tempfile.TemporaryDirectory(prefix=".anchor-resource-", dir=base) as tmp:
        stage = Path(tmp)
        for name in missing:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            fetch(name, target)
            verify_file(target, files[name], name)
        # Recheck the complete source-owned set in case the checkout changed during download.
        for name, info in files.items():
            path = checked_path(base, name)
            if name not in missing or path.exists():
                verify_file(path, info, name)
        try:
            for name in missing:
                destination = checked_path(base, name)
                # Current model is a flat package; no implicit creation of arbitrary source paths.
                if not destination.parent.is_dir():
                    raise ValueError(f"Missing destination directory: {name}")
                if destination.exists():
                    verify_file(destination, files[name], name)
                    continue
                os.link(stage / name, destination)
                created.append((destination, destination.stat()))
                result["installed"].append(name)
            for name, info in files.items():
                verify_file(checked_path(base, name), info, name)
        except Exception:
            for path, identity in reversed(created):
                try:
                    current = path.lstat()
                except FileNotFoundError:
                    continue
                if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
                    path.unlink()
            raise
    return dict(result, passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", help="Resource group (default: current release model)")
    parser.add_argument("--source-dir", type=Path, help="Mounted NAS/local directory containing encoder.onnx, decoder.onnx and numeric_fixture.npz")
    parser.add_argument("--huggingface", action="store_true", help="Use the published Hub configuration or explicit --hf-* arguments")
    parser.add_argument("--hf-repo", help="Hugging Face model repository ID")
    parser.add_argument("--hf-revision", help="Immutable 40-character Hub commit SHA")
    parser.add_argument("--hf-subdir", help="Model directory within the Hub repository (default: repository root)")
    parser.add_argument("--verify-only", action="store_true", help="Check the complete local model package without downloading")
    args = parser.parse_args()
    try:
        result = restore(**vars(args))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Resource restore failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
