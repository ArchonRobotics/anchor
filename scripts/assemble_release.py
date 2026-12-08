#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Assemble a clean installation from audited source and separately supplied resources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from package_release import ROOT, RESOURCES, approved_entries, validate_name, validate_contents


def assemble(source, resources, output):
    source, resources, output = (Path(p).resolve() for p in (source, resources, output))
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(resources):
        raise ValueError("Output must be a new directory outside both inputs")
    approved = approved_entries(source)
    manifest = json.loads((source/RESOURCES).read_text())
    if manifest.get("schema") != "anchor_runtime_resources_v1":
        raise ValueError("Unsupported resource manifest")
    entries = manifest["entries"]
    if set(entries).intersection(approved):
        raise ValueError("Resources must not replace source files")
    # Preflight every input before creating an installation. Never overlay an old tree.
    for name, info in entries.items():
        validate_name(name)
        path = resources/name
        if not path.resolve(strict=True).is_relative_to(resources):
            raise ValueError(f"Resource symlink escapes input: {name}")
        if info["type"] == "symlink":
            if not path.is_symlink() or str(path.readlink()) != info["target"]:
                raise ValueError(f"Resource symlink mismatch: {name}")
            target = path.resolve().relative_to(resources).as_posix()
            if (target not in entries and target not in approved
                    and not any(name.startswith(target+"/") for name in entries)):
                raise ValueError(f"Resource symlink target is not packaged: {name}")
        elif info["type"] == "file":
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Resource type mismatch: {name}")
            raw = path.read_bytes()
            if len(raw) != info["bytes"] or hashlib.sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError(f"Resource SHA256 mismatch: {name}")
            validate_contents(name, raw)
        else:
            raise ValueError(f"Unsupported resource type: {name}")
    output.mkdir(parents=True)
    try:
        for origin, inventory in ((source, approved), (resources, entries)):
            for name, info in sorted(inventory.items()):
                target = output/name
                if info["type"] == "directory":
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if info["type"] == "symlink":
                        target.symlink_to(info["target"])
                    else:
                        shutil.copy2(origin/name, target)
                        if "sha256" in info and hashlib.sha256(target.read_bytes()).hexdigest() != info["sha256"]:
                            raise ValueError(f"Resource changed while copying: {name}")
        approved_entries(output)
        for model_name in ("anchor1", "super-anchor1", "anchor_1_release_v0"):
            model = output/"policy"/model_name
            model_manifest = model/"model_manifest.json"
            if model_manifest.exists():
                for name, info in json.loads(model_manifest.read_text())["files"].items():
                    validate_name(name)
                    if hashlib.sha256((model/name).read_bytes()).hexdigest() != info["sha256"]:
                        raise ValueError(f"Mixed model package: {model_name}/{name}")
    except Exception:
        shutil.rmtree(output)
        raise
    return {"schema": "anchor_clean_install_v1", "source_entries": len(approved),
            "resource_entries": len(entries), "output": str(output), "history_included": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--resources", type=Path, required=True,
                        help="Extracted resource tree matching config/runtime_resources.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(assemble(args.source, args.resources, args.output), indent=2))


if __name__ == "__main__":
    main()
