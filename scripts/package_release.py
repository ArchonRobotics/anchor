#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Build and audit the explicitly approved deployment-only source package."""
import argparse
import ast
import gzip
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "config/public_files.json"
RESOURCES = "config/runtime_resources.json"
EXCLUDE = {".git", ".agents", ".aws", ".codex", ".cache", "__pycache__", ".pytest_cache", ".ruff_cache"}
# Optional validation data is audited as an explicit archive input, not source.
TOP_EXCLUDE = {".deps", "artifacts", "reports", "validation", "develop"}
OFFLINE_LIBRARY = PurePosixPath("data/offline/anchor_1_release_v0")
LOCAL_PROFILES = {"config/pico.json", "config/pnl.json"}
PRIVATE_SDK = "external_dependencies/MocapApi"
FORBIDDEN_PREFIXES = (
    "develop",
    PRIVATE_SDK,
    "gear_sonic", "gear_sonic_deploy", "deploy/trl", "deploy/envs", "deploy/learning",
    "external_dependencies/lerobot/lerobot/common/policies",
    "external_dependencies/lerobot/lerobot/common/optim",
    "external_dependencies/lerobot/lerobot/common/envs",
    "external_dependencies/lerobot/lerobot/scripts",
)
FORBIDDEN_NAMES = {"train.py", "train_utils.py", "onnxruntime_training.h",
                   "onnxruntime_training_c_api.h", "onnxruntime_training_cxx_api.h",
                   "onnxruntime_training_cxx_inline.h"}
PRIVATE_MODEL_KEYS = {"original_training_curriculum", "training_curriculum_used",
                      "training_curriculum_enabled", "critic_obs", "training_tokenizer",
                      "CPU_observation_contract", "checkpoint_path", "config_path",
                      "wm_training_recipe", "s0_actor_export", "native_counters",
                      "frozen_parent_curriculum",
                      "config_semantics", "non_encoder_constructor_metadata",
                      "strict_actor_state_key", "strict_actor_key_count",
                      "temporary_state_gradient_flag_in_deployment"}


def ignored(relative):
    if relative.parts[0] == "data":
        # Traverse only the reviewed example library and its parent directories.
        # New files inside it still require explicit public_files.json approval.
        if not (relative == OFFLINE_LIBRARY or OFFLINE_LIBRARY in relative.parents
                or relative in OFFLINE_LIBRARY.parents):
            return True
    if relative.parts[0] == "policy" and len(relative.parts) > 1 and relative.parts[1].startswith("test"):
        return True
    if relative.as_posix() == PRIVATE_SDK or relative.as_posix().startswith(PRIVATE_SDK + "/"):
        return True
    return relative.parts[:2] == ("deploy", "logs") or relative.as_posix() in LOCAL_PROFILES or relative.parts[0] in TOP_EXCLUDE or any(
        part in EXCLUDE or part in ("build", "target") or part.startswith((".venv", "build-"))
        or part.endswith((".egg-info", ".trt", ".engine")) or ".trt." in part or ".engine." in part
        for part in relative.parts)


def source_entries(root):
    entries = {}
    resource_manifest = root/RESOURCES
    resources = json.loads(resource_manifest.read_text())["entries"] if resource_manifest.exists() else {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if not ignored((Path(directory)/name).relative_to(root))]
        for name in dirs+files:
            path = Path(directory)/name
            relative = path.relative_to(root)
            if ignored(relative) or relative.as_posix() in resources:
                continue
            if path.is_symlink():
                entries[relative.as_posix()] = {"type": "symlink", "target": str(path.readlink())}
            elif path.is_dir():
                entries[relative.as_posix()] = {"type": "directory"}
            elif path.is_file():
                entries[relative.as_posix()] = {"type": "file"}
            else:
                raise ValueError(f"Unsupported source entry: {relative}")
    # Resource-only directories are not part of the source package.
    parents = {parent.as_posix() for name, info in entries.items() if info["type"] != "directory"
               for parent in PurePosixPath(name).parents if parent.as_posix() != "."}
    entries = {name: info for name, info in entries.items() if info["type"] != "directory" or name in parents}
    return entries


def validate_name(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        raise ValueError(f"Unsafe public path: {name}")
    if path.name in FORBIDDEN_NAMES or any(name == p or name.startswith(p+"/") for p in FORBIDDEN_PREFIXES):
        raise ValueError(f"Training or legacy source, or excluded SDK, is outside the public boundary: {name}")
    if ("perceptive" in path.parts or path.name.startswith("perceptive_")
            or name == "deploy/utils/mujoco_sim/elevation.py"):
        raise ValueError(f"Removed terrain implementation path: {name}")


def validate_model_metadata(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if (key in PRIVATE_MODEL_KEYS or key.endswith("_derivation")
                    or key == "release_stage" and child == "internal-preview"):
                raise ValueError(f"Private model metadata field: {key}")
            validate_model_metadata(child)
    elif isinstance(value, list):
        for child in value:
            validate_model_metadata(child)
    elif isinstance(value, str):
        if (re.search(r"(?:^|[\s=])(?:[A-Za-z]:[\\/]|/(?:home|Users|tmp|private|data|mnt)/)", value)
                or any(token in value for token in ("/cpfs", "/mnt/nas", "gear_sonic.trl"))):
            raise ValueError("Private training source path in public model metadata")


def validate_contents(name, data):
    if Path(name).suffix in {".py", ".cpp", ".cc", ".h", ".hpp", ".cu", ".yaml", ".yml", ".json", ".xml", ".sh", ".txt"}:
        text = data.decode("utf-8", errors="replace")
        # Match implementation identifiers, not generic descriptions or vendor names.
        for pattern in (r"\bperceptive_(?:transport|elevation|elevation_receiver)\b",
                        r"\bs\d+_v\d+_decoder_perception_v\d+\b",
                        r"\b(?:ElevationMap" r"Receiver|Perceptive" r"Elevation|HeightMap" r"Publisher)\b",
                        r"\b(?:paired" r"_intent|terrain" r"_height_map|heightmap" r"_topic)\b"):
            if re.search(pattern, text):
                raise ValueError(f"Removed terrain implementation in {name}")
    if name.endswith(".py"):
        tree = ast.parse(data, filename=name)
        for node in ast.walk(tree):
            imports = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                       else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(module.split(".")[0] in {"gear_sonic", "gear_sonic_deploy"} for module in imports):
                raise ValueError(f"Legacy Python dependency in {name}")
    if name.startswith("policy/") and name.endswith(".json"):
        validate_model_metadata(json.loads(data))


def approved_entries(root=ROOT):
    manifest = json.loads((root/MANIFEST).read_text())
    if manifest.get("schema") != "anchor_public_files_v1":
        raise ValueError("Unsupported public file manifest")
    approved = manifest["entries"]
    resource_manifest = root/RESOURCES
    if resource_manifest.exists():
        for name in json.loads(resource_manifest.read_text())["entries"]:
            validate_name(name)
    actual = source_entries(root)
    extra, missing = set(actual)-set(approved), set(approved)-set(actual)
    if extra or missing:
        raise ValueError(f"Public file boundary changed; review the allowlist. Unexpected={sorted(extra)} Missing={sorted(missing)}")
    for name, info in approved.items():
        validate_name(name)
        if actual[name] != info:
            raise ValueError(f"Public path type or symlink changed: {name}")
        path = root/name
        if info["type"] == "symlink":
            target = path.resolve(strict=True)
            if not target.is_relative_to(root):
                raise ValueError(f"Public symlink escapes the package: {name}")
            if target.relative_to(root).as_posix() not in approved:
                raise ValueError(f"Public symlink target is not packaged: {name}")
        elif info["type"] == "file":
            validate_contents(name, path.read_bytes())
    for required in (MANIFEST, "config/pico_smpl_fk.json", "deploy/CMakeLists.txt", "deploy/utils/interpolation.py",
                     "scripts/record_pico.py", "scripts/sim2sim.py", "examples/lerobot_body_example.py"):
        if required not in approved:
            raise ValueError(f"Required public entry missing: {required}")
    return approved


def audit_git_tracking(root=ROOT):
    """A Git checkout must not ship runtime/private files omitted by source packaging."""
    if not (root / ".git").exists():
        return  # Source archives intentionally have no Git history.
    approved = json.loads((root / MANIFEST).read_text())["entries"]
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    extra = sorted(name for name in tracked if name and name not in approved)
    if extra:
        raise ValueError(f"Git tracks files outside the reviewed source package: {extra}")


def portable_header(member):
    """Keep execution permissions without publishing the packager's local identity."""
    member.uid = member.gid = member.mtime = 0
    member.uname = member.gname = ""
    member.mode = 0o755 if member.isdir() or member.mode & 0o111 else 0o644
    return member


def audit_archive(path, approved, inventory, include_track):
    expected = {"release/"+name for name in approved}
    if include_track:
        expected.add("release/validation/hprime.npz")
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("Archive membership differs from approved public files")
        for member in members:
            relative = member.name.removeprefix("release/")
            validate_name(relative)
            expected_type = approved[relative]["type"] if relative in approved else "file"
            actual_type = "directory" if member.isdir() else "symlink" if member.issym() else "file" if member.isfile() else "unsupported"
            if actual_type != expected_type:
                raise ValueError(f"Archive entry type changed: {relative}")
            if member.isdir():
                continue
            record = inventory[relative]
            if member.issym():
                if member.linkname != record["symlink"]:
                    raise ValueError(f"Archive symlink mismatch: {relative}")
            elif member.isfile():
                raw = archive.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                    raise ValueError(f"Archive bytes changed: {relative}")
                validate_contents(relative, raw)
            else:
                raise ValueError(f"Unexpected archive member type: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--check", action="store_true", help="Audit the current tree against the public allowlist")
    parser.add_argument("--validation-track", type=Path, help="Explicitly include one prepared H-prime track")
    args = parser.parse_args()
    approved = approved_entries()
    if args.check:
        print(f"PASS: deployment-only public boundary ({len(approved)} approved entries)")
        return
    if args.output is None:
        parser.error("output is required unless --check is used")
    output = args.output.resolve()
    if output.is_relative_to(ROOT) or output.exists():
        parser.error("Use a new output path outside release/")
    track = args.validation_track.resolve(strict=True) if args.validation_track else None
    output.parent.mkdir(parents=True, exist_ok=True)
    inventory = {}
    with output.open("xb") as raw_file, \
            gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0) as compressed, \
            tarfile.open(fileobj=compressed, mode="w", dereference=False) as archive:
        for name, info in sorted(approved.items()):
            path = ROOT/name
            if info["type"] == "symlink":
                inventory[name] = {"symlink": info["target"]}
            elif info["type"] == "file":
                raw = path.read_bytes()
                inventory[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            archive.add(path, arcname="release/"+name, recursive=False, filter=portable_header)
        if track:
            raw = track.read_bytes()
            archive.add(track, arcname="release/validation/hprime.npz", recursive=False, filter=portable_header)
            inventory["validation/hprime.npz"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    audit_archive(output, approved, inventory, track is not None)
    receipt = {"schema": "anchor_release_bundle_v2", "archive": output.name, "public_scope_audit": "passed",
               "allowlist_sha256": hashlib.sha256((ROOT/MANIFEST).read_bytes()).hexdigest(),
               "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "archive_bytes": output.stat().st_size,
               "includes_validation_track": track is not None, "files": inventory}
    output.with_suffix(output.suffix+".json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
