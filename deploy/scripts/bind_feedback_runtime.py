#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Bind portable or step-prefix feedback models without CUDA or DDS startup.

The original package is read-only. Legacy observation configs pass through.
Only the resolved config path is written to stdout for deploy.sh to capture.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import tempfile


PORTABLE = "anchor_feedback_portable_v1"
PREFIX = "anchor_feedback_prefix_v1"
TARGET_BOUND = "anchor_feedback_target_v1"
CONTRACT = "anchor_feedback_v1"
PUBLIC_METADATA = "anchor_model_metadata_v1"
VERSION = "12.8.3"
ENCODER_BACKENDS = ("tensorrt", "canonical")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_public_metadata(document: dict) -> None:
    """Require the published metadata lineage without weakening byte checks."""
    provenance = document.get("provenance", {})
    redacted = (provenance.get("transformation") == "metadata_only_redaction"
                and provenance.get("inference_artifacts_unchanged") is True)
    renamed = (provenance.get("transformation") == "public_interface_rename"
               and provenance.get("inference_artifacts_unchanged") is False
               and provenance.get("computation_graph_unchanged") is True
               and provenance.get("numeric_fixture_unchanged") is True
               and all(re.fullmatch(r"[0-9a-f]{64}", str(provenance.get(field, {}).get(role)))
                       for field in ("models_before_sha256", "models_after_sha256", "computation_graph_sha256")
                       for role in ("encoder", "decoder")))
    if (document.get("public_metadata_schema") != PUBLIC_METADATA
            or not (redacted or renamed)
            or re.fullmatch(r"[0-9a-f]{64}", str(provenance.get("original_file_sha256"))) is None):
        raise ValueError("Model metadata requires the public schema and original-file SHA256 provenance")
    if renamed and "models" in document:
        for role in ("encoder", "decoder"):
            if provenance["models_after_sha256"][role] != document["models"][role]["sha256"]:
                raise ValueError("Renamed model provenance SHA256 disagrees with model identity")
    private_fields = {"original_training_curriculum", "training_curriculum_enabled",
                      "CPU_observation_contract", "training_tokenizer", "critic_obs",
                      "class_name", "checkpoint_path", "config_path", "receipt_path"}

    def inspect(value):
        if isinstance(value, dict):
            if private_fields.intersection(value):
                raise ValueError("Public model metadata contains private implementation fields")
            for key, child in value.items():
                if key == "path" and isinstance(child, str) and Path(child).is_absolute():
                    raise ValueError("Public model metadata contains an absolute artifact path")
                inspect(child)
        elif isinstance(value, list):
            for child in value:
                inspect(child)
    inspect(document)


def scalar_fields(text: str) -> dict[str, str]:
    """Read only top-level scalar fields; preserve the rest of the YAML verbatim."""
    fields = {}
    for line in text.splitlines():
        match = re.match(r"^([A-Za-z_][A-Za-z_0-9]*):\s*(.*?)\s*$", line)
        if not match:
            continue
        name, value = match.groups()
        if name in fields:
            raise ValueError("Duplicate top-level observation field: " + name)
        if value.startswith('"'):
            original = value
            value, end = json.JSONDecoder().raw_decode(original)
            remainder = original[end:]
            if remainder.strip() and not remainder.lstrip().startswith("#"):
                raise ValueError("Invalid quoted observation field: " + name)
        elif value.startswith("'"):
            match = re.fullmatch(r"'((?:[^']|'')*)'\s*(?:#.*)?", value)
            if not match:
                raise ValueError("Invalid quoted observation field: " + name)
            value = match.group(1).replace("''", "'")
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        fields[name] = value
    return fields


def inspect_library(path: Path) -> dict[str, str]:
    """Check target ELF, host version APIs, actual loaded path and byte identity."""
    path = path.expanduser().resolve(strict=True)
    before = path.stat()
    if not path.is_file():
        raise ValueError("cuBLASLt is not a regular file: " + str(path))
    with path.open("rb") as stream:
        header = stream.read(64)
    machine = {"x86_64": 62, "aarch64": 183}.get(platform.machine())
    if (len(header) != 64 or header[:6] != b"\x7fELF\x02\x01" or machine is None
            or struct.unpack("<H", header[18:20])[0] != machine):
        raise ValueError("cuBLASLt ELF architecture does not match this host")
    library = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    version = library.cublasLtGetVersion
    version.restype, version.argtypes = ctypes.c_size_t, []
    properties = library.cublasLtGetProperty
    properties.restype, properties.argtypes = ctypes.c_int, [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    parts = []
    for index in range(3):
        value = ctypes.c_int()
        if properties(index, ctypes.byref(value)) != 0:
            raise ValueError("Cannot read cuBLASLt runtime version properties")
        parts.append(value.value)
    version_text = ".".join(map(str, parts))
    if version_text != VERSION or version() != 120803:
        raise ValueError("Feedback requires cuBLASLt 12.8.3; found " + version_text)

    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("symbol_address", ctypes.c_void_p)]

    dladdr = ctypes.CDLL(None).dladdr
    dladdr.restype, dladdr.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    info = DlInfo()
    if not dladdr(ctypes.cast(version, ctypes.c_void_p), ctypes.byref(info)) or not info.filename:
        raise ValueError("Cannot establish cuBLASLt loaded symbol provenance")
    actual = Path(os.fsdecode(info.filename)).resolve(strict=True)
    digest = sha256(path)
    after = path.stat()
    if actual != path or sha256(actual) != digest or (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("cuBLASLt loaded path or bytes changed during verification")
    return {"path": str(path), "sha256": digest, "version": version_text}


def library_candidates(environ: dict[str, str]):
    """Search bounded installation locations, without importing torch or nvidia."""
    directories = []
    for value in environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if value:
            directories.append(Path(value).expanduser())
    for value in sys.path:
        if value:
            directories.append(Path(value) / "nvidia/cublas/lib")
    for key in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        value = environ.get(key)
        if value:
            prefix = Path(value).expanduser()
            directories.append(prefix / "lib")
            directories.extend(sorted(prefix.glob("lib/python*/site-packages/nvidia/cublas/lib")))
    for key in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH", "TensorRT_ROOT"):
        value = environ.get(key)
        if value:
            prefix = Path(value).expanduser()
            directories.extend((prefix / "lib", prefix / "lib64"))
            directories.extend(sorted(prefix.glob("targets/*/lib")))
    for prefix in sorted(Path("/usr/local").glob("cuda*")):
        directories.extend((prefix / "lib64", prefix / "lib"))
        directories.extend(sorted(prefix.glob("targets/*/lib")))
    directories.extend((Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib/aarch64-linux-gnu")))

    # A sim venv can coexist with the model's math library in another installed
    # conda environment. Search only these conventional environments, not HOME.
    conda_roots = [Path.home() / "miniconda3", Path.home() / "anaconda3"]
    prefix = Path(sys.prefix)
    conda_roots.append(prefix.parent.parent if prefix.parent.name == "envs" else prefix)
    for conda in dict.fromkeys(conda_roots):
        directories.extend(sorted(conda.glob("envs/*/lib/python*/site-packages/nvidia/cublas/lib")))

    candidates = []
    for directory in dict.fromkeys(directories):
        candidates.extend(sorted(directory.glob("libcublasLt.so.12*")))
    try:
        result = subprocess.run(["ldconfig", "-p"], text=True, capture_output=True,
                                check=False, timeout=5, env=environ)
        for line in result.stdout.splitlines():
            if re.match(r"\s*libcublasLt\.so\.12\s", line) and "=>" in line:
                candidates.append(Path(line.split("=>", 1)[1].strip()))
    except (OSError, subprocess.TimeoutExpired):
        pass
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            yield resolved


def find_library(environ: dict[str, str]) -> dict[str, str]:
    override = environ.get("ANCHOR_CUBLASLT_LIBRARY")
    if override:
        # An explicit selection must never silently fall through to another ABI.
        return inspect_library(Path(override))
    rejected = []
    for candidate in library_candidates(environ):
        try:
            return inspect_library(candidate)
        except (OSError, ValueError, AttributeError) as error:
            rejected.append(str(candidate) + ": " + str(error))
    detail = "\n  ".join(rejected) if rejected else "No installed libcublasLt.so.12 candidate found"
    raise ValueError("Cannot bind feedback cuBLASLt 12.8.3 on this host:\n  " + detail
                     + "\nInstall the matching library; ANCHOR_CUBLASLT_LIBRARY can select its path.")


def package_file(config: Path, fields: dict[str, str], field: str) -> Path:
    value = fields.get(field, "")
    path = Path(value)
    if not value or path.is_absolute() or path.name != value:
        raise ValueError("Portable " + field + " must name a file in the package directory")
    return (config.parent / path).resolve(strict=True)


def inspect_prefix_config(config: Path, checkpoint: Path,
                          repo_root: Path | None = None) -> dict:
    """Validate one step against shared YAML and assets, without runtime binding.

    ``repo_root`` is the release root. Validate the selected prefix bytes before
    any launch side effects; descriptive artifact paths do not select files.
    """
    config = Path(config).resolve(strict=True)
    fields = scalar_fields(config.read_text(encoding="utf-8"))
    if fields.get("deployment_package") != PREFIX:
        raise ValueError("Step-prefix config requires deployment_package " + PREFIX)
    if fields.get("deployment_contract") != CONTRACT:
        raise ValueError("Step-prefix config requires deployment_contract " + CONTRACT)
    if "deployment_manifest" in fields:
        raise ValueError("Shared step-prefix YAML must not contain deployment_manifest")
    if checkpoint is None:
        raise ValueError("Step-prefix config requires a selected checkpoint prefix")
    checkpoint = Path(checkpoint).expanduser()
    checkpoint = checkpoint.parent.resolve(strict=True) / checkpoint.name
    if checkpoint.parent != config.parent:
        raise ValueError("Selected checkpoint prefix and shared YAML must be in the same directory")
    step_match = re.search(r"(?:^|_)step_([0-9]+)$", checkpoint.name)
    if checkpoint.is_dir() or step_match is None:
        raise ValueError("Selected checkpoint must be a step_<digits> model prefix")
    manifest = Path(str(checkpoint) + "_feedback_contract.json").resolve(strict=True)
    contract = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(contract, dict) or contract.get("deployment_contract") != CONTRACT:
        raise ValueError("Step-prefix feedback manifest contract mismatch")
    validate_public_metadata(contract)
    step = contract.get("global_step")
    if isinstance(step, bool) or not isinstance(step, int) or step != int(step_match.group(1)):
        raise ValueError("Step-prefix global_step does not match selected checkpoint prefix")
    declared_models = contract.get("models")
    if not isinstance(declared_models, dict):
        raise ValueError("Step-prefix manifest requires encoder and decoder model hashes")
    models, model_hashes = {}, {}
    for role in ("encoder", "decoder"):
        declared = declared_models.get(role)
        if (not isinstance(declared, dict) or not isinstance(declared.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", declared["sha256"]) is None):
            raise ValueError("Step-prefix manifest requires " + role + " SHA256")
        model = Path(str(checkpoint) + "_" + role + ".onnx").resolve(strict=True)
        digest = sha256(model)
        if digest != declared["sha256"]:
            raise ValueError("Step-prefix " + role + " ONNX SHA256 mismatch")
        models[role], model_hashes[role] = model, digest
    root = (Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]).resolve(strict=True)
    value = fields.get("reference_fk_model", "")
    relative = Path(value)
    if not value or relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "_assets":
        raise ValueError("Step-prefix reference_fk_model must be a release-relative _assets path")
    assets = (root / "_assets").resolve(strict=True)
    fk_model = (root / relative).resolve(strict=True)
    if not fk_model.is_relative_to(assets) or not fk_model.is_file():
        raise ValueError("Step-prefix reference FK model escapes the release _assets directory")
    if sha256(fk_model) != fields.get("reference_fk_model_sha256"):
        raise ValueError("Step-prefix reference FK model SHA256 mismatch")
    return dict(fields=fields, contract=contract, manifest=manifest, fk_model=fk_model,
                checkpoint=checkpoint, model_sha256=model_hashes, **models)


def bind_config(config: Path, output_dir: Path, environ: dict[str, str] | None = None,
                encoder_backend: str | None = None, checkpoint: Path | None = None,
                repo_root: Path | None = None) -> Path:
    if encoder_backend is not None and encoder_backend not in ENCODER_BACKENDS:
        raise ValueError("Feedback encoder backend must be tensorrt or canonical")
    source_bytes = config.read_bytes()
    text = source_bytes.decode("utf-8")
    fields = scalar_fields(text)
    if fields.get("deployment_contract", "") not in ("", CONTRACT):
        raise ValueError("Unsupported deployment contract: " + fields["deployment_contract"])
    package = fields.get("deployment_package")
    if package not in (PORTABLE, PREFIX):
        return config
    config = config.resolve(strict=True)
    if fields.get("deployment_contract") != CONTRACT:
        label = "Portable package" if package == PORTABLE else "Step-prefix config"
        raise ValueError(label + " requires deployment_contract " + CONTRACT)
    backend = encoder_backend if encoder_backend is not None else fields.get("feedback_encoder_backend", "canonical")
    if backend not in ENCODER_BACKENDS:
        raise ValueError("Feedback encoder backend must be tensorrt or canonical")
    if backend == "canonical":
        for field in ("feedback_encoder_cublaslt_library", "feedback_encoder_cublaslt_sha256"):
            if fields.get(field) != "auto":
                raise ValueError("Portable " + field + " must be auto")
        if fields.get("feedback_encoder_cublaslt_version") != VERSION:
            raise ValueError("Portable canonical encoder requires cuBLASLt version " + VERSION)
    prefix = None
    if package == PREFIX:
        inspected = inspect_prefix_config(config, checkpoint, repo_root)
        manifest, fk_model = inspected["manifest"], inspected["fk_model"]
        prefix, model_hashes = str(inspected["checkpoint"]), inspected["model_sha256"]
    else:
        manifest = package_file(config, fields, "deployment_manifest")
        fk_model = package_file(config, fields, "reference_fk_model")
        if sha256(fk_model) != fields.get("reference_fk_model_sha256"):
            raise ValueError("Portable reference FK model SHA256 mismatch")
        contract = json.loads(manifest.read_text())
        if contract.get("deployment_contract") != CONTRACT:
            raise ValueError("Portable feedback manifest contract mismatch")
        validate_public_metadata(contract)
        model_hashes = {}
        for role in ("encoder", "decoder"):
            digest = sha256(config.parent / (role + ".onnx"))
            if digest != contract["models"][role]["sha256"]:
                raise ValueError("Portable " + role + " ONNX SHA256 mismatch")
            model_hashes[role] = digest
    dependency = find_library(dict(os.environ) if environ is None else environ) if backend == "canonical" else None
    replacements = {
        "deployment_package": TARGET_BOUND,
        "deployment_manifest": str(manifest),
        "reference_fk_model": str(fk_model),
    }
    if dependency is not None:
        replacements.update(feedback_encoder_cublaslt_library=dependency["path"],
                            feedback_encoder_cublaslt_sha256=dependency["sha256"])
    for name, value in replacements.items():
        text, count = re.subn(r"^" + re.escape(name) + r":.*$",
                             lambda _: name + ": " + json.dumps(value), text, flags=re.MULTILINE)
        if count == 0 and package == PREFIX and name == "deployment_manifest":
            text = name + ": " + json.dumps(value) + "\n" + text
        elif count != 1:
            raise ValueError("Expected one portable field: " + name)
    if "feedback_encoder_backend" in fields:
        text = re.sub(r"^feedback_encoder_backend:.*$", "feedback_encoder_backend: " + backend,
                      text, flags=re.MULTILINE)
    else:
        text = "feedback_encoder_backend: " + backend + "\n" + text
    identity_fields = {"binding_schema": 2, "source": str(config), "encoder_backend": backend,
                       "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                       "manifest_sha256": sha256(manifest),
                       "fk_sha256": sha256(fk_model), "dependency": dependency}
    if package == PREFIX:
        identity_fields.update(binding_schema=3, checkpoint=prefix, model_sha256=model_hashes)
    identity = json.dumps(identity_fields, sort_keys=True)
    key = hashlib.sha256(identity.encode()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir.resolve() / ("feedback_" + key + ".yaml")
    content = "# Target-bound feedback config; source package is unchanged.\n" + text
    if output.is_symlink() or (output.exists() and not output.is_file()):
        raise ValueError("Refusing nonregular target config: " + str(output))
    if not output.exists() or output.read_text() != content:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                             prefix=".feedback_", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.chmod(0o644)
            temporary.replace(output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print("[Feedback runtime] encoder backend: " + backend, file=sys.stderr)
    if dependency is not None:
        print("[Feedback runtime] cuBLASLt " + dependency["version"] + ": " + dependency["path"], file=sys.stderr)
    print("[Feedback runtime] target config: " + str(output), file=sys.stderr)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder-backend", choices=ENCODER_BACKENDS,
                        help="Override the package YAML encoder backend; old YAMLs default to canonical.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Selected step prefix; required only for shared step-prefix YAMLs.")
    parser.add_argument("--repo-root", type=Path,
                        help="Release root containing shared _assets (default: inferred from this script).")
    args = parser.parse_args()
    try:
        print(bind_config(args.config, args.output_dir, encoder_backend=args.encoder_backend,
                          checkpoint=args.checkpoint, repo_root=args.repo_root))
        return 0
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print("[Feedback runtime] " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
