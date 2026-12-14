#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Validate the actual target's production feedback engines without robot control.

Call after the normal deploy build. The runner uses EncoderEngine/PolicyEngine,
not an independent TensorRT builder. It verifies both feedback modes with fixed
native tokens and end-to-end tokens, then repeats against unchanged cache files.
Only the Python standard library is needed on the target.
"""
from __future__ import annotations

import argparse
import array
import ast
from contextlib import contextmanager
import fcntl
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

from bind_feedback_runtime import (CONTRACT, PREFIX, PORTABLE, TARGET_BOUND, bind_config, scalar_fields, sha256,
                                   validate_public_metadata)

SCHEMA = "anchor_feedback_numeric_fixture_v1"
RECIPE_REVISION = 1
RECIPE = "strict_fp32_tf32_off_opt0_fk_178_outputs_action_only_r1"
DECODER_PREFIX = "policy_feedback_fp32_opt0_fk_178_outputs_action_only_r1_"
DIAGNOSTIC_SCHEMA = "anchor_feedback_diagnostics_v1"
DIAGNOSTIC_V4_RECIPE = "strict_fp32_tf32_off_opt0_fk_178_outputs_feedback_diagnostics_opt0_r1"
DIAGNOSTIC_V4_PREFIX = "policy_feedback_fp32_opt0_fk_178_outputs_feedback_diagnostics_opt0_r1_"
DIAGNOSTIC_RECIPE = "strict_fp32_tf32_off_fk_178_outputs_feedback_diagnostics_batch1_opt1_r1"
DIAGNOSTIC_PREFIX = "policy_feedback_fp32_fk_178_outputs_feedback_diagnostics_batch1_opt1_r1_"
DIAGNOSTIC_V6_RECIPE = "strict_fp32_tf32_off_fk_178_outputs_feedback_debug178_batch1_opt1_r1"
DIAGNOSTIC_V6_PREFIX = "policy_feedback_fp32_fk_178_outputs_feedback_debug178_batch1_opt1_r1_"
DIAGNOSTIC_V7_RECIPE = "strict_fp32_tf32_off_fk_178_outputs_feedback_copy178_batch1_opt1_r1"
DIAGNOSTIC_V7_PREFIX = "policy_feedback_fp32_fk_178_outputs_feedback_copy178_batch1_opt1_r1_"
COPY_BARRIER_POLICY = "copy178_fp32_linear_d2d_distinct_buffers_supplied_stream_v1"
DECODER_RECIPES = ("feedback_diagnostics_opt0_r1", "feedback_diagnostics_batch1_opt1_r1", "feedback_debug178_batch1_opt1_r1", "feedback_copy178_batch1_opt1_r1")
DEFAULT_DECODER_RECIPE = DECODER_RECIPES[1]
DIAGNOSTIC_OUTPUTS = {"feedback_reconstructed_near": 180,
                      "feedback_selected_near": 180, "feedback_error": 144}
GRAPH_PHASES = ("graph_off", "graph_requested", "fallback", "reinitialize_graph_off", "reinitialize_graph_requested")
GRAPH_ORDERS = ("forward", "reverse", "permuted")
ATOL = 1e-4
DIMENSIONS = {"encoder_input_dim": 327, "decoder_input_dim": 1319, "token_dim": 64, "action_dim": 29}
ARRAY_DIMS = {"encoder_input": 327, "native_token": 64, "decoder_reference_input": 1319,
              "decoder_reconstructed_input": 1319, "reference_native_action": 29,
              "reconstructed_native_action": 29}
BUILD_INPUTS = ("CMakeLists.txt", "src/CMakeLists.txt", "src/TRTInference/CMakeLists.txt",
                "src/g1/CMakeLists.txt", "src/g1/g1_deploy_onnx_ref/CMakeLists.txt",
                "src/g1/g1_deploy_onnx_ref/cmake/ROS2.cmake", "cmake/FindTensorRT.cmake",
                "cmake/Findonnxruntime.cmake", "build-production/CMakeCache.txt", "build-production/compile_commands.json")


def progress(message):
    print("[Feedback validation] " + message, file=sys.stderr, flush=True)


@contextmanager
def progress_stage(name, interval=10):
    """Keep slow hashing/builds visible even when the native worker is quiet."""
    started = time.monotonic()
    stopped = threading.Event()
    def heartbeat():
        while not stopped.wait(interval):
            progress(f"WAIT {name}: {time.monotonic()-started:.1f}s elapsed")
    progress("START " + name)
    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        yield
    except BaseException:
        progress(f"FAILED {name} after {time.monotonic()-started:.2f}s")
        raise
    else:
        progress(f"DONE {name} in {time.monotonic()-started:.2f}s")
    finally:
        stopped.set()
        worker.join()


def json_file(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object: " + str(path))
    return value


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".feedback_acceptance_", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def diagnostic_outputs(contract: dict) -> dict[str, int]:
    """The optional same-inference ABI is complete or absent; never partial."""
    if "feedback_diagnostics" not in contract:
        return {}
    marker = contract["feedback_diagnostics"]
    expected = dict(schema=DIAGNOSTIC_SCHEMA, dtype="float32", outputs=DIAGNOSTIC_OUTPUTS,
                    near_shape=[4, 45], near_order="frame_major", coordinate_frame="full_pelvis_body",
                    rotation="first_two_rows", error_shape=[4, 36],
                    error_fields=[dict(name="position_error", width=12),
                                  dict(name="orientation_error", width=24)], same_inference=True)
    if marker != expected:
        raise ValueError("Unsupported same-inference feedback diagnostic contract")
    return dict(DIAGNOSTIC_OUTPUTS)


def numeric_array_dims(diagnostics: bool = False) -> dict[str, int]:
    widths = dict(ARRAY_DIMS)
    if diagnostics:
        widths.update({mode + "_native_" + name: width for mode in ("reference", "reconstructed")
                       for name, width in DIAGNOSTIC_OUTPUTS.items()})
    return widths


def package_recipe(package: dict) -> str:
    return decoder_recipe(bool(diagnostic_outputs(package["contract"])), package.get("decoder_recipe"))[0]


def decoder_recipe(diagnostics: bool, selection: str | None = None) -> tuple[str, str, int, tuple[int, int, int]]:
    if selection is not None and selection not in DECODER_RECIPES:
        raise ValueError("Unsupported feedback decoder recipe")
    if not diagnostics:
        if selection is not None:
            raise ValueError("Explicit feedback decoder recipe requires a diagnostic feedback model; legacy models keep their original recipe")
        return RECIPE, DECODER_PREFIX, 0, (1, 8, 16)
    if selection == DECODER_RECIPES[0]:
        return DIAGNOSTIC_V4_RECIPE, DIAGNOSTIC_V4_PREFIX, 0, (1, 8, 16)
    if selection == DECODER_RECIPES[2]:
        return DIAGNOSTIC_V6_RECIPE, DIAGNOSTIC_V6_PREFIX, 1, (1, 1, 1)
    if selection == DECODER_RECIPES[3]:
        return DIAGNOSTIC_V7_RECIPE, DIAGNOSTIC_V7_PREFIX, 1, (1, 1, 1)
    return DIAGNOSTIC_RECIPE, DIAGNOSTIC_PREFIX, 1, (1, 1, 1)


def copy_barrier_implementation_sha() -> str:
    root = Path(__file__).resolve().parents[1] / "src/TRTInference"
    files = ("FeedbackCopyBarrierPlugin.cpp", "FeedbackCopyBarrierPlugin.h", "FeedbackCopyRouting.h")
    return hashlib.sha256((":".join(sha256(root / name) for name in files)
                           + ":" + COPY_BARRIER_POLICY).encode()).hexdigest()


def uses_cache_isolation(diagnostics: bool, selection: str | None) -> bool:
    return diagnostics and selection in DECODER_RECIPES[2:]


def select_decoder_recipe(package: dict | None, selection: str | None) -> None:
    diagnostics = package is not None and package.get("status") != "unverified_old_feedback" and bool(diagnostic_outputs(package["contract"]))
    from model_runtime_defaults import resolve_model_recipe
    resolved = resolve_model_recipe(diagnostics, selection,
        models=package.get("models") if package else None,
        contract=package.get("contract_path") if package else None)
    if package is not None and diagnostics:
        package["decoder_recipe"] = resolved


def npz_arrays(path: Path, widths: dict | None = None) -> dict[str, tuple[list[int], bytes]]:
    """Read only small C-contiguous little-endian float32 NPY arrays; no pickle."""
    result = {}
    widths = ARRAY_DIMS if widths is None else widths
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) != len(widths):
            raise ValueError("Numeric fixture must contain exactly its declared ABI arrays")
        for info in archive.infolist():
            key = info.filename.removesuffix(".npy")
            if key not in widths or info.filename != key + ".npy" or key in result:
                raise ValueError("Unexpected or duplicate numeric fixture member: " + info.filename)
            if info.file_size > 4 * 1024 * 1024:
                raise ValueError("Numeric fixture member exceeds the bounded ABI size")
            value = archive.read(info)
            if value[:6] != b"\x93NUMPY" or len(value) < 10:
                raise ValueError("Invalid NPY member: " + key)
            version = tuple(value[6:8])
            if version == (1, 0):
                offset, length = 10, struct.unpack_from("<H", value, 8)[0]
            elif version in ((2, 0), (3, 0)):
                offset, length = 12, struct.unpack_from("<I", value, 8)[0]
            else:
                raise ValueError("Unsupported NPY version")
            if length > 4096 or offset + length > len(value):
                raise ValueError("Invalid NPY header length")
            header = ast.literal_eval(value[offset:offset + length].decode("utf-8"))
            shape = list(header.get("shape", ()))
            if header.get("descr") != "<f4" or header.get("fortran_order") is not False:
                raise ValueError("Numeric fixture arrays must be C-contiguous little-endian float32")
            if len(shape) != 2 or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in shape):
                raise ValueError("Invalid numeric fixture shape")
            raw = value[offset + length:]
            if len(raw) != math.prod(shape) * 4:
                raise ValueError("Numeric fixture payload length differs from shape")
            floats(raw)  # Reject NaN/Inf before running any target API.
            result[key] = shape, raw
    return result


def floats(raw: bytes) -> array.array:
    if len(raw) % 4:
        raise ValueError("Float32 output byte count is invalid")
    values = array.array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Numeric input or output contains NaN/Inf")
    return values


def compare_actions(raw: bytes, expected: bytes, count: int) -> float:
    if len(raw) != count * 29 * 4 or len(raw) != len(expected):
        raise ValueError("Production action output shape differs from native golden")
    difference = max(abs(float(a) - float(b)) for a, b in zip(floats(raw), floats(expected)))
    if difference > ATOL:
        raise ValueError("Production action maximum absolute error %.9g exceeds %.9g (rtol=0)" % (difference, ATOL))
    return difference


def compare_diagnostics(raw: bytes, expected: bytes, count: int, width: int) -> float:
    if len(raw) != count * width * 4 or len(raw) != len(expected):
        raise ValueError("Production diagnostic output shape differs from native golden")
    difference = max(abs(float(a) - float(b)) for a, b in zip(floats(raw), floats(expected)))
    if difference > ATOL:
        raise ValueError("Production diagnostic maximum absolute error %.9g exceeds %.9g (rtol=0)" % (difference, ATOL))
    return difference


def load_package(config: Path, checkpoint: Path, repo_root: Path) -> dict | None:
    config = config.resolve(strict=True)
    fields = scalar_fields(config.read_text(encoding="utf-8"))
    if fields.get("deployment_contract", "") not in ("", CONTRACT):
        raise ValueError("Unsupported deployment contract: " + fields["deployment_contract"])
    if fields.get("deployment_contract") != CONTRACT:
        checkpoint = checkpoint.expanduser().absolute()
        contract = checkpoint / "feedback_contract.json" if checkpoint.is_dir() else Path(str(checkpoint) + "_feedback_contract.json")
        if contract.is_file():
            selected = json_file(contract)
            if selected.get("deployment_contract", "") not in ("", CONTRACT):
                raise ValueError("Unsupported deployment contract in selected model")
            sidecars = ([checkpoint / "numeric_fixture.npz", checkpoint / "numeric_manifest.json"] if checkpoint.is_dir()
                        else [Path(str(checkpoint) + "_numeric_fixture.npz"), Path(str(checkpoint) + "_numeric_manifest.json")])
            required = selected.get("numerical_acceptance", {}).get("target_engine_acceptance_required") is True
            if required or (selected.get("deployment_contract") == CONTRACT and any(path.exists() for path in sidecars)):
                raise ValueError("Selected model requires feedback numeric acceptance; its observation config is not a feedback config")
        return None  # The legacy 994-dimensional deployment path is unchanged.
    package_type = fields.get("deployment_package")
    if package_type not in (PREFIX, PORTABLE, TARGET_BOUND):
        raise ValueError("Feedback numerical acceptance requires a portable, prefix or target-bound config")
    checkpoint = checkpoint.expanduser().absolute()
    if package_type == PREFIX and checkpoint.is_dir():
        raise ValueError("Step-prefix package requires a checkpoint prefix, not a portable directory")
    if package_type == PORTABLE and not checkpoint.is_dir():
        raise ValueError("Portable package requires a model directory, not a checkpoint prefix")
    if checkpoint.is_dir():
        models = {role: checkpoint / (role + ".onnx") for role in ("encoder", "decoder")}
        contract_path = checkpoint / "feedback_contract.json"
        manifest_path = checkpoint / "numeric_manifest.json"
        fixture_path = checkpoint / "numeric_fixture.npz"
    else:
        models = {role: Path(str(checkpoint) + "_" + role + ".onnx") for role in ("encoder", "decoder")}
        contract_path = Path(str(checkpoint) + "_feedback_contract.json")
        manifest_path = Path(str(checkpoint) + "_numeric_manifest.json")
        fixture_path = Path(str(checkpoint) + "_numeric_fixture.npz")
    contract = json_file(contract_path)
    if contract.get("deployment_contract") != CONTRACT:
        raise ValueError("Feedback numerical contract mismatch")
    validate_public_metadata(contract)
    diagnostics = diagnostic_outputs(contract)
    marker = contract.get("numerical_acceptance", {})
    required = marker.get("target_engine_acceptance_required", False)
    if required is not False and required is not True:
        raise ValueError("Invalid target_engine_acceptance_required marker")
    if diagnostics and (required is not True or marker.get("schema") != SCHEMA):
        raise ValueError("Same-inference diagnostics require native numeric fixtures and target acceptance")
    if required and marker.get("schema") != SCHEMA:
        raise ValueError("Unsupported required numeric fixture schema")
    if not manifest_path.is_file() or not fixture_path.is_file():
        detail = ("Missing feedback numeric fixture/manifest for " + str(checkpoint)
                  + ". Restore the matching published numeric fixture and manifest. "
                  + "Run deploy/scripts/validate_feedback_engine.py --config <yaml> --checkpoint <step-prefix> "
                  + "on the idle target before control.")
        if required or manifest_path.exists() or fixture_path.exists():
            raise ValueError(detail)
        return {"status": "unverified_old_feedback", "message": detail,
                "config": config, "contract_path": contract_path, "required": False}
    manifest = json_file(manifest_path)
    if manifest.get("schema") != SCHEMA or manifest.get("passed") is not True:
        raise ValueError("Unsupported numeric fixture manifest schema")
    validate_public_metadata(manifest)
    if manifest.get("contract_sha256") != sha256(contract_path):
        raise ValueError("Numeric fixture contract SHA256 mismatch")
    if fields.get("deployment_manifest"):
        bound_manifest = Path(fields["deployment_manifest"])
        if not bound_manifest.is_absolute():
            bound_manifest = config.parent / bound_manifest
        if bound_manifest.resolve(strict=True) != contract_path.resolve(strict=True):
            raise ValueError("Runtime config selects another step's feedback contract")
    for key in ("checkpoint_sha256", "global_step"):
        if manifest.get(key) != contract.get(key) or manifest.get(key) is None:
            raise ValueError("Numeric fixture " + key + " differs from selected model contract")
    if (not re.fullmatch(r"[a-f0-9]{64}", str(manifest["checkpoint_sha256"]))
            or type(manifest["global_step"]) is not int or manifest["global_step"] < 0):
        raise ValueError("Numeric fixture checkpoint identity is invalid")
    for role, path in models.items():
        digest = sha256(path)
        if digest != contract["models"][role]["sha256"] or digest != manifest["models"][role]["sha256"]:
            raise ValueError("Numeric fixture " + role + " ONNX SHA256 mismatch")
    if manifest["fixture"]["sha256"] != sha256(fixture_path):
        raise ValueError("Numeric fixture NPZ SHA256 mismatch")
    requirements = manifest["requirements"]
    if any(requirements.get(key) != value for key, value in DIMENSIONS.items()):
        raise ValueError("Unsupported numeric fixture dimensions; this schema accepts 327/1319/64/29")
    samples = requirements.get("samples")
    if isinstance(samples, bool) or not isinstance(samples, int) or not 8 <= samples <= 128:
        raise ValueError("Numeric fixture requires 8..128 legal samples")
    gates = manifest.get("gates", {})
    if gates.get("token_bit_exact") is not True or gates.get("action_atol") != ATOL or gates.get("action_rtol") != 0:
        raise ValueError("Numeric fixture must require bit-exact tokens and action atol=1e-4, rtol=0")
    cpu = manifest.get("cpu_acceptance", {})
    if (cpu.get("passed") is not True or cpu.get("encoder_token_bit_exact") is not True
            or cpu.get("CPU_only") is not True or cpu.get("samples") != samples
            or cpu.get("inference_batch_size") != 1 or cpu.get("encoder_mismatched_elements") != 0
            or cpu.get("action_atol") != ATOL or cpu.get("action_rtol") != 0):
        raise ValueError("Require original-actor/PyTorch/ONNX CPU acceptance before target validation")
    for mode in ("reference", "reconstructed"):
        case = cpu.get("modes", {}).get(mode, {})
        if case.get("all_finite") is not True:
            raise ValueError("CPU acceptance must verify finite outputs in both feedback modes")
        for key in ("fixed_token_action_max_abs_difference", "end_to_end_action_max_abs_difference"):
            error = case.get(key)
            if isinstance(error, bool) or not isinstance(error, (float, int)) or not math.isfinite(error) or not 0 <= error <= ATOL:
                raise ValueError("CPU native/PyTorch/ONNX acceptance exceeds the strict action gate")
    for name, field, top in (("normalization.json", "normalization_sha256", "normalization_SHA256"),
                             ("proprio_fk.json", "proprio_fk_sha256", "FK_SHA256")):
        artifact = contract.get("artifacts", {}).get(name, {}).get("sha256")
        expected = contract.get(top, artifact)
        if (not re.fullmatch(r"[a-f0-9]{64}", str(expected)) or (artifact is not None and artifact != expected)
                or manifest.get("runtime_assets", {}).get(field) != expected):
            raise ValueError("Numeric fixture native artifact SHA256 mismatch: " + name)
    oracle = manifest.get("native_oracle", {})
    if (oracle.get("kind") != "public_native_methods_v1"
            or oracle.get("no_export_wrapper_used") is not True or oracle.get("state_unchanged") is not True
            or oracle.get("execution_flags_unchanged") is not True
            or not re.fullmatch(r"[a-f0-9]{64}", str(oracle.get("state_before_sha256")))
            or oracle.get("state_before_sha256") != oracle.get("state_after_sha256")):
        raise ValueError("Native oracle state must be unchanged during fixture generation")
    if any(not re.fullmatch(r"[a-f0-9]{64}", str(oracle.get("sources", {}).get(name, {}).get("sha256")))
           for name in ("actor", "fk", "sparse_math", "quantizer")):
        raise ValueError("Numeric fixture lacks original native source fingerprints")
    widths = numeric_array_dims(bool(diagnostics))
    if diagnostics:
        marker = manifest.get("feedback_diagnostics", {})
        expected_names = {mode: {name: mode + "_native_" + name for name in diagnostics}
                          for mode in ("reference", "reconstructed")}
        if (marker.get("schema") != DIAGNOSTIC_SCHEMA or marker.get("outputs") != diagnostics
                or marker.get("array_names") != expected_names or marker.get("atol") != ATOL
                or marker.get("rtol") != 0):
            raise ValueError("Diagnostic fixture requires the complete native same-inference ABI")
        if (oracle.get("diagnostics", {}).get("schema") != DIAGNOSTIC_SCHEMA
                or oracle.get("diagnostics", {}).get("no_export_wrapper_used") is not True
                or not re.fullmatch(r"[a-f0-9]{64}", str(oracle.get("sources", {}).get("objective", {}).get("sha256")))):
            raise ValueError("Diagnostic fixture lacks an original native objective oracle")
        if cpu.get("feedback_diagnostics") != marker:
            raise ValueError("CPU diagnostic acceptance contract differs from the native manifest")
        for mode in ("reference", "reconstructed"):
            cases = cpu.get("modes", {}).get(mode, {}).get("diagnostics", {})
            if set(cases) != set(diagnostics):
                raise ValueError("CPU acceptance lacks native diagnostic comparisons")
            for case in cases.values():
                if case.get("all_finite") is not True:
                    raise ValueError("CPU diagnostics must be finite in both modes")
                for key in ("fixed_token_max_abs_difference", "end_to_end_max_abs_difference"):
                    error = case.get(key)
                    if type(error) not in (int, float) or not math.isfinite(error) or not 0 <= error <= ATOL:
                        raise ValueError("CPU native diagnostic acceptance exceeds the strict gate")
    elif "feedback_diagnostics" in manifest:
        raise ValueError("Diagnostic fixture cannot be attached to an action-only contract")
    arrays = npz_arrays(fixture_path, widths)
    if set(manifest["fixture"]["arrays"]) != set(widths):
        raise ValueError("Numeric fixture manifest has unexpected or missing arrays")
    for key, width in widths.items():
        shape, raw = arrays[key]
        declared = manifest["fixture"]["arrays"][key]
        if shape != [samples, width] or declared.get("shape") != shape or declared.get("dtype") != "float32" or declared.get("raw_sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError("Numeric fixture array descriptor mismatch: " + key)
    token = arrays["native_token"][1]
    enc = arrays["encoder_input"][1]
    for mode, selector in (("reference", 1.0), ("reconstructed", 0.0)):
        raw = arrays["decoder_" + mode + "_input"][1]
        for row in range(samples):
            start = row * 1319 * 4
            if raw[start:start + 64 * 4] != token[row * 64 * 4:(row + 1) * 64 * 4]:
                raise ValueError("Decoder fixture must use the fixed native token")
            if raw[start + 64 * 4:start + 388 * 4] != enc[(row * 327 + 3) * 4:(row + 1) * 327 * 4]:
                raise ValueError("Decoder/encoder sparse input mismatch")
            if struct.unpack_from("<f", raw, start + 1318 * 4)[0] != selector:
                raise ValueError("Decoder error-source selector mismatch")
    ref, rec = arrays["decoder_reference_input"][1], arrays["decoder_reconstructed_input"][1]
    for row in range(samples):
        start = row * 1319 * 4
        if ref[start:start + 1318 * 4] != rec[start:start + 1318 * 4]:
            raise ValueError("Feedback mode fixtures must differ only in source selector")
    fk = Path(fields.get("reference_fk_model", ""))
    if not fk.is_absolute():
        fk = (config.parent if package_type == PORTABLE else repo_root) / fk
    fk = fk.resolve(strict=True)
    if sha256(fk) != fields.get("reference_fk_model_sha256"):
        raise ValueError("Actual target FK XML SHA256 differs from runtime config")
    expected_fk = manifest.get("runtime_assets", {}).get("reference_fk_model_sha256")
    if expected_fk is not None and expected_fk != sha256(fk):
        raise ValueError("Numeric fixture selected FK XML SHA256 mismatch")
    return dict(status="ready", config=config, fields=fields, models=models, contract=contract,
                contract_path=contract_path, manifest_path=manifest_path, fixture_path=fixture_path,
                manifest=manifest, samples=samples, arrays=arrays, fk=fk, required=required,
                diagnostics=diagnostics)


def control_processes(proc: Path = Path("/proc")) -> list[str]:
    """Never stop another job. A validation worker is stopped if control starts."""
    result = []
    if not proc.is_dir():
        return result
    for path in proc.iterdir():
        if not path.name.isdigit():
            continue
        names = set()
        try:
            names.add((path / "comm").read_text().strip())
        except (OSError, RuntimeError):
            pass
        try:
            names.add((path / "exe").resolve(strict=True).name)
        except (OSError, RuntimeError):
            pass
        try:
            # Inspect the running executable, not shell command text or model
            # paths in arbitrary arguments. A read-only `ssh ... pgrep ...`
            # command may mention a controller without running one.
            argv = (path / "cmdline").read_bytes().split(b"\0")
            if argv and argv[0]:
                names.add(Path(os.fsdecode(argv[0])).name)
        except (OSError, RuntimeError):
            pass
        controls = [name for name in names if "g1_deploy" in name or name.startswith("unitree_control")]
        if controls:
            result.append(path.name + ":" + sorted(controls)[0])
    return result


# Cold V5 TensorRT builds can exceed 30 minutes; keep the numerical gates intact.
def run_api(args: list[str], log: Path, timeout: int = 7200) -> None:
    active = control_processes()
    if active:
        raise ValueError("Offline acceptance requires no running controller: " + ", ".join(active))
    start = time.monotonic()
    with progress_stage(f"Production API {log.parent.name}; worker log: {log}"), log.open("w") as stream:
        process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                active = control_processes()
                if active:
                    raise ValueError("Controller appeared; stopped only this offline validation worker: " + ", ".join(active))
                if time.monotonic() - start > timeout:
                    raise ValueError("Offline feedback engine validation timed out")
                time.sleep(.05)
            if process.returncode != 0:
                raise ValueError("Production API numeric runner failed; see " + str(log))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def engine_identity(record: dict, model: Path, role: str, backend: str, diagnostics: bool = False,
                    selection: str | None = None) -> dict:
    path = Path(record["path"]).resolve(strict=True)
    if path.parent != model.resolve().parent:
        raise ValueError("Production engine cache is outside selected model directory")
    recipe, decoder_prefix, _, _ = decoder_recipe(diagnostics, selection)
    if role == "decoder" and path.name != decoder_prefix + model.stem + ".trt":
        raise ValueError("Feedback decoder is not using the 178-output v3 cache namespace")
    if role == "encoder":
        prefix = "encoder_feedback_tensorrt_fp32_tf32off_defaultopt_v1_" if backend == "tensorrt" else "encoder_feedback_canonical_mlp_fp32_opt0_v1_"
        if path.name != prefix + model.stem + ".trt":
            raise ValueError("Unexpected production feedback encoder cache namespace")
    with path.open("rb") as stream:
        header = stream.read(64)
        payload = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            payload.update(chunk)
    if len(header) != 64 or any(value not in b"0123456789abcdef" for value in header):
        raise ValueError("Actual engine has no production fingerprint header")
    actual = dict(path=str(path), sha256=sha256(path), payload_sha256=payload.hexdigest(), header=header.decode("ascii"))
    if any(actual[key] != record.get(key) for key in ("sha256", "payload_sha256", "header")):
        raise ValueError("Actual production engine differs from API provenance")
    if role == "decoder":
        descriptor = Path(str(path) + ".fk_inventory").resolve(strict=True)
        if descriptor.stat().st_size > 1024 * 1024:
            raise ValueError("FK inventory descriptor exceeds bounded size")
        lines = descriptor.read_text(encoding="utf-8").splitlines()
        if len(lines) < 3 or lines[:3] != [recipe, actual["header"], actual["sha256"]]:
            raise ValueError("FK inventory descriptor is not bound to the actual v3 engine bytes")
        actual["fk_inventory"] = dict(path=str(descriptor), sha256=sha256(descriptor))
        if "fk_inventory" in record and record["fk_inventory"] != actual["fk_inventory"]:
            raise ValueError("FK inventory descriptor changed after target numeric acceptance")
    return actual


def expected_header(model: Path, role: str, backend: str, metadata: dict, fields: dict,
                    diagnostics: bool = False, selection: str | None = None) -> str:
    """Reproduce the production cache recipe, including actual GPU/TRT identity."""
    digest = sha256(model)

    def mix(value):
        nonlocal digest
        digest = hashlib.sha256((digest + value).encode()).hexdigest()

    mix(metadata["GPU"]["name"])
    mix("0")  # Precision::FP32; legacy/FP16 keys are never accepted here.
    version = metadata["TensorRT_version"]
    if role == "decoder":
        mix(decoder_recipe(diagnostics, selection)[0] + version)
        if diagnostics and selection == DECODER_RECIPES[3]:
            mix(":copy178:" + copy_barrier_implementation_sha())
    elif backend == "tensorrt":
        mix("onnx_tensorrt_fp32_tf32off_default_opt_v1" + version)
    else:
        mix("strict_fp32_tf32_off_opt0_fk_reduce_barrier_v1")
        dependency = fields["feedback_encoder_cublaslt_library"] + "\n" + fields["feedback_encoder_cublaslt_sha256"]
        mix("full_mlp_cublaslt_fp32_v1" + dependency + fields["feedback_encoder_cublaslt_version"]
            + metadata["canonical_encoder_build_identity"] + version)
    return digest


def model_paths(checkpoint: Path) -> dict:
    checkpoint = checkpoint.expanduser().absolute()
    if checkpoint.is_dir():
        return {**{role: checkpoint / (role + ".onnx") for role in ("encoder", "decoder")},
                "contract": checkpoint / "feedback_contract.json"}
    return {**{role: Path(str(checkpoint) + "_" + role + ".onnx") for role in ("encoder", "decoder")},
            "contract": Path(str(checkpoint) + "_feedback_contract.json")}


def protobuf_fields(raw: bytes):
    """Read bounded protobuf fields needed for an independent ONNX node inventory."""
    offset = 0

    def varint():
        nonlocal offset
        value = 0
        for shift in range(0, 70, 7):
            if offset >= len(raw):
                raise ValueError("Truncated ONNX protobuf varint")
            byte = raw[offset]
            offset += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ValueError("Invalid ONNX protobuf varint")

    while offset < len(raw):
        tag = varint()
        number, wire = tag >> 3, tag & 7
        if number == 0:
            raise ValueError("Invalid ONNX protobuf field")
        if wire == 0:
            value = varint()
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = raw[offset:offset + size]
            offset += size
            if len(value) != size:
                raise ValueError("Truncated ONNX protobuf scalar")
        elif wire == 2:
            size = varint()
            if size > len(raw) - offset:
                raise ValueError("Truncated ONNX protobuf payload")
            value = raw[offset:offset + size]
            offset += size
        else:
            raise ValueError("Unsupported ONNX protobuf wire type")
        yield number, wire, value


def onnx_fk_boundaries(path: Path) -> dict:
    """Derive all original v2 FK boundaries from original ONNX bytes, without ONNX/Python dependencies."""
    if path.stat().st_size > 512 * 1024 * 1024:
        raise ValueError("ONNX exceeds the bounded feedback model size")
    graphs = [value for number, wire, value in protobuf_fields(path.read_bytes()) if number == 7 and wire == 2]
    if len(graphs) != 1:
        raise ValueError("Expected exactly one original ONNX graph")
    outputs, producers, all_outputs = set(), set(), set()
    for number, wire, raw in protobuf_fields(graphs[0]):
        if number != 1 or wire != 2:
            continue
        fields = list(protobuf_fields(raw))
        all_outputs.update(value.decode("utf-8") for number, wire, value in fields if number == 2 and wire == 2)
        names = [value.decode("utf-8") for number, wire, value in fields if number == 3 and wire == 2]
        ops = [value.decode("utf-8") for number, wire, value in fields if number == 4 and wire == 2]
        if ops != ["ReduceSum"] or len(names) != 1 or "/proprio_fk/" not in names[0]:
            continue
        inputs = [value.decode("utf-8") for number, wire, value in fields if number == 1 and wire == 2]
        result = [value.decode("utf-8") for number, wire, value in fields if number == 2 and wire == 2]
        if not inputs or len(result) != 1 or not inputs[0] or not result[0]:
            raise ValueError("Original FK reduction has an unexpected ABI")
        outputs.add(result[0])
        producers.add(inputs[0])
    extras = {"/proprio_fk/Add_4_output_0", "/proprio_fk/Unsqueeze_5_output_0", "/proprio_fk/Mul_6_output_0"}
    expected = outputs | producers | extras
    if len(outputs) != 88 or len(producers) != 88 or len(expected) != 178 or not expected <= all_outputs:
        raise ValueError("Original ONNX must preserve all 88 reductions and their producers: exactly 178 FK boundaries")
    return dict(reduction_output_names=sorted(outputs), producer_names=sorted(producers), extra_names=sorted(extras),
                boundary_names=sorted(expected))


def validate_boundaries(inventory: dict, decoder: Path, diagnostics: bool = False,
                        selection: str | None = None) -> dict:
    recipe, _, optimization_level, _ = decoder_recipe(diagnostics, selection)
    if (not isinstance(inventory, dict) or inventory.get("compile_recipe") != recipe
            or inventory.get("precision") != "FP32" or inventory.get("TF32") is not False
            or type(inventory.get("builder_optimization_level")) is not int or inventory.get("builder_optimization_level") != optimization_level):
        raise ValueError("Missing actual v3 decoder boundary inventory")
    expected = onnx_fk_boundaries(decoder)
    for key in ("reduction_output_names", "producer_names", "extra_names"):
        values = inventory.get(key)
        if not isinstance(values, list) or len(set(values)) != len(values) or sorted(values) != expected[key]:
            raise ValueError("Runtime FK boundary inventory differs from original ONNX: " + key)
    host_outputs = {"action", *DIAGNOSTIC_OUTPUTS} if diagnostics else {"action"}
    copied = inventory.get("host_copied_outputs")
    debug_boundaries = diagnostics and selection == DECODER_RECIPES[2]
    if (inventory.get("fk_boundary_count") != 178 or inventory.get("input_names") != ["obs_dict"]
            or not isinstance(copied, list) or len(copied) != len(host_outputs) or set(copied) != host_outputs
            or inventory.get("debug_tensor_count") != (178 if debug_boundaries else 0)):
        raise ValueError("Decoder must preserve 178 GPU FK boundaries and copy only declared host outputs")
    if debug_boundaries and (inventory.get("debug_tensor_names") != expected["boundary_names"]
                             or inventory.get("debug_emission_enabled") is not False):
        raise ValueError("V6 requires exactly the 178 original FK debug boundaries with runtime emission disabled")
    outputs = inventory.get("output_names")
    if (not isinstance(outputs, list) or len(outputs) != 178 + len(host_outputs)
            or len(set(outputs)) != len(outputs) or set(outputs) != set(expected["boundary_names"]) | host_outputs):
        raise ValueError("Decoder output set must be exactly its declared outputs plus all 178 original FK boundaries")
    tensors = inventory.get("boundary_tensors")
    if not isinstance(tensors, list) or len(tensors) != 178:
        raise ValueError("Missing allocated FK boundary tensors")
    seen, total = set(), 0
    for tensor in tensors:
        name, shape, size = tensor.get("name"), tensor.get("shape"), tensor.get("buffer_bytes")
        if name in seen or name not in expected["boundary_names"]:
            raise ValueError("Unknown or duplicate runtime FK boundary")
        seen.add(name)
        if (tensor.get("dtype") != "FLOAT" or tensor.get("address_bound") is not True
                or not isinstance(shape, list) or not shape or shape[0] != 1
                or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
                or type(size) is not int or size != math.prod(shape) * 4):
            raise ValueError("Runtime FK boundary type/shape/device allocation is invalid")
        total += size
    if inventory.get("total_boundary_bytes") != total or total != 10008:
        raise ValueError("Runtime FK boundary device byte count differs from allocated tensors")
    if diagnostics and selection == DECODER_RECIPES[3]:
        validate_copy_barriers(inventory.get("copy_barrier"), expected["boundary_names"])
    elif inventory.get("copy_barrier") is not None:
        raise ValueError("Copy barriers require the dedicated V7 recipe")
    return inventory


def validate_copy_barriers(value: dict, names: list[str]) -> dict:
    identity = dict(plugin_name="AnchorFeedbackExactD2DCopy", plugin_version="1",
                    plugin_namespace="anchor_feedback", policy=COPY_BARRIER_POLICY,
                    implementation_sha256=copy_barrier_implementation_sha(), count=178,
                    all_original_consumers_rerouted=True, remaining_original_consumers=0)
    if not isinstance(value, dict) or any(value.get(key) != wanted or type(value.get(key)) is not type(wanted)
                                         for key, wanted in identity.items()):
        raise ValueError("V7 copy barriers lack matching implementation identity or complete consumer routing")
    routes = value.get("routes")
    layer_count = value.get("original_layer_count")
    if (not isinstance(routes, list) or len(routes) != 178
            or type(layer_count) is not int or layer_count <= 0):
        raise ValueError("V7 requires exactly 178 independently described copy barriers")
    ordered_names = sorted(names)
    seen, raw_names, layer_names, consumer_slots = set(), set(), set(), set()
    for ordinal, route in enumerate(routes):
        boundary, raw, layer = (route.get(key) for key in ("boundary", "raw_tensor", "copy_layer"))
        if (boundary != ordered_names[ordinal] or boundary in seen
                or raw != f"__anchor_copy178_raw_{ordinal:04d}" or layer != f"anchor_copy178_{ordinal:04d}"
                or raw == boundary or raw in raw_names or layer in layer_names):
            raise ValueError("Unknown or duplicated V7 copy boundary")
        seen.add(boundary); raw_names.add(raw); layer_names.add(layer)
        consumers = route.get("original_consumers")
        if not isinstance(consumers, list) or not consumers:
            raise ValueError("A V7 copy barrier must lie on its original consumer paths")
        previous = (-1, -1)
        for consumer in consumers:
            index, slot, name = (consumer.get(key) for key in ("layer_index", "input_index", "layer_name"))
            if (type(index) is not int or not 0 <= index < layer_count or type(slot) is not int or slot < 0
                    or not isinstance(name, str) or (index, slot) in consumer_slots or (index, slot) <= previous):
                raise ValueError("Invalid or duplicated original V7 consumer slot")
            consumer_slots.add((index, slot))
            previous = (index, slot)
    return value


def onnx_decoder_static_batch_one(path: Path, width: int = 1319) -> bool:
    """Read the original input declaration so a legal static old cache remains legal."""
    graphs = [v for n, w, v in protobuf_fields(path.read_bytes()) if n == 7 and w == 2]
    if len(graphs) != 1:
        raise ValueError("Expected one original ONNX graph for actual profile verification")
    inputs = []
    for n, w, v in protobuf_fields(graphs[0]):
        if n != 11 or w != 2:
            continue
        fields = list(protobuf_fields(v))
        if [x for k, t, x in fields if k == 1 and t == 2] == [b"obs_dict"]:
            inputs.append(fields)
    if len(inputs) != 1:
        raise ValueError("Original decoder must declare one obs_dict input")
    def only(fields, number):
        values = [v for n, w, v in fields if n == number and w == 2]
        if len(values) != 1:
            raise ValueError("Original decoder input type/shape declaration is missing")
        return list(protobuf_fields(values[0]))
    tensor = only(only(inputs[0], 2), 1)
    if [v for n, w, v in tensor if n == 1 and w == 0] != [1]:
        raise ValueError("Original decoder profile input must be float32")
    dimensions = []
    for n, w, v in only(tensor, 2):
        if n == 1 and w == 2:
            fields = list(protobuf_fields(v))
            sizes = [x for k, t, x in fields if k == 1 and t == 0]
            symbols = [x for k, t, x in fields if k == 2 and t == 2]
            if len(sizes) + len(symbols) != 1:
                raise ValueError("Original decoder profile dimension is unresolved")
            dimensions.append(sizes[0] if sizes else None)
    if len(dimensions) != 2 or dimensions[1] != width or dimensions[0] not in (None, 1):
        raise ValueError("Original decoder input shape differs from feedback ABI")
    return dimensions[0] == 1


def validate_optimization_profiles(value: dict, diagnostics: bool = False,
                                   selection: str | None = None, decoder: Path | None = None) -> dict:
    """Check actual deserialized engine profiles, never a source expectation label."""
    if not isinstance(value, dict) or set(value) != {"encoder", "decoder"}:
        raise ValueError("Missing actual deserialized engine optimization profiles")
    batches = decoder_recipe(diagnostics, selection)[3]
    if decoder is not None and onnx_decoder_static_batch_one(decoder, 1319):
        batches = (1, 1, 1)
    for role, width, expected in (("encoder", 327, (1, 1, 1)), ("decoder", 1319, batches)):
        record = value[role]
        if (not isinstance(record, dict) or record.get("schema") != "anchor_actual_engine_optimization_profiles_v1"
                or type(record.get("profile_count")) is not int or record["profile_count"] != 1):
            raise ValueError("Invalid actual " + role + " optimization profile count")
        inputs = record.get("inputs")
        if not isinstance(inputs, list) or len(inputs) != 1 or inputs[0].get("name") != "obs_dict":
            raise ValueError("Actual " + role + " optimization profile input ABI differs")
        profiles = inputs[0].get("profiles")
        if (not isinstance(profiles, list) or len(profiles) != 1
                or type(profiles[0].get("index")) is not int or profiles[0]["index"] != 0):
            raise ValueError("Invalid actual " + role + " optimization profile index")
        for key, batch in zip(("min", "opt", "max"), expected):
            dims = profiles[0].get(key)
            if (dims != [batch, width] or not isinstance(dims, list)
                    or any(type(dim) is not int for dim in dims)):
                raise ValueError("Actual " + role + " optimization profile " + key + " differs from selected recipe")
    return value


def validate_recipe_switch(value: dict, package: dict, metadata: dict, fields: dict) -> dict:
    diagnostics = bool(diagnostic_outputs(package["contract"]))
    selected = package.get("decoder_recipe", DEFAULT_DECODER_RECIPE)
    if uses_cache_isolation(diagnostics, selected):
        v7 = selected == DECODER_RECIPES[3]
        isolation = value.get("v7_cache_isolation" if v7 else "v6_cache_isolation", {}) if isinstance(value, dict) else {}
        required = ["corrupt_header_rejected", "wrong_recipe_rejected", "rebuilt_v7" if v7 else "rebuilt_v6", "original_unchanged"]
        if v7:
            required.extend(("wrong_plugin_identity_rejected", "plugin_creator_mismatch_rejected"))
        if (not isinstance(value, dict) or value.get("performed") is not False
                or value.get("returned_original") is not True
                or not isinstance(isolation, dict)
                or any(isolation.get(key) is not True for key in required)):
            raise ValueError("Selected copy/debug recipe requires actual negative cache checks and isolated recovery")
        return value
    if not isinstance(value, dict) or value.get("returned_original") is not True or value.get("performed") is not diagnostics:
        raise ValueError("Missing decoder recipe-switch Graph lifecycle verification")
    if not diagnostics:
        return value
    peer_selection = DECODER_RECIPES[0] if selected == DECODER_RECIPES[1] else DECODER_RECIPES[1]
    if (value.get("peer_selection") != peer_selection
            or value.get("peer_native_numeric_acceptance_claimed") is not False
            or value.get("peer_graph_reset_verified") is not True):
        raise ValueError("Recipe-switch warmup cannot establish peer numeric acceptance")
    peer_engines = {}
    for role, model in package["models"].items():
        graph_state(value.get("peer_graph", {}).get(role), "requested")
        peer_engines[role] = engine_identity(value["peer_" + role], model, role, metadata["encoder_backend"], True, peer_selection)
        if peer_engines[role]["header"] != expected_header(model, role, metadata["encoder_backend"], metadata, fields, True, peer_selection):
            raise ValueError("Recipe-switch peer cache fingerprint differs")
    if (peer_engines["encoder"]["sha256"] != metadata["encoder"]["sha256"]
            or peer_engines["decoder"]["sha256"] == metadata["decoder"]["sha256"]):
        raise ValueError("Recipe switch must retain encoder and replace decoder engine/Graph")
    validate_boundaries(value.get("boundary_inventory"), package["models"]["decoder"], True, peer_selection)
    validate_optimization_profiles(value.get("optimization_profiles"), True, peer_selection, package["models"]["decoder"])
    return value


def graph_state(value: dict, expected: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Missing actual runtime Graph state")
    status, nodes, reason = value.get("status"), value.get("nodes"), value.get("reason")
    if type(nodes) is not int or nodes < 0 or not isinstance(reason, str):
        raise ValueError("Invalid actual runtime Graph state")
    if expected == "requested":
        valid = ((status == "ready" and nodes > 0 and not reason)
                 or (status == "fallback" and nodes == 0 and bool(reason)))
    elif expected == "ready":
        valid = status == "ready" and nodes > 0 and not reason
    else:
        valid = status == expected and nodes == 0 and (bool(reason) if expected == "fallback" else not reason)
    if not valid:
        raise ValueError("Graph state does not prove " + expected + " execution")
    return value


def require_ready_graph_phases(value: dict) -> None:
    phases = value.get("phases") if isinstance(value, dict) else None
    if not isinstance(phases, list) or [p.get("name") for p in phases] != list(GRAPH_PHASES):
        raise ValueError("V7 requires complete actual Graph phase evidence")
    for phase in phases:
        orders = phase.get("orders")
        if not isinstance(orders, list) or [o.get("name") for o in orders] != list(GRAPH_ORDERS):
            raise ValueError("V7 requires all varying-input Graph replay orders")
        expected = ("fallback" if phase["name"] == "fallback" else
                    "disabled" if phase["name"].endswith("graph_off") else "ready")
        for order in orders:
            for role in ("encoder", "decoder"):
                graph_state(order.get("graph", {}).get(role), expected)


def validate_graph_outputs(value: dict, directory: Path, arrays: dict, samples: int,
                           require_model_switch: bool = False, require_graph_ready: bool = False) -> dict:
    if not isinstance(value, dict) or value.get("reinitialize_reset_verified") is not True:
        raise ValueError("Missing Graph reinitialize lifecycle verification")
    if require_graph_ready:
        require_ready_graph_phases(value)
    phases = value.get("phases")
    if not isinstance(phases, list) or [phase.get("name") for phase in phases] != list(GRAPH_PHASES):
        raise ValueError("Require Graph off/on/fallback/reinitialize phases")
    stride = 3
    while math.gcd(stride, samples) != 1:
        stride += 1
    row_orders = {"forward": list(range(samples)), "reverse": list(reversed(range(samples))),
                  "permuted": [(index * stride + 1) % samples for index in range(samples)]}
    checked = []
    for phase in phases:
        orders = phase.get("orders")
        if not isinstance(orders, list) or [order.get("name") for order in orders] != list(GRAPH_ORDERS):
            raise ValueError("Require every varying-input replay order in each Graph phase")
        phase_checks = []
        for order in orders:
            name, rows = order["name"], order.get("rows")
            if rows != row_orders[name] or any(type(row) is not int for row in rows):
                raise ValueError("Graph replay rows differ from the independent fixture order")
            def reordered(key):
                width, raw = arrays[key][0][1] * 4, arrays[key][1]
                return b"".join(raw[row * width:(row + 1) * width] for row in rows)
            destination = directory / phase["name"] / name
            token = (destination / "token.bin").read_bytes()
            floats(token)
            if token != reordered("native_token"):
                raise ValueError("Graph replay encoder token is not bit-exact with native golden")
            errors = {mode: {kind: compare_actions((destination / (mode + "_" + kind + ".bin")).read_bytes(),
                                                   reordered(mode + "_native_action"), samples)
                             for kind in ("fixed", "end_to_end")}
                      for mode in ("reference", "reconstructed")}
            expected = ("fallback" if phase["name"] == "fallback" else
                        "disabled" if phase["name"].endswith("graph_off") else "requested")
            states = {role: graph_state(order.get("graph", {}).get(role), expected) for role in ("encoder", "decoder")}
            if require_graph_ready:
                widths = {"token": 64}
                for mode in ("reference", "reconstructed"):
                    for kind in ("fixed", "end_to_end"):
                        widths[mode + "_" + kind] = 29
                        if "reference_native_feedback_error" in arrays:
                            widths.update({mode + "_" + kind + "_" + output: width
                                           for output, width in DIAGNOSTIC_OUTPUTS.items()})
                for filename, width in widths.items():
                    ordinary = (directory / "graph_off/forward" / (filename + ".bin")).read_bytes()
                    baseline = b"".join(ordinary[row*width*4:(row+1)*width*4] for row in rows)
                    if (destination / (filename + ".bin")).read_bytes() != baseline:
                        raise ValueError("V7 ordinary/Graph/fallback/reinitialize bytes differ: " + filename)
            phase_checks.append(dict(name=name, rows=rows, graph=states, token_bit_exact=True,
                                     all_finite=True, action_max_abs_error=errors))
            if require_graph_ready:
                phase_checks[-1]["ordinary_graph_bit_exact"] = True
            if "reference_native_feedback_error" in arrays:
                phase_checks[-1]["diagnostic_max_abs_error"] = {
                    mode: {output: {kind: compare_diagnostics(
                        (destination / (mode + "_" + kind + "_" + output + ".bin")).read_bytes(),
                        reordered(mode + "_native_" + output), samples, width)
                        for kind in ("fixed", "end_to_end")}
                        for output, width in DIAGNOSTIC_OUTPUTS.items()}
                    for mode in ("reference", "reconstructed")}
        checked.append(dict(name=phase["name"], orders=phase_checks))
    switch = value.get("model_switch", {})
    if switch.get("returned_original") is not True or switch.get("performed") is not require_model_switch:
        raise ValueError("Model-switch lifecycle metadata differs from requested validation")
    if require_model_switch:
        for role in ("encoder", "decoder"):
            graph_state(switch.get("peer_graph", {}).get(role), "ready" if require_graph_ready else "requested")
            peer = switch.get("peer_" + role, {})
            if not re.fullmatch("[0-9a-f]{64}", str(peer.get("sha256"))):
                raise ValueError("Missing peer engine provenance during model switch")
        if switch.get("peer_native_numeric_acceptance_claimed") is not False:
            raise ValueError("Peer lifecycle warmup does not establish peer native numeric acceptance")
    return dict(passed=True, phases=checked, replay_orders=list(GRAPH_ORDERS), fallback_verified=True,
                graph_ready_required=require_graph_ready,
                reinitialize_verified=True, model_switch=switch,
                last_offline_graph=checked[-1]["orders"][-1]["graph"])


def receipt_matches_current(package: dict, receipt: dict, deploy_root: Path) -> bool:
    """Read-only freshness check. Offline Graph evidence never describes a live controller."""
    from model_runtime_defaults import identity_paths as default_identity_paths
    try:
        if (receipt.get("schema") != "anchor_feedback_target_engine_acceptance_v1" or receipt.get("passed") is not True
                or receipt.get("compile_recipe") != package_recipe(package) or receipt.get("recipe_revision") != RECIPE_REVISION
                or receipt.get("controller_started") is not False
                or receipt.get("checkpoint_sha256") != package["contract"]["checkpoint_sha256"]
                or receipt.get("global_step") != package["contract"]["global_step"]
                or receipt.get("gates") != dict(token_bit_exact=True, action_atol=ATOL, action_rtol=0, all_finite=True)
                or receipt.get("graph_acceptance", {}).get("passed") is not True
                or receipt.get("graph_acceptance", {}).get("fallback_verified") is not True
                or receipt.get("graph_acceptance", {}).get("reinitialize_verified") is not True
                or receipt.get("precision") != "float32" or receipt.get("tf32") is not False
                or receipt.get("fp16") is not False):
            return False
        identity = receipt["identity"]
        if ({relative for relative in BUILD_INPUTS if (deploy_root / relative).is_file()}
                != set(identity).intersection(BUILD_INPUTS)):
            return False
        for key, path in {"contract": package["contract_path"], "manifest": package["manifest_path"],
                          "fixture": package["fixture_path"], "FK_XML": package["fk"],
                          **{role + "_onnx": path for role, path in package["models"].items()},
                          **default_identity_paths()}.items():
            if sha256(path) != identity[key]["sha256"] or path.resolve() != Path(identity[key]["path"]).resolve():
                return False
        if sha256(package["config"]) != identity["source_config"]["sha256"]:
            return False
        for key, record in identity.items():
            if sha256(Path(record["path"])) != record["sha256"]:
                return False
            if (key in BUILD_INPUTS or key.startswith(("scripts/", "src/", "target/", "build-production/"))) and Path(record["path"]).resolve() != (deploy_root / key).resolve():
                return False
        # Generated target YAML is selected by receipt; verify its FK and runtime settings still match.
        bound_fields = scalar_fields(Path(identity["config"]["path"]).read_text())
        for key in ("feedback_encoder_backend", "reference_fk_model_sha256"):
            if package["fields"].get(key) is not None and package["fields"][key] != bound_fields.get(key):
                return False
        phases = receipt["phases"]
        if len(phases) != 2 or phases[-1].get("phase") != "cache_hit":
            return False
        for phase in phases:
            if phase.get("cache_header_recipe_verified") is not True or phase.get("graph_acceptance", {}).get("passed") is not True:
                return False
            for evidence in ("metadata", "archived_fk_inventory"):
                if sha256(Path(phase[evidence]["path"])) != phase[evidence]["sha256"]:
                    return False
            runtime = phase["runtime"]
            if sha256(Path(runtime["TensorRT_library"]["path"])) != runtime["TensorRT_library"]["sha256"]:
                return False
            for role, model in package["models"].items():
                diagnostics = bool(diagnostic_outputs(package["contract"]))
                actual = engine_identity(phase["engines"][role], model, role, runtime["encoder_backend"], diagnostics, package.get("decoder_recipe"))
                if actual["header"] != expected_header(model, role, runtime["encoder_backend"], runtime, bound_fields, diagnostics, package.get("decoder_recipe")):
                    return False
            metadata = json_file(Path(phase["metadata"]["path"]))
            profiles = validate_optimization_profiles(metadata.get("optimization_profiles"), diagnostics, package.get("decoder_recipe"), package["models"]["decoder"])
            if profiles != phase.get("optimization_profiles"):
                return False
            if validate_boundaries(metadata.get("boundary_inventory"), package["models"]["decoder"], diagnostics, package.get("decoder_recipe")) != phase.get("boundary_inventory"):
                return False
            switch = validate_recipe_switch(metadata.get("recipe_switch"), package, metadata, bound_fields)
            cache_isolation = uses_cache_isolation(diagnostics, package.get("decoder_recipe"))
            if (switch != phase.get("recipe_switch")
                    or receipt["graph_acceptance"].get("recipe_switch_verified") is not (diagnostics and not cache_isolation)
                    or receipt["graph_acceptance"].get("cache_isolation_verified", False) is not cache_isolation):
                return False
            if diagnostics and package.get("decoder_recipe") == DECODER_RECIPES[3]:
                if (receipt["graph_acceptance"].get("graph_ready_required") is not True
                        or phase["graph_acceptance"].get("graph_ready_required") is not True):
                    return False
                require_ready_graph_phases(metadata.get("graph_acceptance"))
                require_ready_graph_phases(phase.get("graph_acceptance"))
                if any(order.get("ordinary_graph_bit_exact") is not True
                       for p in phase["graph_acceptance"]["phases"] for order in p["orders"]):
                    return False
                for role in ("encoder", "decoder"):
                    graph_state(receipt["graph_acceptance"].get("last_offline_graph", {}).get(role), "ready")
            if diagnostic_outputs(package["contract"]):
                if phase.get("feedback_diagnostics_schema") != DIAGNOSTIC_SCHEMA:
                    return False
                for graph_phase in phase["graph_acceptance"]["phases"]:
                    for order in graph_phase["orders"]:
                        checks = order.get("diagnostic_max_abs_error", {})
                        if set(checks) != {"reference", "reconstructed"}:
                            return False
                        for mode in checks.values():
                            if set(mode) != set(DIAGNOSTIC_OUTPUTS):
                                return False
                            for item in mode.values():
                                if set(item) != {"fixed", "end_to_end"} or any(
                                        type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= ATOL
                                        for x in item.values()):
                                    return False
        if not all(phases[-1]["cache_hit_without_change"].values()) or phases[0]["engines"] != phases[1]["engines"]:
            return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def current_receipt_status(config: Path, checkpoint: Path, repo_root: Path, deploy_root: Path, output_dir: Path,
                           decoder_selection: str | None = None) -> dict:
    try:
        package = load_package(config, checkpoint, repo_root)
        select_decoder_recipe(package, decoder_selection)
        if package is None:
            return dict(status="not_required", message="Legacy model: feedback numeric acceptance is not required.", compile_recipe=None)
        if package["status"] == "unverified_old_feedback":
            return dict(status=package["status"], message="UNVERIFIED: retain the original v2 compatibility decoder; no v3 optimization or native numeric PASS is established. " + package["message"], compile_recipe=None,
                        runtime_compatibility_recipe="strict_fp32_tf32_off_opt0_fk_reduce_producer_barrier_v2")
        paths = sorted(output_dir.glob("feedback_numeric_*/acceptance.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        for path in paths:
            try:
                receipt = json_file(path)
            except (OSError, ValueError):
                continue
            if receipt_matches_current(package, receipt, deploy_root):
                return dict(status="passed", message="Current model and target engine bytes passed offline native-golden and Graph lifecycle acceptance.",
                            compile_recipe=package_recipe(package), receipt_path=str(path.resolve()), at=receipt["at"],
                            graph=receipt["graph_acceptance"], controller_started=False,
                            decoder_selection=package.get("decoder_recipe"),
                            optimization_profiles=receipt["phases"][-1]["optimization_profiles"],
                            builder_optimization_level=receipt["phases"][-1]["boundary_inventory"]["builder_optimization_level"],
                            engines=receipt["phases"][-1]["engines"],
                            live_graph_state="not_observed")
        return dict(status="needs_validation", message="No current receipt matches selected models, code, runtime, recipe, actual profiles and engine bytes.", compile_recipe=package_recipe(package),
                    decoder_selection=package.get("decoder_recipe"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError, struct.error, zipfile.BadZipFile) as error:
        return dict(status="needs_validation", message=str(error), compile_recipe=None)


@contextmanager
def validation_lock(deploy_root: Path):
    """One fixed lock for UI and CLI, independent of the receipt destination."""
    path = deploy_root / "build-production/feedback_engine_validation.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    # flock(2) permits an exclusive lock on a readable descriptor. This also
    # works when an earlier sudo-based deployment created the lock as root.
    descriptor = os.open(path, os.O_RDONLY | os.O_CREAT, 0o666)
    with os.fdopen(descriptor, "rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("BUSY: another offline feedback engine validation holds " + str(path)) from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def acceptance_identity_paths(package: dict, runner: Path, deploy_root: Path,
                              switch_checkpoint: Path | None) -> dict:
    from model_runtime_defaults import identity_paths as default_identity_paths
    fields = package["fields"]
    backend = fields.get("feedback_encoder_backend", "canonical")
    identity_paths = {"config": package["config"], "source_config": package.get("source_config", package["config"]), "contract": package["contract_path"],
                      "manifest": package["manifest_path"], "fixture": package["fixture_path"],
                      "FK_XML": package["fk"], "runner": runner,
                      **{role + "_onnx": path for role, path in package["models"].items()},
                      **default_identity_paths()}
    if backend == "canonical":
        dependency = Path(fields["feedback_encoder_cublaslt_library"]).resolve(strict=True)
        if sha256(dependency) != fields.get("feedback_encoder_cublaslt_sha256"):
            raise ValueError("Actual canonical encoder math library differs from the bound runtime config")
        identity_paths["canonical_encoder_cublaslt_library"] = dependency
    for relative in ("scripts/validate_feedback_engine.py", "scripts/initialize_machine_identity.py", "scripts/bind_feedback_runtime.py",
                     "src/feedback_numeric_acceptance.cpp", "src/TRTInference/InferenceEngine.cpp",
                     "src/TRTInference/InferenceEngine.h", "src/TRTInference/InferenceEngine.inl",
                     "src/TRTInference/FeedbackFKBoundaries.h", "src/TRTInference/FeedbackDecoderPolicy.h",
                     "src/TRTInference/CanonicalEncoderPolicy.cpp", "src/TRTInference/CanonicalEncoderPolicy.h",
                     "src/TRTInference/CanonicalMLPPlugin.cu", "src/g1/g1_deploy_onnx_ref/include/control_policy.hpp",
                     "src/g1/g1_deploy_onnx_ref/include/feedback_diagnostics.hpp",
                     "src/g1/g1_deploy_onnx_ref/include/feedback_model_contract.hpp",
                     "src/g1/g1_deploy_onnx_ref/include/runtime_version.hpp",
                     "src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp",
                     "src/g1/g1_deploy_onnx_ref/include/encoder.hpp", "target/release/anchor_g1_controller",
                     "build-production/src/TRTInference/libTRTInference.a", *BUILD_INPUTS):
        path = deploy_root / relative
        if path.is_file():
            identity_paths[relative] = path
    peer = None
    if switch_checkpoint is not None:
        peer = model_paths(switch_checkpoint)
        peer_contract = json_file(peer["contract"])
        if peer_contract.get("deployment_contract") != package["contract"]["deployment_contract"]:
            raise ValueError("Model-switch peer must use the same feedback input ABI")
        for role in ("encoder", "decoder"):
            if sha256(peer[role]) != peer_contract["models"][role]["sha256"]:
                raise ValueError("Model-switch peer ONNX differs from its contract")
        identity_paths.update({"switch_" + key: value for key, value in peer.items()})
    return identity_paths


MACHINE_IDENTITY_DIRECTORY = Path("/var/lib/anchor/machine-identity")


def host_id_hash() -> str:
    value = Path("/etc/machine-id").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{32}", value) or value == "0" * 32:
        raise ValueError("Cannot bind provisioned SN to this OS installation")
    return hashlib.sha256(value.encode()).hexdigest()


def check_identity_permissions(path: Path) -> None:
    # Root-owned, non-writable evidence must not be replaceable through its parents.
    for item in (path, *path.parents):
        info = item.lstat()
        if item.is_symlink() or info.st_uid != 0 or info.st_mode & 0o022:
            raise ValueError("Provisioned machine identity must be root-owned and not writable by other users")


def provisioned_machine_identity(mac: str) -> dict:
    mac_hash = hashlib.sha256(mac.encode()).hexdigest()
    path = MACHINE_IDENTITY_DIRECTORY / (mac_hash + ".json")
    check_identity_permissions(path)
    record = json_file(path)
    machine = record["machine"]
    if (record.get("schema") != "anchor_provisioned_machine_identity_v1"
            or record.get("host_id_sha256") != host_id_hash()
            or machine.get("mac_sha256") != mac_hash
            or not re.fullmatch(r"[0-9a-f]{64}", str(machine.get("serial_sha256")))
            or machine.get("serial_source") not in (
                "/sys/firmware/devicetree/base/serial-number", "/proc/device-tree/serial-number",
                "/sys/class/dmi/id/product_serial", "/sys/class/dmi/id/board_serial")):
        raise ValueError("Provisioned machine identity does not match this host/NIC")
    return machine


def machine_identity(interface: str, *, allow_provisioned: bool = True) -> dict:
    if interface == "auto":
        # Stable ordering does not depend on link-up state or the DDS loopback interface.
        candidates = sorted(p.name for p in Path("/sys/class/net").iterdir() if (p / "device").exists())
        if not candidates:
            raise ValueError("No physical NIC available for machine binding")
        interface = candidates[0]
    if not re.fullmatch(r"[A-Za-z0-9_.:-]+", interface) or interface in (".", "..", "lo"):
        raise ValueError("Machine binding requires a physical network interface")
    nic = Path("/sys/class/net") / interface
    if not (nic / "device").exists():
        raise ValueError("Machine binding requires a physical NIC")
    mac = (nic / "address").read_text().strip().lower()
    if (not re.fullmatch(r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}", mac)
            or mac == "00:00:00:00:00:00" or int(mac[:2], 16) & 1):
        raise ValueError("Cannot read a valid machine MAC")
    serial = ""
    serial_source = ""
    sources = (Path("/sys/firmware/devicetree/base/serial-number"),
               Path("/proc/device-tree/serial-number"),
               Path("/sys/class/dmi/id/product_serial"), Path("/sys/class/dmi/id/board_serial"))
    placeholders = {"", "none", "unknown", "default string", "to be filled by o.e.m.", "not specified", "0"}
    for path in sources:
        try:
            value = path.read_text().strip("\x00\r\n ")
        except OSError:
            continue
        if value.lower() not in placeholders:
            serial, serial_source = value, str(path)
            break
    if not serial:
        if allow_provisioned:
            try:
                return provisioned_machine_identity(mac)
            except (OSError, ValueError, TypeError, KeyError):
                pass
        raise ValueError("Machine serial number unavailable; initialize once with sudo /usr/bin/python3 "
                         "deploy/scripts/initialize_machine_identity.py --interface " + interface +
                         "; full validation required until initialized")
    # Store hashes, never raw hardware identifiers. No machine-id/software fallback.
    return dict(mac_sha256=hashlib.sha256(mac.encode()).hexdigest(),
                serial_sha256=hashlib.sha256(serial.encode()).hexdigest(), serial_source=serial_source)


def startup_identity(interface: str, runner: Path, deploy_root: Path) -> dict:
    machine = machine_identity(interface)
    result = subprocess.run([str(runner.resolve(strict=True)), "--runtime-identity"],
                            check=True, capture_output=True, text=True, timeout=30)
    runtime = json.loads(result.stdout)
    if (not isinstance(runtime, dict) or runtime.get("schema") != "anchor_feedback_runtime_identity_v1"
            or not re.fullmatch(r"[0-9a-f]{32}", str(runtime.get("GPU_uuid")))
            or not isinstance(runtime.get("libraries"), list) or not runtime["libraries"]):
        raise ValueError("Native runtime identity probe is incomplete")
    runtime["libraries"] = {str(Path(path).resolve(strict=True)): sha256(Path(path))
                            for path in runtime["libraries"]}
    controller = deploy_root / "target/release/anchor_g1_controller"
    versions = subprocess.run([str(controller), "--runtime-versions"], check=True,
                             capture_output=True, text=True, timeout=30)
    # Also resolve the controller's dependencies: its ORT/SDK loader differs from the runner.
    linked = subprocess.run(["ldd", str(controller)], check=True, capture_output=True, text=True, timeout=30)
    if "not found" in linked.stdout:
        raise ValueError("Controller has unresolved shared libraries")
    libraries = re.findall(r"(?:=>\s+|^\s*)(/\S+)\s+\(", linked.stdout, re.MULTILINE)
    if not libraries:
        raise ValueError("Cannot establish controller shared library identity")
    return dict(machine=machine, runtime=runtime, controller_versions=json.loads(versions.stdout),
                controller_libraries={str(Path(p).resolve(strict=True)): sha256(Path(p)) for p in libraries},
                kernel=list(os.uname())[2:5],
                loader_environment={key: os.environ.get(key, "") for key in
                                    ("LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT", "CUDA_VISIBLE_DEVICES",
                                     "CUDA_MODULE_LOADING", "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG")})


def validate(package: dict, runner: Path, output_dir: Path, deploy_root: Path,
             switch_checkpoint: Path | None = None, machine_interface: str | None = None) -> dict:
    with validation_lock(deploy_root):
        active = control_processes()
        if active:
            raise ValueError("Controller is running; offline acceptance refused: " + ", ".join(active))
        binding = None
        # Explicit offline validation runs in full; deployment launchers opt into reuse.
        if machine_interface is not None and switch_checkpoint is None:
            try:
                with progress_stage("Machine-bound acceptance identity"):
                    binding = startup_identity(machine_interface, runner, deploy_root)
            except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
                progress("Acceptance cache unavailable; running full validation: " + str(error))
        cache_path = None
        identity = None
        if binding is not None:
            expected_paths = acceptance_identity_paths(package, runner.resolve(strict=True), deploy_root, None)
            identity = {key: dict(path=str(path.resolve()), sha256=sha256(path))
                        for key, path in expected_paths.items()}
            selection = dict(binding=binding, identity=identity, compile_recipe=package_recipe(package))
            cache_key = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
            cache_path = output_dir / "startup_acceptance" / (cache_key + ".json")
            try:
                cached = json_file(cache_path)
                receipt_path = Path(cached["receipt"]["path"])
                receipt = json_file(receipt_path)
                source_package = dict(package, config=package.get("source_config", package["config"]))
                if (cached.get("schema") == "anchor_feedback_startup_acceptance_v2"
                        and cached.get("passed") is True and cached.get("selection") == selection
                        and sha256(receipt_path) == cached["receipt"]["sha256"]
                        and receipt["identity"] == identity
                        and receipt_matches_current(source_package, receipt, deploy_root)):
                    progress("CACHE HIT: machine, runtime, models, recipe and accepted engines unchanged; reusing " + str(cache_path))
                    return receipt
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
            progress("CACHE MISS: no matching machine-bound acceptance; running full validation")
        receipt = _validate_locked(package, runner, output_dir, deploy_root, switch_checkpoint)
        if binding is not None:
            # Never certify a different machine/runtime from the one that entered validation.
            if startup_identity(machine_interface, runner, deploy_root) != binding:
                raise ValueError("Machine/runtime changed during acceptance; controller launch refused")
            receipt_path = Path(receipt["run_directory"]) / "acceptance.json"
            if receipt.get("passed") is not True or receipt["identity"] != identity:
                raise ValueError("Acceptance did not certify the selected model/environment; cache not written")
            write_json(cache_path, dict(schema="anchor_feedback_startup_acceptance_v2", passed=True,
                                       selection=selection,
                                       receipt=dict(path=str(receipt_path.resolve()), sha256=sha256(receipt_path))))
            progress("CACHE SAVED: " + str(cache_path))
        return receipt


def _validate_locked(package: dict, runner: Path, output_dir: Path, deploy_root: Path,
                     switch_checkpoint: Path | None = None) -> dict:
    runner = runner.resolve(strict=True)
    fields, samples, arrays = package["fields"], package["samples"], package["arrays"]
    diagnostics = bool(diagnostic_outputs(package["contract"]))
    backend = fields.get("feedback_encoder_backend", "canonical")
    if backend not in ("tensorrt", "canonical"):
        raise ValueError("Unsupported target feedback encoder backend")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="feedback_numeric_", dir=output_dir))
    for key, (_, raw) in arrays.items():
        (run_dir / (key + ".bin")).write_bytes(raw)
    identity_paths = acceptance_identity_paths(package, runner, deploy_root, switch_checkpoint)
    peer = model_paths(switch_checkpoint) if switch_checkpoint is not None else None
    with progress_stage(f"Initial SHA256 verification ({len(identity_paths)} model/runtime/source files)"):
        before = {key: dict(path=str(path.resolve()), sha256=sha256(path)) for key, path in identity_paths.items()}
    phases = []
    for index, phase in enumerate(("build_or_existing_cache", "cache_hit")):
        phase_started = time.monotonic()
        progress(f"START phase {index+1}/2: {phase}")
        current = run_dir / phase
        current.mkdir()
        encoder_prefix = "encoder_feedback_tensorrt_fp32_tf32off_defaultopt_v1_" if backend == "tensorrt" else "encoder_feedback_canonical_mlp_fp32_opt0_v1_"
        decoder_prefix = decoder_recipe(diagnostics, package.get("decoder_recipe"))[1]
        expected = [package["models"]["encoder"].with_name(encoder_prefix + package["models"]["encoder"].stem + ".trt"),
                    package["models"]["decoder"].with_name(decoder_prefix + package["models"]["decoder"].stem + ".trt")]
        cache_before = {str(path.resolve()): sha256(path) for path in expected if path.is_file()}
        metadata_path = current / "production_API.json"
        args = [str(runner), str(package["models"]["encoder"]), str(package["models"]["decoder"]),
                str(run_dir), str(current), str(samples), backend,
                fields.get("feedback_encoder_cublaslt_library", ""), fields.get("feedback_encoder_cublaslt_sha256", ""),
                fields.get("feedback_encoder_cublaslt_version", ""), str(metadata_path)]
        if peer is not None:
            args.extend(str(peer[role]) for role in ("encoder", "decoder"))
        if diagnostics:
            args.extend(("--feedback-decoder-recipe", package.get("decoder_recipe", DEFAULT_DECODER_RECIPE)))
        run_api(args, current / "production_API.log")
        metadata = json_file(metadata_path)
        if (metadata.get("schema") != "anchor_feedback_production_api_numeric_v2"
                or metadata.get("controller_started") is not False or metadata.get("samples") != samples
                or metadata.get("encoder_backend") != backend):
            raise ValueError("Production API runner metadata mismatch")
        if diagnostics and metadata.get("feedback_diagnostics_schema") != DIAGNOSTIC_SCHEMA:
            raise ValueError("Production runner did not attest same-inference diagnostic reads")
        engines = {role: engine_identity(metadata[role], model, role, backend, diagnostics, package.get("decoder_recipe")) for role, model in package["models"].items()}
        for role, model in package["models"].items():
            if engines[role]["header"] != expected_header(model, role, backend, metadata, fields, diagnostics, package.get("decoder_recipe")):
                raise ValueError("Actual " + role + " cache header does not match the model/GPU/FP32/TensorRT/accepted compile recipe")
        boundary_inventory = validate_boundaries(metadata.get("boundary_inventory"), package["models"]["decoder"], diagnostics, package.get("decoder_recipe"))
        optimization_profiles = validate_optimization_profiles(metadata.get("optimization_profiles"), diagnostics, package.get("decoder_recipe"), package["models"]["decoder"])
        recipe_switch = validate_recipe_switch(metadata.get("recipe_switch"), package, metadata, fields)
        graph_acceptance = validate_graph_outputs(metadata.get("graph_acceptance"), current, arrays, samples,
                                                  require_model_switch=switch_checkpoint is not None,
                                                  require_graph_ready=diagnostics and package.get("decoder_recipe") == DECODER_RECIPES[3])
        descriptor_copy = current / "decoder.fk_inventory"
        descriptor_copy.write_bytes(Path(engines["decoder"]["fk_inventory"]["path"]).read_bytes())
        if sha256(descriptor_copy) != engines["decoder"]["fk_inventory"]["sha256"]:
            raise ValueError("FK inventory descriptor changed while archiving acceptance evidence")
        actual_token = (current / "token.bin").read_bytes()
        floats(actual_token)
        if actual_token != arrays["native_token"][1]:
            raise ValueError("Production encoder token is not bit-exact with native golden")
        checks = {}
        for mode in ("reference", "reconstructed"):
            checks[mode] = {kind: compare_actions((current / (mode + "_" + kind + ".bin")).read_bytes(),
                                                   arrays[mode + "_native_action"][1], samples)
                            for kind in ("fixed", "end_to_end")}
        hits = {role: cache_before.get(engine["path"]) == engine["sha256"] for role, engine in engines.items()}
        if index == 1 and (not all(hits.values()) or engines != phases[0]["engines"]):
            raise ValueError("Second production API pass must hit the exact validated caches without rebuilding")
        trt_library = Path(metadata["TensorRT_library"]).resolve(strict=True)
        runtime = {key: metadata[key] for key in ("TensorRT_version", "TensorRT_runtime_version_integer", "GPU", "encoder_backend", "canonical_encoder_build_identity")}
        runtime["TensorRT_library"] = dict(path=str(trt_library), sha256=sha256(trt_library))
        if index == 1 and runtime != phases[0]["runtime"]:
            raise ValueError("GPU/TensorRT runtime identity changed between build and cache-hit validation")
        phases.append(dict(phase=phase, engines=engines, cache_hit_without_change=hits,
                           cache_header_recipe_verified=True,
                           new_or_rebuilt={role: not hit for role, hit in hits.items()},
                           token_bit_exact=True, all_finite=True, action_max_abs_error=checks,
                           runtime=runtime, boundary_inventory=boundary_inventory, optimization_profiles=optimization_profiles,
                           recipe_switch=recipe_switch, graph_acceptance=graph_acceptance,
                           archived_fk_inventory=dict(path=str(descriptor_copy), sha256=sha256(descriptor_copy)),
                           metadata=dict(path=str(metadata_path), sha256=sha256(metadata_path))))
        if diagnostics:
            phases[-1]["feedback_diagnostics_schema"] = DIAGNOSTIC_SCHEMA
        progress(f"DONE phase {index+1}/2: {phase} in {time.monotonic()-phase_started:.2f}s; "
                 f"encoder cache hit={hits['encoder']}, decoder cache hit={hits['decoder']}")
    with progress_stage("Final SHA256 verification: files unchanged during validation"):
        after = {key: dict(path=str(path.resolve()), sha256=sha256(path)) for key, path in identity_paths.items()}
    if before != after:
        raise ValueError("Model, fixture, config or deployed code changed during target numeric validation")
    receipt = dict(schema="anchor_feedback_target_engine_acceptance_v1", passed=True, recipe_revision=RECIPE_REVISION,
                   at=datetime.now(timezone.utc).isoformat(), global_step=package["contract"]["global_step"],
                   checkpoint_sha256=package["contract"]["checkpoint_sha256"], identity=before,
                   compile_recipe=package_recipe(package), precision="float32", tf32=False, fp16=False,
                   gates=dict(token_bit_exact=True, action_atol=ATOL, action_rtol=0, all_finite=True),
                   phases=phases, controller_started=False, run_directory=str(run_dir),
                   graph_acceptance=dict(passed=True, replay_orders=list(GRAPH_ORDERS),
                       fallback_verified=True, reinitialize_verified=True,
                       graph_ready_required=diagnostics and package.get("decoder_recipe") == DECODER_RECIPES[3],
                       recipe_switch_verified=diagnostics and not uses_cache_isolation(diagnostics, package.get("decoder_recipe")),
                       cache_isolation_verified=uses_cache_isolation(diagnostics, package.get("decoder_recipe")),
                       model_switch_verified=switch_checkpoint is not None,
                       last_offline_graph=phases[-1]["graph_acceptance"]["last_offline_graph"],
                       live_controller_graph_state="not_running"),
                   cold_build_verified=any(any(phase["new_or_rebuilt"].values()) for phase in phases))
    write_json(run_dir / "acceptance.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--runner", type=Path, help="Normal build output (default target/release/feedback_numeric_acceptance)")
    parser.add_argument("--output-dir", type=Path, help="Local target receipts (default build-production/feedback_numeric_acceptance)")
    parser.add_argument("--encoder-backend", choices=("tensorrt", "canonical"),
                        help="Override only a source portable/prefix YAML; target-bound YAML keeps its recorded backend")
    parser.add_argument("--feedback-decoder-recipe", choices=DECODER_RECIPES,
                        help="Default: hash-bound model profile, otherwise V5; each recipe requires its own matching acceptance")
    parser.add_argument("--reuse-acceptance-interface", help="Reuse acceptance bound to machine serial and physical NIC MAC; use auto to select a physical NIC. Missing identity runs full validation")
    parser.add_argument("--status-only", action="store_true", help="Read current matching receipt status as JSON; no CUDA or build")
    parser.add_argument("--switch-checkpoint", type=Path, help="Also initialize a different peer model and return before native-golden recapture verification")
    parser.add_argument("--inspect-only", action="store_true", help="Verify package/golden identity only; no CUDA or build")
    args = parser.parse_args()
    deploy = Path(__file__).resolve().parents[1]
    try:
        if args.status_only:
            print(json.dumps(current_receipt_status(args.config, args.checkpoint, args.repo_root, deploy,
                             args.output_dir or deploy / "build-production/feedback_numeric_acceptance", args.feedback_decoder_recipe), allow_nan=False))
            return 0
        with progress_stage("Package, ONNX, FK and native fixture verification"):
            package = load_package(args.config, args.checkpoint, args.repo_root)
        select_decoder_recipe(package, args.feedback_decoder_recipe)
        if package is None:
            progress("Legacy 994D policy selected; feedback numeric acceptance is not applicable (not a numeric PASS)")
            return 0
        if package["status"] == "unverified_old_feedback":
            print("[Feedback numerical acceptance] UNVERIFIED older feedback package; this is not a numeric PASS. "
                  + package["message"], file=sys.stderr)
            return 0
        if args.inspect_only:
            print("[Feedback numerical acceptance] Package and native golden identity verified; target engine still requires offline inference.", file=sys.stderr)
            return 0
        if package["fields"].get("deployment_package") in (PREFIX, PORTABLE):
            with progress_stage("Runtime configuration binding and bound package verification"):
                bound = bind_config(package["config"], deploy / "build-production/runtime_configs", encoder_backend=args.encoder_backend,
                                    checkpoint=args.checkpoint, repo_root=args.repo_root)
                package = load_package(bound, args.checkpoint, args.repo_root)
            select_decoder_recipe(package, args.feedback_decoder_recipe)
        elif args.encoder_backend is not None and args.encoder_backend != package["fields"].get("feedback_encoder_backend", "canonical"):
            raise ValueError("Use the source portable/prefix YAML to change the encoder backend; target-bound config is immutable")
        package["source_config"] = args.config.resolve(strict=True)
        with progress_stage("Target engine acceptance: native numerics, Graph lifecycle and cache replay"):
            receipt = validate(package, args.runner or deploy / "target/release/feedback_numeric_acceptance",
                               args.output_dir or deploy / "build-production/feedback_numeric_acceptance", deploy, args.switch_checkpoint, args.reuse_acceptance_interface)
        print("[Feedback numerical acceptance] PASS: production " + receipt["compile_recipe"] + ", 178 FK boundaries, both modes, Graph replay/fallback/reinitialize, unchanged cache hit. Receipt: "
              + receipt["run_directory"] + "/acceptance.json", file=sys.stderr)
        return 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError,
            RuntimeError, struct.error, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        print("[Feedback numerical acceptance] FAILED; controller launch refused: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
