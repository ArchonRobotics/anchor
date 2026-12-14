#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Compare the selected feedback graphs and C++ adapter with original native fixtures."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/scripts"))
from bind_feedback_runtime import bind_config, sha256
from select_policy import resolve_policy
from offline_decoder_recipe import add_recipe_argument, resolve_recipe, recipe_arguments, validate_recipe_metadata
from model_runtime_defaults import GRAPH_REQUIRED_RECIPE, identity_paths as default_identity_paths, contract_path
from validate_feedback_engine import ATOL, load_package, write_json


def validate_required_graph(value, expected=None):
    """A requested Graph run cannot accept fallback, missing, or empty graphs."""
    if not isinstance(value, dict) or value.get("required") is not True:
        raise ValueError("Missing required CUDA Graph evidence")
    for role in ("encoder", "decoder"):
        state = value.get(role, {})
        if (not isinstance(state, dict) or state.get("status") != "ready"
                or type(state.get("nodes")) is not int or state["nodes"] <= 0
                or state.get("reason") != ""):
            raise ValueError(f"Required CUDA Graph {role} is not ready")
    if expected is not None and value != expected:
        raise ValueError("CUDA Graph state changed during required replay")
    return value


def validate_graph_completion(value, startup, rows):
    if (not isinstance(value, dict) or value.get("schema") != "anchor_offline_graph_completion_v1"
            or value.get("passed") is not True):
        raise ValueError("Missing CUDA Graph completion receipt")
    validate_required_graph(value.get("cuda_graph"), startup)
    counts = value.get("replay_counts", {})
    if (type(rows) is not int or rows <= 0 or not isinstance(counts, dict)
            or set(counts) != {"encoder", "decoder"}
            or any(type(counts[k]) is not int or counts[k] != rows for k in counts)):
        raise ValueError("CUDA Graph replay counts differ from completed rows")
    return value


def checked_array(value, shape, label):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label}: expected finite float32 {shape}, got {array.shape}")
    return np.ascontiguousarray(array)


def check_exact(actual, expected, label):
    actual = checked_array(actual, expected.shape, label)
    if actual.tobytes() != expected.tobytes():
        raise ValueError(f"{label}: not bit-exact with native fixture")


def check_close(actual, expected, label):
    actual = checked_array(actual, expected.shape, label)
    error = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    if error > ATOL:
        raise ValueError(f"{label}: maximum absolute error {error:.9g} exceeds {ATOL} (rtol=0)")
    return error


def session(path, input_width, output_widths):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    result = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if result.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Python numeric verification requires CPUExecutionProvider only")
    inputs, outputs = result.get_inputs(), result.get_outputs()
    if (len(inputs) != 1 or inputs[0].name != "obs_dict" or inputs[0].type != "tensor(float)"
            or len(inputs[0].shape) != 2 or inputs[0].shape[1] != input_width):
        raise ValueError("Unexpected ONNX input ABI")
    if (len(outputs) != len(output_widths) or {item.name for item in outputs} != set(output_widths)
            or any(item.type != "tensor(float)" or len(item.shape) != 2
                   or item.shape[1] != output_widths[item.name] for item in outputs)):
        raise ValueError("Unexpected ONNX output ABI")
    return result


def python_checks(package, arrays):
    if ort.__version__ != "1.23.2":
        raise ValueError(f"Python ONNX Runtime must be 1.23.2, got {ort.__version__}")
    encoder = session(package["models"]["encoder"], 327, {"encoded_tokens": 64})
    widths = {"action": 29, **package["diagnostics"]}
    decoder = session(package["models"]["decoder"], 1319, widths)
    names = list(widths)
    # Batch size one reproduces the original acceptance and the deployed control tick.
    tokens = np.concatenate([encoder.run(["encoded_tokens"], {"obs_dict": row[None]})[0]
                             for row in arrays["encoder_input"]])
    check_exact(tokens, arrays["native_token"], "Python encoder token")
    checks = {}
    for mode in ("reference", "reconstructed"):
        checks[mode] = {}
        for kind in ("fixed", "end_to_end"):
            inputs = arrays[f"decoder_{mode}_input"].copy()
            if kind == "end_to_end":
                inputs[:, :64] = tokens
            outputs = [decoder.run(names, {"obs_dict": row[None]}) for row in inputs]
            checks[mode][kind] = {
                name: check_close(np.concatenate([row[index] for row in outputs]),
                                  arrays[f"{mode}_native_{name}"], f"Python {mode}/{kind}/{name}")
                for index, name in enumerate(names)
            }
    return {"passed": True, "onnxruntime": ort.__version__, "providers": encoder.get_providers(),
            "inference_batch_size": 1, "token_bit_exact": True, "max_abs_error": checks}


def cpp_checks(package, arrays, backend, decoder_selection=None, require_cuda_graph=False):
    if require_cuda_graph and backend != "tensorrt":
        raise ValueError("--require-cuda-graph requires --backend tensorrt")
    decoder_selection = resolve_recipe(backend, bool(package["diagnostics"]), decoder_selection)
    require_cuda_graph = require_cuda_graph or decoder_selection == GRAPH_REQUIRED_RECIPE
    binary = ROOT / ("deploy/target/release/anchor_offline_policy"
                     + ("_trt" if backend == "tensorrt" else ""))
    identity = {"path": str(binary), "sha256": sha256(binary)}
    checks, engine, graph_completions = {}, None, {}
    widths = {"action": 29, **package["diagnostics"]}
    for mode in ("reference", "reconstructed"):
        checks[mode] = {}
        for kind in ("fixed", "end_to_end"):
            requests = [json.dumps({"encoder_input": arrays["encoder_input"][i].tolist(),
                                    "decoder_input": arrays[f"decoder_{mode}_input"][i].tolist(),
                                    "use_encoded_token": kind == "end_to_end"}, allow_nan=False)
                        for i in range(package["samples"])]
            command = [str(binary), "--numeric", str(package["models"]["encoder"]),
                       str(package["models"]["decoder"]), str(package["fk"]),
                       str(package["config"]), "global", mode] + recipe_arguments(decoder_selection)
            if require_cuda_graph:
                command.append("--require-cuda-graph")
            result = subprocess.run(command, input="\n".join(requests) + "\n", text=True,
                                    capture_output=True, timeout=1200, cwd=ROOT)
            if result.returncode:
                raise RuntimeError(f"C++ {mode}/{kind} failed: {result.stderr[-4000:]}")
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            if len(rows) != package["samples"] + 1 + int(require_cuda_graph):
                raise ValueError("C++ numeric response must have one metadata row and every fixture row")
            metadata, rows = rows[0], rows[1:]
            if require_cuda_graph:
                validate_required_graph(metadata.get("cuda_graph"))
                completion, rows = rows[-1], rows[:-1]
                graph_completions[f"{mode}/{kind}"] = validate_graph_completion(
                    completion, metadata["cuda_graph"], package["samples"])
            if metadata.get("onnxruntime") != "1.16.3":
                raise ValueError("C++ ONNX Runtime must be 1.16.3")
            expected_backend = "tensorrt" if backend == "tensorrt" else "onnxruntime_cpu"
            if metadata.get("backend") != expected_backend:
                raise ValueError("C++ backend identity mismatch")
            if (metadata.get("schema") != "anchor_offline_policy_v1"
                    or metadata.get("deployment_contract") != "anchor_feedback_v1"
                    or metadata.get("decoder_width") != 1319
                    or metadata.get("feedback_diagnostics") is not True
                    or metadata.get("error_source") != mode):
                raise ValueError("C++ feedback runtime contract mismatch")
            validate_recipe_metadata(metadata, decoder_selection)
            if engine is None:
                engine = metadata
            elif {key: value for key, value in metadata.items() if key != "error_source"} != {
                    key: value for key, value in engine.items() if key != "error_source"}:
                raise ValueError("C++ runtime identity changed between numeric cases")
            checks[mode][kind] = {}
            for i, row in enumerate(rows):
                if require_cuda_graph:
                    validate_required_graph(row.get("cuda_graph"), metadata["cuda_graph"])
                if type(row.get("tick")) is not int or row["tick"] != i:
                    raise ValueError("C++ numeric tick order mismatch")
                check_exact(row["token"], arrays["native_token"][i], f"C++ {mode}/{kind}/{i}/token")
                check_exact(row["encoder_input"], arrays["encoder_input"][i], "C++ encoder input echo")
                expected_input = arrays[f"decoder_{mode}_input"][i].copy()
                if kind == "end_to_end":
                    expected_input[:64] = checked_array(row["token"], (64,), "C++ token")
                check_exact(row["decoder_input"], expected_input, "C++ decoder input echo")
            for name in widths:
                checks[mode][kind][name] = check_close(
                    [row[name] for row in rows], arrays[f"{mode}_native_{name}"],
                    f"C++ {mode}/{kind}/{name}")
    if identity["sha256"] != sha256(binary):
        raise ValueError("C++ binary changed during native verification")
    return {"passed": True, "binary": identity, "engine": engine, "token_bit_exact": True,
            "max_abs_error": checks, "production_controller_started": False,
            "production_graph_cache_acceptance": False,
            "cuda_graph_required": require_cuda_graph, "graph_completions": graph_completions}


def load_model_manifest(checkpoint, contract):
    directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
    path = directory / "model_manifest.json"
    manifest = json.loads(path.read_text())
    if (manifest["architecture"] != "feedback" or manifest["step"] != contract["global_step"]
            or manifest["checkpoint_sha256"] != contract["checkpoint_sha256"]
            or manifest.get("step_unit") != contract.get("step_unit")):
        raise ValueError("Model manifest identity differs from the selected feedback contract")
    if manifest["model"] == "anchor_1_release_v0":
        release = ROOT / "policy/anchor_1_release_v0/feedback_contract.json"
        profiles = json.loads(default_identity_paths()["model_runtime_defaults"].read_text())["profiles"]
        expected = next(profile["sha256"]["feedback_contract.json"] for profile in profiles
                        if profile["model"] == manifest["model"])
        if sha256(release) != expected:
            raise ValueError("Release contract fingerprint mismatch")
        identity = json.loads(release.read_text())
        if any(contract.get(key) != identity[key] for key in ("global_step", "step_unit", "checkpoint_sha256")):
            raise ValueError("Selected checkpoint differs from the release identity")
    for name, record in manifest["files"].items():
        artifact = (directory / name).resolve(strict=True)
        if (not artifact.is_relative_to(directory.resolve()) or sha256(artifact) != record["sha256"]
                or artifact.stat().st_size != record["bytes"]):
            raise ValueError("Model manifest artifact fingerprint mismatch: " + name)
    return path, manifest


def run(backend="cpu", checkpoint=None, feedback_decoder_recipe=None, require_cuda_graph=False) -> dict:
    """Return a complete acceptance result; raise on any identity or numeric mismatch."""
    if require_cuda_graph and backend != "tensorrt":
        raise ValueError("--require-cuda-graph requires --backend tensorrt")
    if backend not in ("cpu", "tensorrt"):
        raise ValueError("backend must be cpu or tensorrt")
    if backend == "cpu":
        resolve_recipe(backend, True, feedback_decoder_recipe)
    selected = resolve_policy(checkpoint, architecture="feedback", repo_root=ROOT)
    prefix, source_config = selected["checkpoint"], selected["config"]
    config = bind_config(source_config, ROOT / "build/native_runtime_configs", encoder_backend="tensorrt",
                         checkpoint=prefix, repo_root=ROOT)
    package = load_package(config, prefix, ROOT)
    if (not package or package.get("status") != "ready" or package.get("v3")
            or package["samples"] != 16 or not package["diagnostics"]):
        raise ValueError("Feedback verification requires the complete original 16-sample diagnostic native fixture")
    decoder_selection = resolve_recipe(backend, bool(package["diagnostics"]), feedback_decoder_recipe,
        models=package["models"], contract=package["contract_path"])
    require_cuda_graph = require_cuda_graph or decoder_selection == GRAPH_REQUIRED_RECIPE
    model_manifest_path, model_manifest = load_model_manifest(prefix, package["contract"])
    paths = {"source_config": source_config, "bound_config": config, "script": Path(__file__),
             "model_manifest": model_manifest_path,
             "contract": package["contract_path"], "manifest": package["manifest_path"],
             "fixture": package["fixture_path"], "FK_XML": package["fk"], **package["models"],
             **default_identity_paths()}
    before = {key: {"path": str(path.resolve()), "sha256": sha256(path)} for key, path in paths.items()}
    arrays = {key: np.frombuffer(raw, dtype="<f4").reshape(shape)
              for key, (shape, raw) in package["arrays"].items()}
    python_result = python_checks(package, arrays)
    cpp_result = cpp_checks(package, arrays, backend, decoder_selection, require_cuda_graph)
    if before != {key: {"path": str(path.resolve()), "sha256": sha256(path)} for key, path in paths.items()}:
        raise ValueError("Model, fixture, config or checker changed during native verification")
    return {"schema": "anchor_release_native_numeric_v1", "passed": True,
            "at": datetime.now(timezone.utc).isoformat(), "identity": before,
            "model": model_manifest["model"],
            "checkpoint_sha256": package["contract"]["checkpoint_sha256"],
            "global_step": package["contract"]["global_step"], "step_unit": package["contract"].get("step_unit"),
            "decoder_recipe": decoder_selection, "cuda_graph_required": require_cuda_graph,
            "samples": package["samples"], "sources": ["reference", "reconstructed"],
            "gates": {"token_bit_exact": True, "action_atol": ATOL, "diagnostic_atol": ATOL,
                      "rtol": 0, "all_finite": True}, "python": python_result, "cpp": cpp_result,
            "public_metadata_schema": package["contract"]["public_metadata_schema"],
            "native_fixture_parity": True,
            "scope": "Exact original native fixture comparison; optional required Graph replay is recorded separately. Excludes robot control, cache and fault-lifecycle acceptance."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "tensorrt"), default="cpu")
    add_recipe_argument(parser)
    parser.add_argument("--require-cuda-graph", action="store_true",
                        help="Require both TensorRT engines to stay Graph ready for every replay")
    parser.add_argument("--checkpoint", type=Path,
                        help="Portable model directory or checkpoint prefix; default: policy/anchor_1_release_v0")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/native_cpu.json")
    args = parser.parse_args()
    try:
        report = run(args.backend, args.checkpoint, args.feedback_decoder_recipe, args.require_cuda_graph)
    except Exception as error:
        report = {"schema": "anchor_release_native_numeric_v1", "passed": False,
                  "error": f"{type(error).__name__}: {error}"}
    write_json(args.output, report)
    print("PASS" if report["passed"] else "FAIL", args.output)
    if not report["passed"]:
        print(report["error"], file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
