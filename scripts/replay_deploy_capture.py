#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Capture baseline reconstructed inference over ZMQ, then replay without control."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import struct
import time

if __package__:
    from . import compare_deploy_inference as compare
else:
    import compare_deploy_inference as compare

SCHEMA = "anchor_recorded_reconstructed_inference_v1"
DIAGNOSTIC_SCHEMA = "anchor_feedback_diagnostics_v1"
WIDTHS = {"decoder_input": 1319, "raw_action": 29, "clipped_action": 29, "q_target": 29,
          "reconstructed_near": 180, "selected_near": 180, "error": 144}


def floats(values, width):
    if (not isinstance(values, list) or len(values) != width
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
        raise ValueError(f"Expected finite vector[{width}]")
    raw = struct.pack("<" + str(width) + "f", *values)
    result = list(struct.unpack("<" + str(width) + "f", raw))
    if not all(math.isfinite(x) for x in result):
        raise ValueError("Value overflows float32")
    return result


def scalar(packet, key, integer=False):
    value = packet[key]
    if (not isinstance(value, list) or len(value) != 1 or type(value[0]) not in (int, float)
            or not math.isfinite(value[0])):
        raise ValueError("Invalid " + key)
    value = value[0]
    if integer and (value != int(value) or not 0 <= value < 2**53):
        raise ValueError("Invalid integer " + key)
    return int(value) if integer else value


def context(args):
    root = args.root.expanduser().resolve(strict=True)
    legacy = args.framework == "legacy"
    if legacy and (not args.baseline_deploy or not args.checkpoint or not args.config):
        raise ValueError("Baseline requires --baseline-deploy, --checkpoint and --config")
    deploy = args.baseline_deploy.expanduser().resolve(strict=True) if legacy else root/"deploy"
    checkpoint = (args.checkpoint or root / "policy/anchor_1_release_v0").expanduser().resolve()
    directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
    config = (args.config or directory / "observation_config.yaml").expanduser().resolve()
    return compare.inspect(deploy, root, config, checkpoint, args.framework)


def check_config(config, selected):
    required = {"deployment_contract": selected.get("package", {}).get("contract", {}).get("deployment_contract", "anchor_feedback_v1"), "error_source": "reconstructed",
                "feedback_encoder_backend": "tensorrt", "is_using_encoder": True,
                "feedback_diagnostics_available": True, "feedback_diagnostics_schema_version": 1,
                "feedback_diagnostics_schema": selected.get("package", {}).get("contract", {}).get("feedback_diagnostics", {}).get("schema", DIAGNOSTIC_SCHEMA), "control_frequency": 50,
                "feedback_encoder_onnx_sha256": selected["signature"]["encoder"],
                "feedback_decoder_onnx_sha256": selected["signature"]["decoder"],
                "reference_fk_model_sha256": selected["signature"]["FK_XML"],
                "feedback_contract_sha256": selected["identity"]["contract"]["sha256"]}
    for key, value in required.items():
        if config.get(key) != value or (type(value) is bool and config.get(key) is not value):
            raise ValueError("Live controller identity/mode mismatch: " + key)
    if not isinstance(config.get("feedback_deployment_session_id"), str) or not config["feedback_deployment_session_id"]:
        raise ValueError("Missing deployment session")
    if not re.fullmatch("[0-9a-f]{64}", str(config.get("feedback_observation_config_sha256"))):
        raise ValueError("Missing observation config fingerprint")
    expected_recipe = selected["validator"].package_recipe(selected["package"])
    if config.get("feedback_decoder_compile_recipe") != expected_recipe:
        raise ValueError("Live decoder recipe differs from this framework's default")


def sample(packet, config):
    if scalar(packet, "feedback_schema_version", True) != 1 or scalar(packet, "feedback_diagnostics_valid", True) != 1:
        return None
    if packet.get("feedback_deployment_session_id") != config["feedback_deployment_session_id"]:
        raise ValueError("Controller session changed")
    index = scalar(packet, "feedback_state_index", True)
    if type(packet.get("index")) is not int or index != packet["index"]:
        raise ValueError("State and decoder refer to different ticks")
    if scalar(packet, "feedback_error_source", True) != 0:
        raise ValueError("Capture requires reconstructed feedback")
    row = {key: floats(packet["feedback_" + key], width) for key, width in WIDTHS.items()}
    if row["decoder_input"][-1] != 0 or floats(packet["token_state"], 64) != row["decoder_input"][:64]:
        raise ValueError("Token/source does not match the same decoder input")
    completed = scalar(packet, "feedback_inference_time_s")
    if completed < 0:
        raise ValueError("Invalid producer completion timestamp")
    row.update(control_tick=scalar(packet, "feedback_control_tick", True), state_index=index,
               inference_time_s=completed, received_monotonic_ns=time.monotonic_ns())
    return row


def record(args, output, report):
    # Import only for capture; offline replay needs just the Python standard library.
    import msgpack
    import zmq
    selected = context(args)
    report.update(source_signature=selected["signature"], original_files=selected["identity"],
                  encoder_input_origin="derived [mode0,0,0] + decoder_input[64:388]; validated only by legacy replay token equality",
                  inference_time_semantics="producer completion timestamp, not inference latency")
    config = previous = None
    count, rejected, gaps = 0, Counter(), []
    started = time.monotonic()
    with zmq.Context() as transport, transport.socket(zmq.SUB) as socket, (output / "samples.jsonl").open("x") as stream:
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVHWM, 10000)
        socket.setsockopt(zmq.MAXMSGSIZE, 2_000_000)
        for topic in (b"robot_config", b"g1_debug"):
            socket.setsockopt(zmq.SUBSCRIBE, topic)
        socket.connect(f"tcp://{args.host}:{args.port}")
        print("SUB only: waiting for matching reconstructed controller; no control messages sent", flush=True)
        while count < args.samples:
            if time.monotonic() - started > args.timeout:
                raise TimeoutError(f"Captured {count}/{args.samples}; check --publish-sparse-diagnostics and port 5557")
            if not socket.poll(100):
                continue
            raw = socket.recv()
            topic = next((t for t in (b"robot_config", b"g1_debug") if raw.startswith(t)), None)
            if topic is None:
                raise ValueError("Unknown topic")
            packet = msgpack.unpackb(raw[len(topic):], raw=False, strict_map_key=True)
            if not isinstance(packet, dict):
                raise ValueError("Expected a map")
            if topic == b"robot_config":
                check_config(packet, selected)
                if config is not None and packet != config:
                    raise ValueError("Controller configuration changed")
                config = packet
                report["robot_config"] = config
                continue
            if config is None:
                rejected["before_config"] += 1
                continue
            row = sample(packet, config)
            if row is None:
                rejected["producer_invalid"] += 1
                continue
            if previous is not None:
                delta = row["control_tick"] - previous["control_tick"]
                if delta <= 0:
                    rejected["duplicate_or_reordered"] += 1
                    continue
                if row["state_index"] <= previous["state_index"] or row["inference_time_s"] <= previous["inference_time_s"]:
                    raise ValueError("Producer index/time did not advance")
                if delta != 1:
                    gaps.append({"after_row": count - 1, "missing_ticks": delta - 1})
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            previous = row
            count += 1
            report["samples"] = count
            if count == 1 or count % 32 == 0:
                print(f"Saved {count}/{args.samples} same-tick samples", flush=True)
    compare.unchanged(selected)
    report.update(capture_complete=True, samples_sha256=compare.sha(output / "samples.jsonl"),
                  rejected=dict(rejected), tick_gaps=gaps,
                  status="captured_not_inference_verified")
    print("CAPTURED (not PASS): " + str(output / "capture.json"))


def load_capture(directory):
    path = directory / "capture.json"
    report = json.loads(path.read_text())
    if report.get("schema") != SCHEMA or report.get("capture_complete") is not True:
        raise ValueError("Capture incomplete; do not use partial rows as a baseline")
    samples = directory / "samples.jsonl"
    if compare.sha(samples) != report["samples_sha256"]:
        raise ValueError("Captured data SHA mismatch")
    rows = [json.loads(line) for line in samples.read_text().splitlines()]
    if len(rows) != report["samples"] or not 8 <= len(rows) <= 128:
        raise ValueError("Expected 8..128 captured samples")
    previous_tick = -1
    for row in rows:
        for key, width in WIDTHS.items():
            row[key] = floats(row[key], width)
        if row["decoder_input"][-1] != 0 or type(row["control_tick"]) is not int or row["control_tick"] <= previous_tick:
            raise ValueError("Invalid captured source/tick")
        previous_tick = row["control_tick"]
    return report, rows


def write_arrays(directory, rows):
    directory.mkdir()
    data = {"encoder_input": [], "decoder_reference_input": [], "decoder_reconstructed_input": []}
    for row in rows:
        decoder = row["decoder_input"]
        # GatherEncoderMode writes scalar mode=0 followed by two zeros (not one-hot).
        data["encoder_input"].extend([0., 0., 0.] + decoder[64:388])
        data["decoder_reconstructed_input"].extend(decoder)
        data["decoder_reference_input"].extend(decoder[:-1] + [1.])
    for name, values in data.items():
        (directory / (name + ".bin")).write_bytes(struct.pack("<" + str(len(values)) + "f", *values))


def check_outputs(rows, metadata, actual, expected, validator):
    phases = metadata["graph_acceptance"]["phases"]
    if ([p["name"] for p in phases] != list(compare.GRAPH_PHASES)
            or metadata["graph_acceptance"].get("reinitialize_reset_verified") is not True):
        raise ValueError("Missing graph lifecycle phases")
    samples = len(rows)
    stride = 3
    while math.gcd(stride, samples) != 1:
        stride += 1
    orders = {"forward": list(range(samples)), "reverse": list(reversed(range(samples))),
              "permuted": [(i * stride + 1) % samples for i in range(samples)]}
    fields = {"token": ("decoder_input", 64)}
    for kind in ("fixed", "end_to_end"):
        fields["reconstructed_" + kind] = ("raw_action", 29)
        fields.update({"reconstructed_" + kind + "_feedback_" + name: (name, width)
                       for name, width in WIDTHS.items() if name in ("reconstructed_near", "selected_near", "error")})
    results = {}
    for phase in phases:
        if [o["name"] for o in phase["orders"]] != list(compare.ORDERS):
            raise ValueError("Missing replay input orders")
        for order in phase["orders"]:
            indices = orders[order["name"]]
            if order["rows"] != indices:
                raise ValueError("Replay row order mismatch")
            state = "fallback" if phase["name"] == "fallback" else "disabled" if phase["name"].endswith("graph_off") else "requested"
            for role in ("encoder", "decoder"):
                validator.graph_state(order["graph"][role], state)
            relative = Path(phase["name"]) / order["name"]
            (expected / relative).mkdir(parents=True)
            for name, (key, width) in fields.items():
                path = relative / (name + ".bin")
                values = [x for i in indices for x in rows[i][key][:width]]
                (expected / path).write_bytes(struct.pack("<" + str(len(values)) + "f", *values))
                result = compare.compare_array(expected / path, actual / path, samples, width, exact=name == "token")
                result["capture_row"] = indices[result["worst_sample"]]
                result["control_tick"] = rows[result["capture_row"]]["control_tick"]
                results[path.as_posix()] = result
    return results


def replay(args, output, report):
    directory = args.capture.expanduser().resolve(strict=True)
    capture, rows = load_capture(directory)
    selected = context(args)
    compare.verify_same_model({"signature": capture["source_signature"]}, selected)
    report.update(framework=args.framework, capture_sha256=compare.sha(directory / "capture.json"),
                  samples_sha256=capture["samples_sha256"], samples=len(rows),
                  original_files=selected["identity"], source_signature=selected["signature"])
    baseline = None
    if args.framework == "legacy":
        check_config(capture["robot_config"], selected)
    else:
        if args.baseline is None:
            raise ValueError("Release replay requires --baseline pointing to a successful legacy replay directory")
        args.baseline = args.baseline.expanduser().resolve(strict=True)
        baseline = json.loads((args.baseline / "replay.json").read_text())
        if (baseline.get("schema") != SCHEMA or baseline.get("framework") != "legacy"
                or baseline.get("passed") is not True or baseline.get("capture_sha256") != report["capture_sha256"]
                or baseline.get("samples_sha256") != report["samples_sha256"]):
            raise ValueError("Baseline is not a successful legacy replay of this exact capture")
        for name, digest in baseline["output_sha256"].items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid baseline output path")
            if compare.sha(args.baseline / "replay" / relative) != digest:
                raise ValueError("Legacy replay output SHA mismatch: " + name)
        report["baseline_report_sha256"] = compare.sha(args.baseline / "replay.json")
    print("First: existing native-golden acceptance on copies of this framework's models/caches", flush=True)
    golden, _ = compare.run_framework(selected, output / "native")
    report["native_golden_receipt"] = str(Path(golden["run_directory"]) / "acceptance.json")
    runtime = golden["phases"][-1]["runtime"]
    if baseline:
        for key in ("GPU", "TensorRT_runtime_version_integer", "encoder_backend"):
            if baseline["runtime"][key] != runtime[key]:
                raise ValueError("Legacy/release target runtime differs: " + key)
        if baseline["runtime"]["TensorRT_library"]["sha256"] != runtime["TensorRT_library"]["sha256"]:
            raise ValueError("Legacy/release loaded different TensorRT library bytes")
    inputs, actual = output / "inputs", output / "replay"
    write_arrays(inputs, rows)
    validator = selected["validator"]
    encoder, decoder = (Path(golden["identity"][role + "_onnx"]["path"]) for role in ("encoder", "decoder"))
    checkpoint = encoder.parent if selected["checkpoint"].is_dir() else encoder.with_name(selected["checkpoint"].name)
    package = validator.load_package(Path(golden["identity"]["config"]["path"]), checkpoint, selected["root"])
    with compare.recipe_imports(validator):
        validator.select_decoder_recipe(package, None)
    metadata_path = output / "production_API.json"
    command = [str(selected["deploy"] / "target/release/feedback_numeric_acceptance"), str(encoder), str(decoder),
               str(inputs), str(actual), str(len(rows)), "tensorrt", "", "", "", str(metadata_path),
               "--feedback-decoder-recipe", package["decoder_recipe"]]
    print("Replaying recorded inputs; no DDS, PICO or controller is started", flush=True)
    with validator.validation_lock(selected["deploy"]):
        validator.run_api(command, output / "production_API.log")
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get("schema") != validator.DIAGNOSTIC_SCHEMA.removesuffix("_diagnostics_v1") + "_production_api_numeric_v2" or metadata.get("samples") != len(rows)
            or metadata.get("controller_started") is not False or metadata.get("encoder_backend") != "tensorrt"
            or metadata.get("feedback_diagnostics_schema") != validator.DIAGNOSTIC_SCHEMA):
        raise ValueError("Replay runner metadata mismatch")
    for key in ("GPU", "TensorRT_runtime_version_integer", "encoder_backend"):
        if metadata[key] != runtime[key]:
            raise ValueError("Runtime changed after native-golden acceptance")
    if compare.sha(Path(metadata["TensorRT_library"])) != runtime["TensorRT_library"]["sha256"]:
        raise ValueError("TensorRT library changed after native-golden acceptance")
    for role, model in (("encoder", encoder), ("decoder", decoder)):
        engine = validator.engine_identity(metadata[role], model, role, "tensorrt", True, package["decoder_recipe"])
        if engine != golden["phases"][-1]["engines"][role]:
            raise ValueError("Replay did not use the native-golden-validated engine: " + role)
    report.update(runtime=runtime, compile_recipe=golden["compile_recipe"], engines=golden["phases"][-1]["engines"])
    report["recorded_comparisons"] = check_outputs(rows, metadata, actual, output / "expected", validator)
    report["cross_framework_comparisons"] = {}
    if baseline:
        if set(baseline["output_sha256"]) != set(report["recorded_comparisons"]):
            raise ValueError("Baseline output coverage differs")
        for name, result in report["recorded_comparisons"].items():
            width = (actual / name).stat().st_size // (len(rows) * 4)
            report["cross_framework_comparisons"][name] = compare.compare_array(
                args.baseline / "replay" / name, actual / name, len(rows), width, exact=Path(name).name == "token.bin")
    report["output_sha256"] = {name: compare.sha(actual / name) for name in report["recorded_comparisons"]}
    compare.unchanged(selected)
    if compare.sha(directory / "capture.json") != report["capture_sha256"] or compare.sha(directory / "samples.jsonl") != report["samples_sha256"]:
        raise ValueError("Capture changed during replay")
    if baseline:
        if compare.sha(args.baseline / "replay.json") != report["baseline_report_sha256"]:
            raise ValueError("Legacy replay report changed during comparison")
        for name, digest in baseline["output_sha256"].items():
            if compare.sha(args.baseline / "replay" / name) != digest:
                raise ValueError("Legacy replay output changed during comparison: " + name)
    checks = report["recorded_comparisons"] | {"cross/" + k: v for k, v in report["cross_framework_comparisons"].items()}
    report["failed_outputs"] = [name for name, row in checks.items() if not row["passed"]]
    report["passed"] = bool(checks) and not report["failed_outputs"]
    print(("PASS" if report["passed"] else "FAIL") + ": " + str(output / "replay.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    capture_parser = actions.add_parser("record", help="SUB only; capture an already running original controller")
    replay_parser = actions.add_parser("replay", help="Offline production API; never starts control")
    for command in (capture_parser, replay_parser):
        command.add_argument("--root", type=Path, required=True, help="Baseline asset root or standalone release root")
        command.add_argument("--output", type=Path, required=True, help="New directory, never overwritten")
        command.add_argument("--baseline-deploy", type=Path, help="Required for the baseline framework")
        command.add_argument("--checkpoint", type=Path)
        command.add_argument("--config", type=Path)
    capture_parser.set_defaults(framework="legacy")
    capture_parser.add_argument("--host", default="127.0.0.1")
    capture_parser.add_argument("--port", type=int, default=5557)
    capture_parser.add_argument("--samples", type=int, default=128, choices=range(8, 129), metavar="8..128")
    capture_parser.add_argument("--timeout", type=float, default=120)
    replay_parser.add_argument("--framework", choices=("legacy", "release"), required=True)
    replay_parser.add_argument("--capture", type=Path, required=True)
    replay_parser.add_argument("--baseline", type=Path)
    args = parser.parse_args(argv)
    if args.action == "record" and (not 1 <= args.port <= 65535 or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("Invalid port/timeout")
    output = args.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print("FAILED: choose a new output directory: " + str(error))
        return 1
    report = {"schema": SCHEMA, "passed": False, "controller_started": False,
              "capture_complete": False, "samples": 0,
              "limitations": "Recorded reconstructed inference only; not live obs/PICO assembly, PD, final motor targets or latency acceptance"}
    try:
        (record if args.action == "record" else replay)(args, output, report)
        return 0 if report["capture_complete"] or report["passed"] else 1
    except (Exception, KeyboardInterrupt) as error:
        report.update(passed=False, error=f"{type(error).__name__}: {error}")
        print("FAILED: " + report["error"])
        return 1
    finally:
        compare.write_json(output / ("capture.json" if args.action == "record" else "replay.json"), report)


if __name__ == "__main__":
    raise SystemExit(main())
