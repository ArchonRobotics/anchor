#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
# Planner integration provenance and MotionBricks third-party terms: see NOTICE.

"""Adapt a batch-1/BASIC-optimized MotionBricks G1 ONNX for TensorRT 10.3.

Run prepare_motionbricks_tensorrt.py first. This second step only omits the
explicit default ScatterND reduction="none" rejected by the 10.3 parser.
Weights and opset remain unchanged. Target GPU numeric acceptance is still
required; an ONNX checker pass alone does not validate TensorRT inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import onnx


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Output of prepare_motionbricks_tensorrt.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if source == output or output.exists():
        raise ValueError("Use a new output path; preserve the source and existing models")
    bank = Path(str(source) + ".targets.npy")
    if not bank.is_file():
        raise ValueError("Missing required .targets.npy sidecar")
    model = onnx.load(source)
    # ORT may retain unused domain imports; check the actual operators too.
    if [op.version for op in model.opset_import if op.domain == ""] != [17] or any(
            node.domain not in ("", "ai.onnx") for node in model.graph.node):
        raise ValueError("Expected the validated standard ONNX opset 17 graph")
    if len(model.graph.input) != 6 or any(
            not value.type.tensor_type.shape.dim
            or value.type.tensor_type.shape.dim[0].dim_value != 1
            for value in model.graph.input):
        raise ValueError("Expected six singleton-batch inputs; run BASIC preparation first")
    schema = onnx.defs.get_schema("ScatterND", 17)
    if schema.attributes["reduction"].default_value.s != b"none":
        raise ValueError("Unexpected ScatterND default reduction")
    changed = []
    for node in model.graph.node:
        if node.domain == "" and node.op_type == "ScatterND":
            for attribute in list(node.attribute):
                if attribute.name == "reduction":
                    if attribute.s != b"none":
                        raise ValueError("Cannot remove a non-default ScatterND reduction")
                    node.attribute.remove(attribute)
                    changed.append(node.name)
    if len(changed) != 9:
        raise ValueError(f"Expected the validated graph's 9 default reductions, got {len(changed)}")
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    for suffix in (".targets.npy", ".locomotion.json", ".tuning.json"):
        sidecar = Path(str(source) + suffix)
        if sidecar.exists():
            shutil.copyfile(sidecar, str(output) + suffix)
    report = {
        "recipe": "motionbricks_trt103_omit_scatternd_default_none_v1",
        "source": str(source), "source_sha256": sha256(source),
        "output_sha256": sha256(output),
        "removed_default_reduction_none_nodes": changed,
        "opset": 17, "weights_changed": False,
        "note": "Run motionbricks_backend_acceptance with TensorRT 10.3 on the target GPU.",
    }
    Path(str(output) + ".preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
