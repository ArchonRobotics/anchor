#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
# Planner integration provenance and MotionBricks third-party terms: see NOTICE.

"""Prepare the G1 ONNX graph for the accepted singleton TensorRT planner recipe.

Run in the MotionBricks exporter environment with ONNX Runtime 1.19.2. This fixes
batch=1 and folds constants using ORT BASIC only; it does not retrain, change
weights, specialize token counts, or introduce ORT-specific operators.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
import onnxruntime as ort


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_unused_opsets(model):
    # ORT BASIC adds ai.onnx.ml even without ML nodes; deployment ORT 1.16 rejects ML opset 5.
    def domains(graph):
        used = {node.domain for node in graph.node}
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    used.update(domains(attr.g))
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for child in attr.graphs:
                        used.update(domains(child))
        return used
    used = domains(model.graph) | {""}
    imports = [item for item in model.opset_import if item.domain in used]
    del model.opset_import[:]
    model.opset_import.extend(imports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if source == output:
        raise ValueError("Keep the original ONNX; use a different output path")
    if ort.__version__ != "1.19.2":
        raise RuntimeError("Use the validated exporter environment: onnxruntime==1.19.2")
    bank = np.load(str(source) + ".targets.npy", allow_pickle=False)
    if bank.shape != (5, 4, 36) or bank.dtype != np.float32 or not np.isfinite(bank).all():
        raise ValueError("Expected the finite G1 float32 target bank [5,4,36]")
    model = onnx.load(source)
    expected = {"context_qpos": (onnx.TensorProto.FLOAT, [4, 36]),
                "target_qpos": (onnx.TensorProto.FLOAT, [4, 36]),
                "has_global_root_values": (onnx.TensorProto.INT32, [8]),
                "has_local_root_values": (onnx.TensorProto.INT32, [8]),
                "has_local_poses": (onnx.TensorProto.INT32, [8]),
                "allowed_pred_num_tokens": (onnx.TensorProto.INT32, [11])}
    if {value.name for value in model.graph.input} != set(expected):
        raise ValueError("Expected the official six-input MotionBricks G1 model")
    for value in model.graph.input:
        info = value.type.tensor_type
        dtype, tail = expected[value.name]
        if info.elem_type != dtype or [d.dim_value for d in info.shape.dim[1:]] != tail:
            raise ValueError(f"Unexpected input contract: {value.name}")
        info.shape.dim[0].dim_value = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="motionbricks-trt-", dir=output.parent) as temporary:
        stage = Path(temporary)
        onnx.save(model, stage / "static.onnx")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(stage / "prepared.onnx")
        session = ort.InferenceSession(str(stage / "static.onnx"), options, providers=["CPUExecutionProvider"])
        del session
        prepared = onnx.load(stage / "prepared.onnx")
        if any(node.domain not in ("", "ai.onnx") for node in prepared.graph.node):
            raise RuntimeError("Prepared graph must contain only standard ONNX operators")
        remove_unused_opsets(prepared)
        onnx.checker.check_model(prepared)
        onnx.save(prepared, stage / "prepared.onnx")
        validation_options = ort.SessionOptions()
        validation_options.intra_op_num_threads = 1
        before = ort.InferenceSession(str(source), validation_options, providers=["CPUExecutionProvider"])
        after = ort.InferenceSession(str(stage / "prepared.onnx"), validation_options, providers=["CPUExecutionProvider"])
        cases = []
        for index, name in enumerate(("idle", "forward", "backward", "left", "right")):
            feed = {"context_qpos": bank[0:1].copy(), "target_qpos": bank[index:index + 1].copy(),
                    "has_global_root_values": np.ones((1, 8), dtype=np.int32),
                    "has_local_root_values": np.array([[1, 1, 1, 0, 1, 1, 1, 0]], dtype=np.int32),
                    "has_local_poses": np.ones((1, 8), dtype=np.int32),
                    "allowed_pred_num_tokens": np.array([[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]], dtype=np.int32)}
            reference, actual = before.run(None, feed), after.run(None, feed)
            errors = [float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                      for a, b in zip(reference, actual)]
            if not all(np.isfinite(a).all() for a in actual) or errors[0] > .001 or errors[1] != 0 or errors[2] > .01:
                raise RuntimeError(f"Preparation changed {name} outputs: {errors}")
            cases.append({"direction": name, "max_abs_errors": errors})
        shutil.copyfile(stage / "prepared.onnx", output)
    for suffix in (".targets.npy", ".locomotion.json", ".tuning.json"):
        sidecar = Path(str(source) + suffix)
        if sidecar.exists():
            shutil.copyfile(sidecar, str(output) + suffix)
    manifest = {"recipe": "motionbricks_batch1_ort_basic_v1", "source": str(source),
                "source_sha256": sha256(source), "output_sha256": sha256(output),
                "onnx_version": onnx.__version__, "onnxruntime_version": ort.__version__,
                "nodes_before": len(model.graph.node), "nodes_after": len(prepared.graph.node),
                "batch_size": 1, "token_count_specialized": False, "validation": cases,
                "note": "ORT equivalence only; run C++ TensorRT numerical acceptance on the target GPU."}
    Path(str(output) + ".preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
