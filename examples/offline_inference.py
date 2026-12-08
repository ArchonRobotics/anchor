#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Run the supplied model/native samples using Python CPU ONNX Runtime only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1]/"policy/anchor1_g1")
    args = parser.parse_args()
    model = args.model.resolve()
    manifest = json.loads((model/"model_manifest.json").read_text())
    if manifest.get("schema") != "anchor_release_model_v1" or manifest.get("model") != "anchor1_g1":
        raise ValueError("Use a complete anchor1_g1 model package")
    for name, info in manifest["files"].items():
        path = (model/name).resolve(strict=True)
        if not path.is_relative_to(model) or hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Mixed or damaged model package: {name}")
    prefix = model/"model_step_059000"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    encoder, decoder = [ort.InferenceSession(str(prefix)+f"_{role}.onnx", options,
                        providers=["CPUExecutionProvider"]) for role in ("encoder", "decoder")]
    with np.load(str(prefix)+"_numeric_fixture.npz", allow_pickle=False) as fixture:
        for index in range(len(fixture["encoder_input"])):
            token = encoder.run(None, {"obs_dict": fixture["encoder_input"][index:index+1]})[0]
            np.testing.assert_array_equal(token[0], fixture["native_token"][index])
            for source in ("reference", "reconstructed"):
                observation = fixture[f"decoder_{source}_input"][index:index+1].copy()
                observation[:, :64] = token
                action = decoder.run(["action"], {"obs_dict": observation})[0]
                np.testing.assert_allclose(action[0], fixture[f"{source}_native_action"][index], atol=1e-4, rtol=0)
    print("PASS: 16 native samples, both feedback sources; token64 -> action29; CPU inference only")


if __name__ == "__main__":
    main()
