#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Replay recorded Pico LeRobot inputs through CPU Anchor inference, without control.

Run with run.sh. The official reader runs in run_collection.sh's separate environment.
This reuses recorded proprioception; it is not a fresh closed-loop physics rollout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/scripts"))
from select_policy import resolve_policy
from model_runtime_defaults import contract_path

READER = """
import json, sys
from pathlib import Path
import numpy as np
from deploy.utils.data_collection.lerobot_writer import _official_dataset
root, output = map(Path, sys.argv[1:])
metadata = json.loads((root / 'meta/data_collection.json').read_text())
dataset = _official_dataset()(metadata['dataset_writer']['repo_id'], root=root,
                             download_videos=False, video_backend='pyav')
keys = ['action', 'action.motion_token', 'action.feedback_v1.raw_action',
        'action.feedback_v1.clipped_action', 'observation.sparse', 'observation.raw_proprio',
        'observation.feedback_v1.decoder_input', 'observation.feedback_v1.error_source',
        'observation.feedback_v1.reconstructed_near', 'observation.feedback_v1.selected_near',
        'observation.feedback_v1.error']
if not len(dataset):
    raise ValueError('Cannot replay an empty dataset')
columns = {key: [] for key in keys}
for row in dataset:
    for key in keys:
        columns[key].append(np.atleast_1d(row[key].numpy()))
np.savez_compressed(output, **{key: np.stack(values) for key, values in columns.items()})
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "policy/anchor_1_release_v0")
    parser.add_argument("--output", type=Path, required=True, help="New replay result directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "controller_started": False, "physics_replayed": False,
              "mode": "recorded_input_cpu_inference", "dataset": str(args.dataset.resolve()),
              "max_abs_error": {}, "atol": 1e-4, "rtol": 0}
    try:
        metadata = json.loads((args.dataset / "meta/data_collection.json").read_text())
        if metadata["schema"] != "anchor_pico_collection_v1":
            raise ValueError("Requires a full Pico collection, not the synthetic body/token example")
        config = metadata["robot_config"]
        policy = resolve_policy(args.model.resolve(), None, "auto", config["error_source"])
        identities = {role: sha(policy[role]) for role in ("encoder", "decoder")}
        for role, identity in identities.items():
            if identity != config[f"feedback_{role}_onnx_sha256"]:
                raise ValueError(f"Dataset belongs to a different {role} model")
        if sha(contract_path(policy["checkpoint"])) != config["feedback_contract_sha256"]:
            raise ValueError("Dataset belongs to a different feedback contract")
        report.update(model_sha256=identities, error_source=config["error_source"])
        arrays = args.output.resolve() / "recorded_inputs.npz"
        subprocess.run([str(ROOT / "run_collection.sh"), "-", str(args.dataset.resolve()), str(arrays)],
                       input=READER, text=True, check=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        encoder, decoder = [ort.InferenceSession(str(policy[role]), options,
                            providers=["CPUExecutionProvider"]) for role in ("encoder", "decoder")]
        outputs = {"action": "action.feedback_v1.raw_action",
                   "feedback_reconstructed_near": "observation.feedback_v1.reconstructed_near",
                   "feedback_selected_near": "observation.feedback_v1.selected_near",
                   "feedback_error": "observation.feedback_v1.error"}
        predicted = {name: [] for name in outputs}
        with np.load(arrays, allow_pickle=False) as stored:
            observations = stored["observation.feedback_v1.decoder_input"]
            if observations.ndim != 2 or observations.shape[1] != 1319:
                raise ValueError("Expected decoder inputs of shape (frames, 1319)")
            for key in stored.files:
                if not np.isfinite(stored[key]).all():
                    raise ValueError(f"Nonfinite dataset column: {key}")
            for key, start, end in (("action", 0, 64), ("action.motion_token", 0, 64),
                                    ("observation.sparse", 64, 388), ("observation.raw_proprio", 388, 1318),
                                    ("observation.feedback_v1.error_source", 1318, 1319)):
                np.testing.assert_array_equal(stored[key], observations[:, start:end])
            np.testing.assert_array_equal(observations[:, -1],
                                          np.full(len(observations), int(config["error_source"] == "reference")))
            for index, observation in enumerate(observations):
                # Reinsert the saved action explicitly: LeRobot action is a token, not motor angles.
                observation = observation.copy()[None]
                observation[:, :64] = stored["action"][index]
                values = decoder.run(list(outputs), {decoder.get_inputs()[0].name: observation})
                for name, value in zip(outputs, values):
                    predicted[name].append(value[0])
                encoder_input = np.concatenate((np.zeros(3, np.float32), observation[0, 64:388]))[None]
                token = encoder.run(None, {encoder.get_inputs()[0].name: encoder_input})[0]
                error = float(np.max(np.abs(token[0] - observation[0, :64])))
                report["max_abs_error"]["encoder_token"] = max(error, report["max_abs_error"].get("encoder_token", 0.))
                np.testing.assert_allclose(token[0], observation[0, :64], atol=1e-4, rtol=0)
            for name, key in outputs.items():
                predicted[name] = np.stack(predicted[name])
                report["max_abs_error"][name] = float(np.max(np.abs(predicted[name] - stored[key])))
                np.testing.assert_allclose(predicted[name], stored[key], atol=1e-4, rtol=0)
            np.testing.assert_allclose(np.clip(predicted["action"], -20, 20),
                                       stored["action.feedback_v1.clipped_action"], atol=1e-4, rtol=0)
            report["frames"] = len(observations)
        np.savez_compressed(args.output / "predictions.npz", **predicted)
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    (args.output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
