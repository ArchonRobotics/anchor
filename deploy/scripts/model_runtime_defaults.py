#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Resolve model-specific build defaults from the actual three-file identity."""
import argparse
import hashlib
import json
from pathlib import Path
import re

PROFILE_PATH = Path(__file__).resolve().parents[2] / "config/model_runtime_defaults.json"
GRAPH_REQUIRED_RECIPE = "feedback_copy178_batch1_opt1_r1"
IDENTITY_FILES = ("encoder.onnx", "decoder.onnx", "feedback_contract.json")


def identity_paths():
    return {"model_runtime_defaults": PROFILE_PATH, "model_runtime_resolver": Path(__file__)}


def contract_path(checkpoint):
    checkpoint = Path(checkpoint)
    return (checkpoint / "feedback_contract.json" if checkpoint.is_dir()
            else Path(str(checkpoint) + "_feedback_contract.json"))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profiles(path):
    from validate_feedback_engine import DECODER_RECIPES
    document = json.loads(Path(path).read_text())
    if set(document) != {"schema", "profiles"} or document["schema"] != "anchor_model_runtime_defaults_v1" or not isinstance(document["profiles"], list):
        raise ValueError("Invalid model runtime defaults schema")
    identities = set()
    for profile in document["profiles"]:
        if (not isinstance(profile, dict) or set(profile) != {"model", "sha256", "decoder_recipe"}
                or not isinstance(profile["model"], str) or not profile["model"]
                or profile["decoder_recipe"] not in DECODER_RECIPES
                or not isinstance(profile["sha256"], dict) or set(profile["sha256"]) != set(IDENTITY_FILES)
                or any(re.fullmatch(r"[0-9a-f]{64}", str(profile["sha256"][key])) is None for key in IDENTITY_FILES)):
            raise ValueError("Invalid model runtime default profile")
        identity = tuple(profile["sha256"][key] for key in IDENTITY_FILES)
        if identity in identities:
            raise ValueError("Duplicate model runtime default identity")
        identities.add(identity)
    return document["profiles"]


def resolve_model_recipe(diagnostics, selection=None, *, models=None, contract=None, profile_path=None):
    # Lazy import keeps the validator's own entry point free of import cycles.
    from validate_feedback_engine import DEFAULT_DECODER_RECIPE, decoder_recipe
    decoder_recipe(diagnostics, selection)
    if not diagnostics:
        return None
    if selection is not None:
        return selection
    if models is None and contract is None:
        return DEFAULT_DECODER_RECIPE  # Preserve callers without model identity.
    if models is None or contract is None:
        raise ValueError("Model defaults require encoder, decoder and contract identity")
    profiles = _profiles(profile_path or PROFILE_PATH)
    files = {"encoder.onnx": models["encoder"], "decoder.onnx": models["decoder"], "feedback_contract.json": contract}
    identity = {name: _sha256(path) for name, path in files.items()}
    for profile in profiles:
        if profile["sha256"] == identity:
            return profile["decoder_recipe"]
    return DEFAULT_DECODER_RECIPE


def resolve_policy_recipe(policy, selection=None, *, profile_path=None):
    from validate_feedback_engine import diagnostic_outputs
    contract = contract_path(policy["checkpoint"])
    diagnostics = (policy["architecture"] == "feedback" and contract.is_file()
                   and bool(diagnostic_outputs(json.loads(contract.read_text()))))
    if not diagnostics:
        return resolve_model_recipe(False, selection)
    return resolve_model_recipe(True, selection,
                                models={role: policy[role] for role in ("encoder", "decoder")},
                                contract=contract, profile_path=profile_path)


def main():
    from select_policy import resolve_policy
    from validate_feedback_engine import DECODER_RECIPES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--feedback-decoder-recipe", choices=DECODER_RECIPES)
    args = parser.parse_args()
    try:
        policy = resolve_policy(args.checkpoint, args.config)
        print(resolve_policy_recipe(policy, args.feedback_decoder_recipe) or "")
    except (OSError, ValueError) as error:
        parser.exit(2, f"[Deployment] {error}\n")


if __name__ == "__main__":
    main()
