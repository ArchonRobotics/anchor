#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Resolve public deployment files without importing training/network code."""
import argparse
from pathlib import Path

from bind_feedback_runtime import CONTRACT, scalar_fields


def resolve_policy(checkpoint=None, config=None, architecture="auto", error_source=None, repo_root=None):
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    if architecture not in ("auto", "legacy", "feedback"):
        raise ValueError("Observation architecture must be auto, legacy or feedback")
    if checkpoint is None and architecture == "legacy":
        raise ValueError("Legacy architecture requires an explicit --checkpoint")
    checkpoint = Path(checkpoint or root / "policy/anchor_1_release_v0").expanduser().resolve()
    directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
    explicit_config = config is not None
    config = Path(config).expanduser().resolve() if explicit_config else directory / "observation_config.yaml"
    if not explicit_config and not config.is_file() and architecture == "legacy":
        config = root / "config/observation_sparse_994.yaml"
    fields = scalar_fields(config.read_text())
    contract = fields.get("deployment_contract", "")
    if contract not in ("", CONTRACT):
        raise ValueError("Unsupported deployment contract: " + contract)
    actual = "feedback" if contract else "legacy"
    if architecture not in ("auto", actual):
        raise ValueError(f"--obs-architecture {architecture} conflicts with {actual} YAML")
    if error_source is not None and error_source not in ("reference", "reconstructed"):
        raise ValueError("--error-source must be reference or reconstructed")
    if actual == "legacy" and (error_source is not None or fields.get("error_source")):
        raise ValueError("--error-source is unsupported by legacy models")
    source = error_source or fields.get("error_source", "")
    if actual == "feedback" and source not in ("reference", "reconstructed"):
        raise ValueError("Feedback YAML requires reference or reconstructed error_source")
    models = {role: (checkpoint / (role + ".onnx") if checkpoint.is_dir()
                     else Path(str(checkpoint) + "_" + role + ".onnx"))
              for role in ("encoder", "decoder")}
    for path in models.values():
        if not path.is_file():
            raise ValueError("Model file not found: " + str(path))
    return dict(checkpoint=checkpoint, config=config, architecture=actual,
                error_source=source, decoder_width=1319 if contract else 994, **models)


def add_policy_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, help="Model prefix (without _encoder.onnx/_decoder.onnx) or portable bundle directory")
    parser.add_argument("--obs-config", type=Path, help="Observation YAML; default: beside the selected model")
    parser.add_argument("--obs-architecture", choices=("auto", "legacy", "feedback"), default="auto",
                        help="Validate the selected YAML architecture; legacy requires --checkpoint")
    parser.add_argument("--error-source", choices=("reference", "reconstructed"),
                        help="Feedback target source; default: YAML (anchor_1_release_v0 uses reference)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_policy_arguments(parser)
    args = parser.parse_args()
    try:
        policy = resolve_policy(args.checkpoint, args.obs_config, args.obs_architecture, args.error_source)
        for name in ("checkpoint", "config", "encoder", "decoder", "architecture", "error_source"):
            print(policy[name])
    except (OSError, ValueError) as error:
        parser.exit(2, f"[Deployment] {error}\n")


if __name__ == "__main__":
    main()
