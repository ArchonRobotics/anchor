# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Explicit decoder build selection for offline TensorRT verification only."""
import argparse
import re
from validate_feedback_engine import DECODER_RECIPES, decoder_recipe
from model_runtime_defaults import resolve_model_recipe


class _SingleRecipe(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "Specify --feedback-decoder-recipe only once")
        setattr(namespace, self.dest, values)


def add_recipe_argument(parser):
    parser.add_argument("--feedback-decoder-recipe", choices=DECODER_RECIPES, action=_SingleRecipe,
                        help="TensorRT diagnostic decoder build recipe; default: model identity profile, otherwise V5. CPU does not use build recipes.")


def resolve_recipe(backend, diagnostics, selection=None, *, models=None, contract=None):
    if backend not in ("cpu", "tensorrt"):
        raise ValueError("backend must be cpu or tensorrt")
    if backend == "cpu":
        if selection is not None:
            raise ValueError("--feedback-decoder-recipe requires --backend tensorrt")
        return None
    return resolve_model_recipe(diagnostics, selection, models=models, contract=contract)


def recipe_arguments(selection):
    return ["--feedback-decoder-recipe", selection] if selection is not None else []


def validate_recipe_metadata(metadata, selection):
    if selection is None:
        return
    expected = decoder_recipe(True, selection)[0]
    if metadata.get("decoder_recipe") != selection or metadata.get("decoder_compile_recipe") != expected:
        raise ValueError("C++ decoder recipe differs from the requested TensorRT recipe")
    engine = metadata.get("decoder_engine", {})
    if (not isinstance(engine.get("path"), str) or not engine["path"]
            or any(re.fullmatch(r"[0-9a-f]{64}", str(engine.get(key))) is None
                   for key in ("sha256", "payload_sha256", "header"))):
        raise ValueError("C++ decoder recipe lacks actual engine identity")
