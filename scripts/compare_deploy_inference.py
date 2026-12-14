#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Compare an explicitly selected baseline with the Anchor 1 deployment export.

Standard-library only. No deploy.sh, DDS, PICO or robot controller is started.
Each framework's existing native-golden validator is reused unchanged.
"""
from __future__ import annotations

import argparse
import array
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time

ATOL = 1e-4
PHASES = ("build_or_existing_cache", "cache_hit")
GRAPH_PHASES = ("graph_off", "graph_requested", "fallback", "reinitialize_graph_off", "reinitialize_graph_requested")
ORDERS = ("forward", "reverse", "permuted")
DIAGNOSTICS = {"feedback_reconstructed_near": 180, "feedback_selected_near": 180, "feedback_error": 144}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_validator(deploy, label):
    # Each validator must retain its own binder, even though both use its old import name.
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    previous = sys.modules.get("bind_feedback_runtime")
    previous_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True  # Leave the original framework's source tree untouched.
        sys.modules["bind_feedback_runtime"] = load(label + "_binder", deploy / "scripts/bind_feedback_runtime.py")
        validator = load(label + "_validator", deploy / "scripts/validate_feedback_engine.py")
        defaults = deploy / "scripts/model_runtime_defaults.py"
        if defaults.is_file():
            validator._runtime_defaults = load(label + "_defaults", defaults)
        return validator
    finally:
        sys.dont_write_bytecode = previous_bytecode
        if previous is None:
            sys.modules.pop("bind_feedback_runtime", None)
        else:
            sys.modules["bind_feedback_runtime"] = previous


@contextmanager
def recipe_imports(validator):
    """Keep lazy imports of the recipe resolver and its validator in the same checkout."""
    defaults = vars(validator).get("_runtime_defaults")
    if defaults is None:  # Older frameworks have no separate resolver.
        yield
        return
    modules = {"validate_feedback_engine": validator, "model_runtime_defaults": defaults}
    previous = {name: sys.modules[name] for name in modules if name in sys.modules}
    try:
        sys.modules.update(modules)
        yield
    finally:
        for name in modules:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


def inspect(deploy, root, config, checkpoint, label):
    validator = load_validator(deploy, label)
    package = validator.load_package(config, checkpoint, root)
    if not package or package.get("status") != "ready" or package.get("v3"):
        raise ValueError(label + ": require a verified 327/1319 feedback package; UNVERIFIED is not PASS")
    if package["fields"].get("deployment_package") not in (validator.PREFIX, validator.PORTABLE):
        raise ValueError(label + ": supply the original observation YAML, not a generated target-bound YAML")
    step = package["contract"].get("global_step")
    if type(step) is not int or step < 0:
        raise ValueError(label + ": invalid checkpoint step")
    with recipe_imports(validator):
        validator.select_decoder_recipe(package, None)  # Keep each framework's actual default recipe.
    paths = {"config": config, "contract": package["contract_path"], "manifest": package["manifest_path"],
             "fixture": package["fixture_path"], "FK_XML": package["fk"], **package["models"]}
    identity = {key: {"path": str(path.resolve()), "sha256": sha(path)} for key, path in paths.items()}
    signature = {key: identity[key]["sha256"] for key in ("encoder", "decoder", "fixture", "FK_XML")}
    signature.update(global_step=step, checkpoint_sha256=package["contract"]["checkpoint_sha256"],
                     samples=package["samples"], diagnostics=package["diagnostics"])
    return dict(validator=validator, package=package, deploy=deploy, root=root, config=config,
                checkpoint=checkpoint, identity=identity, signature=signature)


def verify_same_model(old, new):
    different = {key for key in set(old["signature"]) | set(new["signature"])
                 if old["signature"].get(key) != new["signature"].get(key)}
    lineage = new.get("package", {}).get("contract", {}).get("provenance", {})
    if (lineage.get("transformation") == "public_interface_rename"
            and lineage.get("computation_graph_unchanged") is True
            and lineage.get("numeric_fixture_unchanged") is True):
        for role in ("encoder", "decoder"):
            if (old["signature"].get(role) == lineage.get("models_before_sha256", {}).get(role)
                    and new["signature"].get(role) == lineage.get("models_after_sha256", {}).get(role)):
                different.discard(role)
    if different:
        raise ValueError("Not the same model/fixture/FK: " + ", ".join(sorted(different)))
    # Hash-linked metadata migration permits different ONNX containers. Numerical
    # parity is still established only by the subsequent native/output comparison.


def run_framework(context, destination):
    destination.mkdir()
    models = destination / "models"
    models.mkdir()
    original = context["package"]
    paths = [context["config"], original["contract_path"], original["manifest_path"],
             original["fixture_path"], *original["models"].values()]
    validator = context["validator"]
    if original["fields"]["deployment_package"] == validator.PORTABLE:
        paths.append(original["fk"])
    copied = {}
    for path in paths:
        if path.name in copied and copied[path.name] != path.resolve():
            raise ValueError("Colliding package filenames: " + path.name)
        copied[path.name] = path.resolve()
        shutil.copy2(path, models / path.name)  # Never hardlink writable engine/cache locations.
    # Reuse copies of existing engines when valid; rebuilds stay inside this run.
    for model in original["models"].values():
        for engine in model.parent.glob("*" + model.stem + ".trt"):
            for suffix in ("", ".fk_inventory", ".build_boundaries.json"):
                path = Path(str(engine) + suffix)
                if path.is_file():
                    context["identity"]["cache:" + path.name] = {"path": str(path.resolve()), "sha256": sha(path)}
                    shutil.copy2(path, models / path.name)
    checkpoint = models if context["checkpoint"].is_dir() else models / context["checkpoint"].name
    source_config = models / context["config"].name
    bound = validator.bind_config(source_config, destination / "runtime_configs", encoder_backend="tensorrt",
                                  checkpoint=checkpoint, repo_root=context["root"])
    package = validator.load_package(bound, checkpoint, context["root"])
    with recipe_imports(validator):
        validator.select_decoder_recipe(package, None)
    package["source_config"] = source_config
    runner = context["deploy"] / "target/release/feedback_numeric_acceptance"
    if not runner.is_file():
        raise FileNotFoundError("Build this framework's normal deploy targets first: " + str(runner))
    started = time.monotonic()
    with recipe_imports(validator):
        receipt = validator.validate(package, runner, destination / "receipts", context["deploy"])
    if receipt.get("passed") is not True or receipt.get("controller_started") is not False:
        raise ValueError("Missing successful offline production-API receipt")
    return receipt, time.monotonic() - started


def compare_array(old, new, samples, width, exact=False):
    first, second = old.read_bytes(), new.read_bytes()
    expected = samples * width * 4
    if len(first) != expected or len(second) != expected:
        raise ValueError(f"Output shape mismatch: {old.name}; expected {samples} x {width} float32")
    values = []
    for raw in (first, second):
        row = array.array("f")
        row.frombytes(raw)
        if sys.byteorder != "little":
            row.byteswap()
        if not all(math.isfinite(x) for x in row):
            raise ValueError("NaN/Inf in " + str(old if not values else new))
        values.append(row)
    differences = [abs(a - b) for a, b in zip(*values)]
    index = max(range(len(differences)), key=differences.__getitem__)
    maximum = differences[index]
    return dict(passed=first == second if exact else maximum <= ATOL,
                bit_exact=first == second, max_abs_error=maximum,
                worst_sample=index // width, worst_component=index % width,
                legacy_value=values[0][index], release_value=values[1][index],
                legacy_sha256=hashlib.sha256(first).hexdigest(), release_sha256=hashlib.sha256(second).hexdigest())


def compare_receipts(old, new, signature):
    widths = {"token": 64}
    for mode in ("reference", "reconstructed"):
        for kind in ("fixed", "end_to_end"):
            widths[mode + "_" + kind] = 29
            if signature["diagnostics"]:
                widths.update({mode + "_" + kind + "_" + name: width for name, width in DIAGNOSTICS.items()})
    results = {}
    for receipt in (old, new):
        if [p["phase"] for p in receipt["phases"]] != list(PHASES):
            raise ValueError("Require original build/load and unchanged cache-hit passes")
    for old_phase, new_phase in zip(old["phases"], new["phases"]):
        phase = old_phase["phase"]
        for key in ("GPU", "TensorRT_runtime_version_integer", "encoder_backend"):
            if old_phase["runtime"][key] != new_phase["runtime"][key]:
                raise ValueError("Target runtime differs: " + key)
        if old_phase["runtime"]["TensorRT_library"]["sha256"] != new_phase["runtime"]["TensorRT_library"]["sha256"]:
            raise ValueError("Two frameworks loaded different TensorRT library bytes")
        for graph in GRAPH_PHASES:
            for order in ORDERS:
                relative = Path(phase) / graph / order
                for name, width in widths.items():
                    filename = relative / (name + ".bin")
                    results[filename.as_posix()] = compare_array(
                        Path(old["run_directory"]) / filename, Path(new["run_directory"]) / filename,
                        signature["samples"], width, exact=name == "token")
    return results


def unchanged(context):
    for record in context["identity"].values():
        if sha(Path(record["path"])) != record["sha256"]:
            raise ValueError("Original source/model changed during comparison: " + record["path"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", required=True, type=Path, help="Root used to resolve the baseline package assets")
    parser.add_argument("--baseline-deploy", required=True, type=Path, help="Baseline deployment tree containing scripts/ and target/release/")
    parser.add_argument("--release", required=True, type=Path, help="Installed standalone release/ root")
    parser.add_argument("--output", required=True, type=Path, help="New directory for copies, engines and reports")
    parser.add_argument("--baseline-checkpoint", required=True, type=Path, help="Explicit baseline model directory or step prefix")
    parser.add_argument("--baseline-config", required=True, type=Path, help="Explicit original observation YAML")
    parser.add_argument("--inspect-only", action="store_true", help="SHA/native-fixture checks only; does not establish inference PASS")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print("FAILED: choose a new output directory: " + str(error), file=sys.stderr)
        return 1
    report = dict(schema="anchor_original_release_inference_comparison_v1", passed=False,
                  controller_started=False, gates=dict(token_bit_exact=True, atol=ATOL, rtol=0),
                  limitation="Fixed native-fixture inference only; not live observation assembly, control timing or robot stability")
    try:
        legacy_root, release_root = args.baseline_root.expanduser().resolve(strict=True), args.release.expanduser().resolve(strict=True)
        old_deploy, new_deploy = args.baseline_deploy.expanduser().resolve(strict=True), release_root / "deploy"
        old_prefix = args.baseline_checkpoint
        old_config = args.baseline_config
        contexts = {
            "legacy": inspect(old_deploy, legacy_root, old_config.expanduser().resolve(), old_prefix.expanduser().resolve(), "legacy"),
            "release": inspect(new_deploy, release_root, release_root / "policy/anchor_1_release_v0/observation_config.yaml",
                               release_root / "policy/anchor_1_release_v0", "release")}
        report["original_files"] = {name: c["identity"] for name, c in contexts.items()}
        verify_same_model(contexts["legacy"], contexts["release"])
        signature = contexts["legacy"]["signature"]
        report["same_model_and_fixture"] = signature
        if args.inspect_only:
            report["status"] = "identity_verified_inference_not_run"
            print("IDENTITY ONLY: model lineage, native fixture and FK verified; inference NOT run.")
            return 0
        receipts = {}
        report["runs"] = {}
        for name, context in contexts.items():
            print(f"[{name}] running its production-API validator; reference + reconstructed; no controller", flush=True)
            receipt, elapsed = run_framework(context, output / name)
            receipts[name] = receipt
            report["runs"][name] = dict(receipt=str(Path(receipt["run_directory"]) / "acceptance.json"),
                                       compile_recipe=receipt["compile_recipe"], validation_wall_seconds=elapsed,
                                       runtime=receipt["phases"][-1]["runtime"],
                                       engines=receipt["phases"][-1]["engines"])
            unchanged(context)
        report["comparisons"] = compare_receipts(receipts["legacy"], receipts["release"], signature)
        report["passed"] = all(row["passed"] for row in report["comparisons"].values())
        report["failed_outputs"] = [name for name, row in report["comparisons"].items() if not row["passed"]]
        for context in contexts.values():
            unchanged(context)
        print(("PASS" if report["passed"] else "FAIL") + ": " + str(output / "comparison.json"))
        return 0 if report["passed"] else 1
    except (Exception, KeyboardInterrupt) as error:
        report["passed"] = False
        report["error"] = f"{type(error).__name__}: {error}"
        print("FAILED: " + report["error"], file=sys.stderr)
        print("Evidence: " + str(output / "comparison.json"), file=sys.stderr)
        return 1
    finally:
        write_json(output / "comparison.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
