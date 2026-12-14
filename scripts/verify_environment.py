#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Fail closed on dependency, artifact, SDK, or offline inference mismatches."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_versions(with_noitom=False, with_pico=False):
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(f"Deployment requires Python 3.10, got {platform.python_version()}")
    versions = {"python": platform.python_version()}
    for line in (ROOT / "requirements.lock").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected}, installed {actual}")
        versions[name] = actual
    sdks = [("unitree-sdk2py", "1.0.1")]
    if with_pico:
        sdks.append(("xrobotoolkit-sdk", "1.0.2"))
    if with_noitom:
        sdks.append(("mocap-api", "0.1.1"))
    for name, expected in sdks:
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected}, installed {actual}")
        versions[name] = actual
    # Import checks catch native ABI/load failures that package metadata cannot.
    modules = ["numpy", "scipy", "torch", "pinocchio", "mujoco", "onnxruntime", "zmq", "msgpack",
               "yaml", "cv2", "dex_retargeting", "unitree_sdk2py"]
    if with_pico:
        modules.append("xrobotoolkit_sdk")
    if with_noitom:
        modules.append("mocap_api")
    for name in modules:
        importlib.import_module(name)
    import cyclonedds.internal
    loaded = Path(cyclonedds.internal.DDS._dll_handle._name).resolve()
    bundled = ROOT / "deploy/thirdparty/unitree_sdk2/thirdparty/lib" / platform.machine() / "libddsc.so"
    if sha(loaded) != sha(bundled):
        raise RuntimeError(f"CycloneDDS loaded {loaded}; expected the bundled Unitree 0.10.2 no-SHM library")
    versions["cyclonedds_native_sha256"] = sha(loaded)
    return versions


def verify_artifacts(include_default_model=True):
    assets = json.loads((ROOT / "config/assets_manifest.json").read_text())
    for name, record in assets["files"].items():
        path = (ROOT / name).resolve(strict=True)
        if not path.is_relative_to(ROOT) or sha(path) != record["sha256"]:
            raise RuntimeError(f"Physics/FK asset fingerprint mismatch: {name}")
    if not include_default_model:
        return {"physics_assets": len(assets["files"]),
                "asset_manifest_sha256": sha(ROOT / "config/assets_manifest.json")}
    directory = ROOT / "policy/anchor_1_release_v0"
    manifest = json.loads((directory / "model_manifest.json").read_text())
    for name, record in manifest["files"].items():
        path = directory / name
        if sha(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"Model artifact fingerprint mismatch: {name}")
    sys.path.insert(0, str(ROOT / "deploy/scripts"))
    from validate_feedback_engine import load_package
    package = load_package(directory / "observation_config.yaml", directory, ROOT)
    fk = package["fk"]
    if not fk.is_relative_to(ROOT):
        raise RuntimeError("FK file escaped the release")
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(ROOT / "_assets/g1_brainco_fk_matched/scene.xml"))
    if (model.nq, model.nv, model.nu) != (36, 35, 29):
        raise RuntimeError("Incorrect MuJoCo G1 model")
    return {"model": manifest["model"], "step": package["contract"]["global_step"],
            "step_unit": manifest["step_unit"], "fk_sha256": sha(fk),
            "physics_assets": len(assets["files"]), "asset_manifest_sha256": sha(ROOT / "config/assets_manifest.json")}


def production_versions():
    binary = ROOT / "deploy/target/release/anchor_g1_controller"
    if not binary.exists():
        return {"status": "not_built", "gpu_inference_tested": False}
    result = subprocess.run([str(binary), "--runtime-versions"], capture_output=True,
                            text=True, timeout=20, cwd=ROOT)
    if result.returncode:
        raise RuntimeError("Production runtime library check failed: "+result.stderr)
    return {"status": "passed", "versions": json.loads(result.stdout), "gpu_inference_tested": False}


def offline_inference(backend):
    from verify_native_cpu import run
    return run(backend=backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "tensorrt"), default="cpu")
    parser.add_argument("--with-pico", action="store_true", help="Also check the XRoboToolkit Python bindings")
    parser.add_argument("--with-noitom", action="store_true", help="Also check the separately supplied Noitom SDK")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/environment.json")
    args = parser.parse_args()
    report = {"schema": "anchor_release_environment_v1", "passed": False, "architecture": platform.machine()}
    try:
        from package_release import approved_entries
        report["public_source_boundary"] = {"passed": True, "entries": len(approved_entries(ROOT))}
        report["versions"] = verify_versions(with_noitom=args.with_noitom, with_pico=args.with_pico)
        report["artifacts"] = verify_artifacts()
        report["production_runtime_libraries"] = production_versions()
        for command in ([sys.executable, "-m", "unittest", "deploy.tests.test_runtime"],
                        [sys.executable, str(ROOT / "deploy/offline/test_policy_protocol.py")],
                        [sys.executable, str(ROOT / "tests/test_release_tools.py")],
                        [sys.executable, str(ROOT / "tests/test_sim2sim.py")],
                        [sys.executable, str(ROOT / "tests/test_control_client.py")],
                        [sys.executable, str(ROOT / "tests/test_pico_buttons.py")],
                        [sys.executable, str(ROOT / "tests/test_motion_replay.py")],
                        [sys.executable, str(ROOT / "tests/test_policy_lifecycle.py")],
                        [str(ROOT / "deploy/target/release/anchor_deployment_control_test")],
                        [str(ROOT / "deploy/target/release/anchor_motor_command_safety_test")],
                        [str(ROOT / "deploy/target/release/anchor_managed_zmq_endpoint_test")],
                        [str(ROOT / "deploy/target/release/anchor_state_logger_history_test")]):
            result = subprocess.run(command, cwd=ROOT, env=os.environ | {"PYTHONPATH": str(ROOT)},
                                    capture_output=True, text=True, timeout=60)
            report.setdefault("regression_checks", []).append({
                "command": command, "passed": result.returncode == 0,
                "output": (result.stdout + result.stderr)[-8000:]})
            if result.returncode:
                raise RuntimeError(result.stdout+result.stderr)
        report["offline_inference"] = offline_inference(args.backend)
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print("PASS" if report["passed"] else "FAIL", args.output)
    if not report["passed"]:
        print(report["error"], file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
