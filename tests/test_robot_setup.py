# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Host-side installer guards; these do not establish ARM/GPU compatibility."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import mock_open, patch
import runpy

ROOT = Path(__file__).resolve().parents[1]


class RobotSetupTests(unittest.TestCase):
    def run_script(self, folder, architecture, script, *args, extra_env=None):
        commands = folder/"bin"
        commands.mkdir(exist_ok=True)
        uname = commands/"uname"
        uname.write_text(f"#!/bin/sh\nprintf '%s\\n' '{architecture}'\n")
        uname.chmod(0o755)
        env = dict(os.environ, PATH=f"{commands}:{os.environ['PATH']}")
        for key in ("ANCHOR_PYTHON", "TensorRT_ROOT", "CUDAToolkit_ROOT", "LD_LIBRARY_PATH",
                    "PICO_WHEELHOUSE", "ONBOARD_WHEELHOUSE", "SIM_WHEELHOUSE", "CYCLONEDDS_HOME"):
            env.pop(key, None)
        env.update(extra_env or {})
        return subprocess.run(["bash", str(ROOT/script), *args], cwd=ROOT,
                              env=env, text=True, capture_output=True, timeout=15)

    def test_pc_installer_refuses_arm_before_installing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_script(Path(tmp), "aarch64", "scripts/setup.sh")
            self.assertEqual(result.returncode, 2)
            self.assertIn("setup_robot.sh", result.stderr)

    def test_robot_installer_refuses_x86(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_script(Path(tmp), "x86_64", "scripts/setup_robot.sh", "--check")
            self.assertEqual(result.returncode, 2)
            self.assertIn("aarch64", result.stderr)

    def test_sim_and_check_options_combine_without_installing(self):
        with tempfile.TemporaryDirectory() as tmp:
            for args in (("--with-sim", "--check"), ("--check", "--with-sim")):
                result = self.run_script(Path(tmp), "x86_64", "scripts/setup_robot.sh", *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("requires Jetson Orin aarch64", result.stderr)

    def test_orin_tensorrt_versions_before_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"include").mkdir()
            for major, minor, supported in ((10, 3, True), (10, 7, True), (10, 2, False), (11, 3, False)):
                with self.subTest(major=major, minor=minor):
                    (root/"include/NvInferVersion.h").write_text(
                        f"#define NV_TENSORRT_MAJOR {major}\n#define NV_TENSORRT_MINOR {minor}\n")
                    result = self.run_script(root, "aarch64", "scripts/setup_robot.sh", "--check",
                        extra_env={"TensorRT_ROOT": str(root), "CUDAToolkit_ROOT": str(root/"missing-cuda")})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Missing CUDA headers" if supported else "requires TensorRT 10.3 or 10.7",
                                  result.stderr)

    def test_without_pico_preflight_does_not_require_service(self):
        # Execute the real Python preflight with minimal ARM SDK fixtures, without
        # an XRoboToolkit service. Version checks remain active in both modes.
        script = (ROOT / "scripts/setup_robot.sh").read_text()
        preflight = script.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trt, cuda, ort = root / "trt", root / "cuda", root / "ort"
            for parent in (trt / "include", cuda / "include", ort / "include", trt / "lib", cuda / "lib64", ort / "lib"):
                parent.mkdir(parents=True)
            (trt / "include/NvInferVersion.h").write_text("#define NV_TENSORRT_MAJOR 10\n#define NV_TENSORRT_MINOR 3\n")
            (cuda / "include/cuda_runtime.h").touch()
            (ort / "include/onnxruntime_cxx_api.h").touch()
            (ort / "VERSION_NUMBER").write_text("1.16.3")
            header = bytearray(64)
            header[:6] = b"\x7fELF\x02\x01"
            header[18:20] = (183).to_bytes(2, "little")
            for binary in (ort / "lib/libonnxruntime.so.1.16.3", cuda / "lib64/libcudart.so",
                           *(trt / "lib" / name for name in ("libnvinfer.so", "libnvinfer_plugin.so", "libnvonnxparser.so"))):
                binary.write_bytes(header)
            original_is_file = Path.is_file
            def is_file(path):
                return False if str(path) == "/opt/apps/roboticsservice/RoboticsServiceProcess" else original_is_file(path)
            with patch.dict(os.environ, {"TensorRT_ROOT": str(trt), "CUDAToolkit_ROOT": str(cuda), "onnxruntime_ROOT": str(ort)}), \
                 patch.object(sys, "version_info", (3, 10, 0)), patch.object(Path, "is_file", is_file):
                with patch.object(sys, "argv", ["-", "false", str(root), "false"]):
                    exec(compile(preflight, "setup_robot_preflight", "exec"), {})
                with patch.object(sys, "argv", ["-", "false", str(root), "true"]):
                    with self.assertRaisesRegex(SystemExit, "Missing XRoboToolkit"):
                        exec(compile(preflight, "setup_robot_preflight", "exec"), {})

    def test_native_tensorrt_guard_keeps_exact_runtime_matching(self):
        # Compile the real guard against a stub library API, without CUDA or ARM hardware.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"NvInferRuntime.h").write_text(
                "#define NV_TENSORRT_VERSION (NV_TENSORRT_MAJOR*10000+NV_TENSORRT_MINOR*100+NV_TENSORRT_PATCH)\n"
                "inline int loaded_version;\ninline int getInferLibVersion(){return loaded_version;}\n")
            header = ROOT/"deploy/src/g1/g1_deploy_onnx_ref/include/runtime_version.hpp"
            (root/"test.cpp").write_text(
                '#include <stdexcept>\n#include <cstdlib>\n'
                '#undef __aarch64__\n#if TEST_GUARD_ARM\n#define __aarch64__ 1\n#endif\n'
                f'#include "{header}"\n'
                'int main(int argc,char** argv){loaded_version=std::atoi(argv[1]);'
                'try {ValidateTensorRTRuntime(); return 0;} catch(const std::runtime_error&){return 1;}}\n')
            for arm, major, minor, supported in ((True,10,3,True), (True,10,7,True),
                    (True,10,2,False), (True,11,3,False), (False,10,13,True), (False,10,3,True), (False,10,2,False)):
                with self.subTest(arm=arm, major=major, minor=minor):
                    command = ['c++','-std=c++17','-I',str(root),f'-DNV_TENSORRT_MAJOR={major}',
                               f'-DNV_TENSORRT_MINOR={minor}','-DNV_TENSORRT_PATCH=0']
                    command += [f'-DTEST_GUARD_ARM={int(arm)}']
                    subprocess.run(command+[str(root/'test.cpp'),'-o',str(root/'test')], check=True, capture_output=True)
                    version = major*10000 + minor*100
                    for loaded in (version, version+1, version+100):
                        result = subprocess.run([str(root/'test'),str(loaded)])
                        self.assertEqual(result.returncode == 0, supported and loaded == version)

    def test_cmake_tensorrt_guard(self):
        # Configure the actual version-check block without CUDA/DDS dependencies.
        cmake = (ROOT/'deploy/CMakeLists.txt').read_text()
        guard = cmake[cmake.index('include(CheckCXXSourceCompiles)'):cmake.index('find_package(Threads REQUIRED)')]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'CMakeLists.txt').write_text(
                'cmake_minimum_required(VERSION 3.14)\nproject(version_guard CXX)\n'
                'set(CMAKE_SYSTEM_PROCESSOR "${TEST_ARCH}")\n'
                'set(TensorRT_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}")\n' + guard)
            for arch, major, minor, supported in (('aarch64',10,3,True), ('aarch64',10,7,True),
                    ('aarch64',10,2,False), ('arm64',10,3,True), ('aarch64',11,3,False),
                    ('x86_64',10,13,True), ('x86_64',10,3,True), ('x86_64',10,2,False)):
                with self.subTest(arch=arch, major=major, minor=minor):
                    (root/'NvInferVersion.h').write_text(
                        f'#define NV_TENSORRT_MAJOR {major}\n#define NV_TENSORRT_MINOR {minor}\n')
                    build = root/f'build-{arch}-{major}-{minor}'
                    result = subprocess.run(['cmake','-S',str(root),'-B',str(build),f'-DTEST_ARCH={arch}'],
                                            text=True, capture_output=True)
                    self.assertEqual(result.returncode == 0, supported, result.stdout + result.stderr)

    def test_robot_wrapper_uses_local_python_and_arm_libraries(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            project = folder/"release"
            (project/".venv/bin").mkdir(parents=True)
            (project/".venv/bin/python").symlink_to(sys.executable)
            (project/".deps/tensorrt/lib").mkdir(parents=True)
            shutil.copyfile(ROOT/"run.sh", project/"run.sh")
            for override in (None, str(folder/"custom-sdk"), "/usr"):
                result = self.run_script(folder, "aarch64", str(project/"run.sh"), "-c",
                    "import os,sys,json; print(json.dumps([sys.executable,os.environ['LD_LIBRARY_PATH'],os.environ['TensorRT_ROOT']]))",
                    extra_env={**({"TensorRT_ROOT": override} if override else {}),
                               "LD_LIBRARY_PATH": "/opt/custom/lib:/usr/lib/aarch64-linux-gnu:/usr/lib"})
                self.assertEqual(result.returncode, 0, result.stderr)
                interpreter, libraries, sdk = json.loads(result.stdout)
                self.assertEqual(interpreter, str(project/".venv/bin/python"))
                self.assertEqual(sdk, override or str(project/".deps/tensorrt"))
                self.assertIn("onnxruntime-linux-aarch64-1.16.3/lib", libraries)
                self.assertNotIn("onnxruntime-linux-x64", libraries)
                self.assertNotIn(".deps/cuda12", libraries)
                self.assertIn("/opt/custom/lib", libraries.split(":"))
                self.assertNotIn("/usr/lib/aarch64-linux-gnu", libraries.split(":"))
                self.assertNotIn("/usr/lib", libraries.split(":"))

    def test_onboard_lock_pins_cpu_torch_without_pc_cuda_packages(self):
        pins = [line.strip() for line in (ROOT/"requirements-onboard.lock").read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        self.assertIn("torch==2.14.0+cpu", pins)
        self.assertTrue(all("==" in line for line in pins))
        self.assertFalse(any(line.lower().startswith(("nvidia-", "cuda-", "triton", "mujoco"))
                             for line in pins))

    def test_sim_lock_matches_validated_physics_and_unitree_video_is_optional(self):
        def pins(path):
            return dict(line.split("==") for line in path.read_text().splitlines()
                        if line and not line.startswith("#"))
        sim = pins(ROOT/"requirements-onboard-sim.lock")
        self.assertEqual(sim["mujoco"], pins(ROOT/"requirements.lock")["mujoco"])
        self.assertEqual(sim["msgpack"], pins(ROOT/"requirements.lock")["msgpack"])
        self.assertNotIn("torch", sim)
        self.assertNotIn("opencv-python", sim)
        old_cwd = Path.cwd()
        try:
            os.chdir(ROOT/"external_dependencies/unitree_sdk2_python")
            with patch("setuptools.setup") as setup, \
                 patch("setuptools.find_namespace_packages", return_value=[]), \
                 patch("builtins.open", mock_open(read_data="Unitree SDK")):
                runpy.run_path("setup.py")
            self.assertEqual(setup.call_args.kwargs["install_requires"], ["cyclonedds==0.10.2", "numpy"])
            self.assertEqual(setup.call_args.kwargs["extras_require"]["video"], ["opencv-python"])
        finally:
            os.chdir(old_cwd)

    def test_with_sim_installs_offline_and_builds_dds_against_arm_prefix(self):
        # Exercise the real shell branching with inert Python/build executables.
        # No installer command touches this checkout, hardware or the network.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            project = folder/"release"
            (project/"scripts").mkdir(parents=True)
            (project/".venv/bin").mkdir(parents=True)
            log = folder/"commands.jsonl"
            python = project/".venv/bin/python"
            python.write_text("#!/usr/bin/python3\nimport json,os,sys\n"
                              "body=sys.stdin.read() if sys.argv[1:2]==['-'] else ''\n"
                              "with open(os.environ['SETUP_TEST_LOG'],'a') as f:\n"
                              " f.write(json.dumps({'args':sys.argv[1:],'body':body,'cyclone':os.environ.get('CYCLONEDDS_HOME'),'gl':os.environ.get('MUJOCO_GL')})+'\\n')\n"
                              "if sys.argv[1:]==['-m','pybind11','--cmakedir']: print('/unused/pybind11')\n")
            python.chmod(0o755)
            installer = project/"scripts/setup_robot.sh"
            installer.write_text((ROOT/"scripts/setup_robot.sh").read_text().replace("/usr/bin/python3", str(python)))
            (project/"run.sh").write_text(f'#!/bin/sh\nexec "{python}" "$@"\n')
            (project/"run.sh").chmod(0o755)
            (project/"scripts/build_cpp.sh").write_text("exit 0\n")
            target = project/"deploy/target/release/anchor_g1_controller"
            target.parent.mkdir(parents=True)
            target.write_text("#!/bin/sh\nexit 0\n"); target.chmod(0o755)
            commands = folder/"bin"; commands.mkdir()
            (commands/"ctest").write_text("#!/bin/sh\nexit 0\n"); (commands/"ctest").chmod(0o755)
            for name in ("pico-wheels", "sim-wheels"):
                wheels = folder/"dependencies"/name; wheels.mkdir(parents=True)
                (wheels/"marker").write_bytes(b"")
                (wheels/"SHA256SUMS").write_text("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  marker\n")
            result = self.run_script(folder, "aarch64", str(installer), "--with-sim", "--check",
                                     extra_env={"SETUP_TEST_LOG": str(log)})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(log.read_text().splitlines()), 1, "--check stops after preflight")
            log.unlink()
            result = self.run_script(folder, "aarch64", str(installer), "--with-sim",
                                     extra_env={"SETUP_TEST_LOG": str(log)})
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            sim = next(row for row in rows if str(project/"requirements-onboard-sim.lock") in row["args"])
            self.assertIn("--no-index", sim["args"])
            self.assertIn(folder/"dependencies/sim-wheels", [Path(arg).resolve() for arg in sim["args"]])
            sdk = next(row for row in rows if str(project/"external_dependencies/cyclonedds_python") in row["args"])
            self.assertIn("--no-build-isolation", sdk["args"])
            self.assertIn("--no-deps", sdk["args"])
            self.assertEqual(sdk["cyclone"], str(project/".deps/cyclonedds-aarch64"))
            self.assertEqual(os.readlink(project/".deps/cyclonedds-aarch64/lib"),
                             str(project/"deploy/thirdparty/unitree_sdk2/thirdparty/lib/aarch64"))
            physics = next(row for row in rows if "mujoco.mj_step" in row["body"])
            self.assertEqual(physics["gl"], "disable")
            self.assertNotIn("ChannelFactoryInitialize(", physics["body"])
            log.unlink()
            result = self.run_script(folder, "aarch64", str(installer),
                                     extra_env={"SETUP_TEST_LOG": str(log)})
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertFalse(any("requirements-onboard-sim.lock" in " ".join(row["args"]) for row in rows))
            self.assertFalse(any(row["cyclone"] for row in rows))
            log.unlink()
            result = self.run_script(folder, "aarch64", str(installer), "--without-pico",
                                     extra_env={"SETUP_TEST_LOG": str(log)})
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(rows[0]["args"][-1], "false")
            self.assertFalse(any("XRoboToolkit-PC-Service" in " ".join(row["args"]) for row in rows))
            self.assertTrue(any("validate_feedback_engine.py" in " ".join(row["args"]) for row in rows))
            log.unlink()
            result = self.run_script(folder, "aarch64", str(installer), "--with-sim",
                extra_env={"SETUP_TEST_LOG": str(log), "SIM_WHEELHOUSE": str(folder/"missing")})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing simulation wheelhouse", result.stderr)
            self.assertEqual(len(log.read_text().splitlines()), 1, "missing wheels must fail before installing")

    def test_headless_import_does_not_require_pc_video_or_retarget_packages(self):
        code = """import importlib.abc, sys
class BlockPCPackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'cv2','MocapApi','dex_retargeting','pinocchio','matplotlib','xrobotoolkit_sdk'}:
            raise ImportError('Unexpected headless dependency: '+fullname)
sys.meta_path.insert(0, BlockPCPackages())
from deploy.scripts import run_sim_loop
from unitree_sdk2py.utils.crc import CRC
import glfw
assert glfw._glfw is not None
"""
        env = dict(os.environ, MUJOCO_GL="disable")
        result = subprocess.run([str(ROOT/"run.sh"), "-c", code], cwd=ROOT,
                                env=env, text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
