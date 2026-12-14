# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Short real CPU rollouts; numerical failures and GUI exits must fail closed."""
from contextlib import ExitStack, nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sim2sim as sim


class TimingTests(unittest.TestCase):
    def test_rates_include_bookkeeping_and_unfinished_tick_time(self):
        # Completed samples sum to .06 s; the loop also spent .01 s on
        # bookkeeping and .02 s in a failed partial tick. Count only two ticks.
        result = sim.summarize_timings({"tick": [.02, .04], "work": [.02, .03]}, 50, .09)
        self.assertEqual(result["completed_ticks"], 2)
        self.assertEqual(result["budget_ms"], 20)
        self.assertEqual(result["work_over_budget_ticks"], 1)
        self.assertEqual(result["playback_loop_elapsed_s"], .09)
        self.assertEqual(result["completed_simulation_s"], .04)
        self.assertEqual(result["rate_basis"], "completed_ticks / playback_loop_elapsed_s")
        self.assertAlmostEqual(result["effective_policy_hz"], 2/.09)
        self.assertAlmostEqual(result["simulation_to_wall_ratio"], .04/.09)
        self.assertAlmostEqual(result["stages"]["tick"]["mean_ms"], 30)
        self.assertEqual(result["stages"]["tick"]["max_ms"], 40)

    def test_empty_timing_has_no_fabricated_rate(self):
        for elapsed in (0., .015):
            result = sim.summarize_timings({"tick": [], "work": []}, 50, elapsed)
            self.assertEqual(result["completed_ticks"], 0)
            self.assertEqual(result["completed_simulation_s"], 0)
            self.assertEqual(result["playback_loop_elapsed_s"], elapsed)
            self.assertNotIn("effective_policy_hz", result)
            self.assertNotIn("simulation_to_wall_ratio", result)


class CollectionIdentityTests(unittest.TestCase):
    def test_stream_uses_selected_model_for_both_checkpoint_layouts(self):
        from deploy.utils.data_collection.sim_collection import SimulationCollectionStream
        from deploy.scripts.model_runtime_defaults import contract_path
        model = sim.mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody>' + ''.join(
                f'<body><joint name="j{i}"/><geom size=".01"/></body>' for i in range(30)
            ) + '</worldbody></mujoco>')
        engine = {key: list(range(29)) for key in
                  ("default_angles", "action_scale", "kp", "kd", "mujoco_to_isaaclab", "isaaclab_to_mujoco")}
        engine.update(deployment_contract="anchor_feedback_v1", backend="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fk = root / "_assets/feedback_fk/g1_29dof_validated_v1.xml"
            fk.parent.mkdir(parents=True)
            fk.write_text("fixture FK")
            config = root / "runtime.yaml"
            config.write_text("selected runtime config")
            for directory_layout in (False, True):
                with self.subTest(directory_layout=directory_layout):
                    checkpoint = root / ("selected_model" if directory_layout else "custom_step_123")
                    if directory_layout:
                        checkpoint.mkdir()
                    policy = {"checkpoint": checkpoint}
                    for role in ("encoder", "decoder"):
                        path = (checkpoint / f"{role}.onnx" if directory_layout
                                else Path(str(checkpoint) + f"_{role}.onnx"))
                        path.write_text(f"{role} {directory_layout}")
                        policy[role] = path
                    contract_path(checkpoint).write_text(f"contract {directory_layout}")
                    output = root / f"stream_{directory_layout}.jsonl"
                    stream = SimulationCollectionStream(output, root, model, engine, config,
                                                        "reference", "global", "0"*64, policy)
                    stream.close()
                    recorded = json.loads(output.read_text())["data"]
                    for role in ("encoder", "decoder"):
                        self.assertEqual(recorded[f"feedback_{role}_onnx_sha256"], sim.digest(policy[role]))
                    self.assertEqual(recorded["feedback_contract_sha256"], sim.digest(contract_path(checkpoint)))
                    self.assertEqual(recorded["encoder_file"], str(policy["encoder"]))


class DDSLoopTimingTests(unittest.TestCase):
    def run_loop(self, work, oversleep=0.):
        from deploy.utils.mujoco_sim import base_sim

        clock = SimpleNamespace(now=0.)
        starts, sleeps, closed = [], [], []
        loop = SimpleNamespace(_running=True, sim_dt=.005, viewer_dt=.005,
                               reward_dt=.02, image_dt=.03, redis_client=None)

        def step():
            starts.append(clock.now)
            if len(starts) == len(work):
                loop._running = False

        def render():
            clock.now += work[len(starts)-1]

        def sleep(seconds):
            self.assertGreater(seconds, 0)
            sleeps.append(seconds)
            clock.now += seconds + oversleep

        loop.sim_env = SimpleNamespace(viewer=None, sim_step=step, update_viewer=render,
                                       update_reward=lambda: None, update_render_caches=lambda: None)
        loop.close = lambda: closed.append(True)
        fake_time = SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now, sleep=sleep)
        with patch.object(base_sim, "time", fake_time):
            base_sim.BaseSimulator.start(loop)
        self.assertEqual(len(starts), len(work), "Scheduling must not add or skip physics steps")
        self.assertEqual(closed, [True])
        return starts, sleeps, clock.now

    def test_normal_steps_keep_the_200hz_timeline(self):
        starts, _, elapsed = self.run_loop([.001]*10)
        np.testing.assert_allclose(starts, np.arange(10)*.005, atol=1e-12)
        self.assertAlmostEqual(elapsed, .05)

    def test_sleep_overshoot_does_not_accumulate(self):
        starts, _, elapsed = self.run_loop([.001]*10, oversleep=.001)
        self.assertAlmostEqual(starts[-1], .046)
        self.assertAlmostEqual(elapsed, .051)

    def test_short_render_stall_recovers_without_changing_physics_steps(self):
        starts, _, elapsed = self.run_loop([.012]+[.001]*7)
        self.assertAlmostEqual(starts[3], .015)
        self.assertAlmostEqual(elapsed, .04)

    def test_long_pause_drops_backlog_instead_of_rushing_many_steps(self):
        starts, _, elapsed = self.run_loop([.001, 1.]+[.001]*8)
        self.assertAlmostEqual(starts[2], 1.005)
        np.testing.assert_allclose(np.diff(starts[2:]), .005, atol=1e-12)
        self.assertAlmostEqual(elapsed, 1.045)


@unittest.skipUnless((ROOT / "deploy/target/release/anchor_offline_policy").is_file(),
                     "Build the CPU adapter first: scripts/build_cpp.sh cpu")
class RolloutTests(unittest.TestCase):
    def rollout(self, *, corrupt=False, close_viewer=False, fail_physics=False, isaac=False, fail_cpp_close=False,
                export_mode=None, default_track=False):
        children, validation_steps = [], []
        physics_steps = 0
        real_session, real_step, real_popen = sim.ort.InferenceSession, sim.mujoco.mj_step, sim.subprocess.Popen

        def step(*args, **kwargs):
            nonlocal physics_steps
            real_step(*args, **kwargs)
            physics_steps += 1
            if fail_physics and physics_steps == 5:
                raise RuntimeError("Injected incomplete physics tick")

        def session(path, *args, **kwargs):
            actual = real_session(path, *args, **kwargs)

            def run(*args, **kwargs):
                validation_steps.append(physics_steps)
                values = actual.run(*args, **kwargs)
                if corrupt and "decoder" in str(path):
                    values[0] = values[0].copy()
                    values[0][0, 0] += .01
                return values
            return SimpleNamespace(run=run, get_outputs=actual.get_outputs)

        def spawn(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            if fail_cpp_close:
                original = child.stdin

                def close_broken_input():
                    original.close()
                    raise BrokenPipeError("Injected C++ input close failure")

                child.stdin = SimpleNamespace(write=original.write, flush=original.flush,
                                              close=close_broken_input, closed=False)
            children.append(child)
            return child

        def launch(model, data, **kwargs):
            running = iter((True, False))
            viewer = SimpleNamespace(m=model, cam=sim.mujoco.MjvCamera(),
                                     user_scn=sim.mujoco.MjvScene(model, maxgeom=8),
                                     lock=nullcontext, sync=lambda **kwargs: None,
                                     is_running=lambda: next(running, False))
            viewer.close = lambda: setattr(viewer, "m", None)
            return viewer

        with tempfile.TemporaryDirectory(prefix="anchor-sim2sim-test-") as tmp, ExitStack() as stack:
            folder = Path(tmp)
            track, output = folder / "synthetic.npz", folder / "result"
            if default_track:
                stack.enter_context(patch.object(sim, "default_track", return_value=track))
            # Legal stationary VR-5 input; no personal recording is required.
            pose = [[0, 0, .8], [.2, .2, 1], [.2, -.2, 1], [0, .1, .08], [0, -.1, .08]]
            np.savez(track, position=np.tile(pose, (12, 1, 1)),
                     quaternion=np.tile([1., 0, 0, 0], (12, 5, 1)), fps=50.)
            argv = ["sim2sim.py", *([] if default_track else [str(track)]),
                    "--output", str(output), "--settle-seconds", "0"]
            exported = []
            if export_mode:
                real_is_file = Path.is_file
                collection_python = ROOT / ".venv_collect/bin/python"
                stack.enter_context(patch.object(Path, "is_file", lambda path:
                    path == collection_python or real_is_file(path)))
                argv += ["--lerobot-output", str(folder / "dataset"), "--task", "test motion", "--episode-seconds", "1"]
                real_run = sim.subprocess.run

                def export_or_run(command, *args, **kwargs):
                    if command[0] == str(ROOT / "run_collection.sh"):
                        exported.append(command)
                        self.assertEqual(command[1:3], [str(ROOT / "scripts/export_sim2sim.py"), str(output)])
                        self.assertIn("test motion", command)
                        if export_mode == "fail":
                            raise sim.subprocess.CalledProcessError(23, command)
                        return sim.subprocess.CompletedProcess(command, 0)
                    return real_run(command, *args, **kwargs)

                stack.enter_context(patch.object(sim.subprocess, "run", side_effect=export_or_run))
            if isaac:
                asset = folder / "fixture.usda"
                asset.write_text("fixture handled by fake bridge")
                argv += ["--simulator", "isaacsim", "--isaac-python", sys.executable,
                         "--isaac-asset", str(asset), "--frame", "relocate", "--error-source", "reference"]
                closed = []

                class FakeBridge:
                    def __init__(self, python, output, config):
                        self.initial = dict(simulator="isaacsim", physics_hz=200, physics_steps=0, time=0.,
                                            qpos=config["qpos"], qvel=[0]*35, torque=[0]*29)

                    def step(self, target, kp, kd, data):
                        nonlocal physics_steps
                        # This fixture checks dispatch/lifecycle, not PhysX accuracy.
                        physics_steps += 4
                        data.time += .02
                        if fail_physics:
                            raise RuntimeError("Injected Isaac worker failure")

                    def close(self):
                        closed.append(True)

                stack.enter_context(patch.object(sim, "IsaacBridge", FakeBridge))
                stack.enter_context(patch.object(sim.mujoco, "mj_step", side_effect=AssertionError("MuJoCo stepped on Isaac path")))
            if close_viewer:
                argv.append("--viewer")
                import mujoco.viewer
                stack.enter_context(patch.object(mujoco.viewer, "launch_passive", side_effect=launch))
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(patch.object(sim.ort, "InferenceSession", side_effect=session))
            if not isaac:
                stack.enter_context(patch.object(sim.mujoco, "mj_step", side_effect=step))
            stack.enter_context(patch.object(sim.subprocess, "Popen", side_effect=spawn))
            try:
                with redirect_stdout(io.StringIO()):
                    code = sim.main()
                self.assertEqual(len(children), 1)
                self.assertEqual(children[0].poll(), 0, "C++ adapter must exit on EOF, including failure paths")
                report = json.loads((output / "acceptance.json").read_text())
                self.assertEqual(report["trace_schema"], "anchor_sim2sim_trace_v2")
                self.assertEqual(report["trace_sha256"], sim.digest(output / "trace.npz"))
                self.assertEqual(len(set(report["joint_names"])), 29)
                with np.load(output / "trace.npz", allow_pickle=False) as trace:
                    samples = len(trace["qpos"])
                    self.assertEqual(trace["q_target"].shape, (samples, 29))
                    self.assertEqual(trace["state_torque"].shape, (samples, 29))
                    self.assertEqual(trace["simulation_time_ns"].dtype, np.int64)
                    self.assertEqual(trace["control_tick"].dtype, np.int64)
                    np.testing.assert_array_equal(trace["control_tick"], np.arange(samples))
                    np.testing.assert_array_equal(trace["simulation_time_ns"], np.arange(samples)*20_000_000)
                    np.testing.assert_array_equal(trace["state_torque"][0], np.zeros(29))
                    if samples > 1:
                        np.testing.assert_array_equal(trace["state_torque"][1:], trace["torque"][:samples-1])
                if export_mode:
                    self.assertEqual(len(exported), int(report["passed"]))
                    receipt = output / "collection_export.json"
                    self.assertEqual(receipt.exists(), report["passed"])
                    if report["passed"]:
                        exported_report = json.loads(receipt.read_text())
                        self.assertEqual(exported_report["passed"], export_mode != "fail")
                        self.assertEqual(exported_report["source_trace_sha256"], report["trace_sha256"])
                        self.assertEqual(exported_report["source_receipt_sha256"], sim.digest(output / "acceptance.json"))
                if isaac:
                    self.assertEqual(closed, [True])
                return code, report, validation_steps
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=5)
                    child.stdout.close()

    def test_deferred_validation_keeps_sampling_and_rejects_bias(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt):
                code, report, steps = self.rollout(corrupt=corrupt)
                self.assertEqual(report["completed_ticks"], 12)
                self.assertEqual(steps, [48] * 6, "tick 0/10 each require three checks after all physics steps")
                self.assertEqual(report["numeric_validation"]["samples"], 2)
                self.assertEqual(report["numeric_validation"]["placement"], "after_simulation")
                self.assertEqual(report["numeric_atol"], 1e-4)
                self.assertEqual(code, int(corrupt))
                self.assertEqual(report["passed"], not corrupt)
                if corrupt:
                    self.assertIn("numerical mismatch", report["error"])
                    self.assertGreater(report["numeric_max_abs_error"]["fixed_token_action"], 1e-4)

    def test_omitted_track_replays_default_motion(self):
        code, report, steps = self.rollout(default_track=True)
        self.assertEqual(code, 0)
        self.assertTrue(report["passed"])
        self.assertEqual(report["reference_frame"], "global")
        self.assertEqual(report["completed_motion_ticks"], 12)
        self.assertEqual(steps, [48] * 6)

    def test_early_viewer_close_fails_and_reaps_cpp(self):
        for partial_tick in (False, True):
            with self.subTest(partial_tick=partial_tick):
                code, report, steps = self.rollout(close_viewer=not partial_tick,
                                                  fail_physics=partial_tick)
                self.assertEqual(code, 1)
                self.assertFalse(report["passed"])
                self.assertEqual(report["completed_ticks"], 1)
                self.assertEqual(report["completed_motion_ticks"], 1)
                self.assertEqual(report["recorded_state_samples"], 2 if partial_tick else 1)
                timing = report["timing"]
                self.assertEqual(timing["completed_ticks"], 1)
                self.assertAlmostEqual(timing["effective_policy_hz"],
                                       1/timing["playback_loop_elapsed_s"])
                self.assertGreaterEqual(timing["playback_loop_elapsed_s"],
                                        timing["stages"]["tick"]["mean_ms"]/1000)
                expected = ("Injected incomplete physics tick" if partial_tick else
                            "Viewer closed before the full motion completed")
                self.assertIn(expected, report["error"])
                self.assertEqual(steps, [])

    def test_isaac_dispatch_preserves_cpp_modes_and_failure_cleanup(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                code, report, steps = self.rollout(isaac=True, fail_physics=fail)
                self.assertEqual(code, int(fail))
                self.assertEqual(report["simulator"], "isaacsim")
                self.assertEqual(report["reference_frame"], "relocate")
                self.assertEqual(report["engine"]["error_source"], "reference")
                self.assertEqual(report["completed_ticks"], 0 if fail else 12)
                self.assertEqual(steps, [] if fail else [48]*6)
                if fail:
                    self.assertIn("Injected Isaac worker failure", report["error"])

    def test_broken_cpp_input_close_retains_receipt_and_original_failure(self):
        code, report, _ = self.rollout(fail_cpp_close=True, corrupt=True)
        self.assertEqual(code, 1)
        self.assertFalse(report["passed"])
        self.assertIn("numerical mismatch", report["error"])

    def test_dataset_export_requires_simulation_pass_and_propagates_export_failure(self):
        for corrupt, mode in ((False, "ok"), (False, "fail"), (True, "ok")):
            with self.subTest(corrupt=corrupt, mode=mode):
                code, report, _ = self.rollout(corrupt=corrupt, export_mode=mode)
                self.assertEqual(code, int(corrupt or mode == "fail"))
                self.assertEqual(report["passed"], not corrupt)


if __name__ == "__main__":
    unittest.main()
