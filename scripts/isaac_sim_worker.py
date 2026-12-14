#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Isaac Sim 5.1 physics worker; launch through sim2sim.py, not run.sh directly."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
import socket
import traceback
import xml.etree.ElementTree as ET

import numpy as np

from isaac_bridge import JsonSocket, joint_indices, rotation_matrix


def isaac_version():
    try:
        version = importlib.metadata.version("isaacsim")
    except importlib.metadata.PackageNotFoundError:
        # Standalone python.sh exposes python_packages/isaacsim without wheel metadata.
        spec = importlib.util.find_spec("isaacsim")
        if spec is None or not spec.origin:
            raise RuntimeError("Cannot locate the Isaac Sim installation")
        package = Path(spec.origin).resolve().parent
        root = package.parent.parent if package.parent.name == "python_packages" else package
        try:
            version = (root / "VERSION").read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError) as error:
            raise RuntimeError(f"Cannot read Isaac Sim version from {root / 'VERSION'}") from error
    if not version.startswith("5.1."):
        raise RuntimeError(f"This adapter targets Isaac Sim 5.1; found {version}")
    return version


def vector(value, width, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (width,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {width} finite values for {name}")
    return result


def link_imu(transform, velocity, com, previous_linear=None):
    """PhysX COM/world velocity to an IMU at the link origin, in local axes."""
    pose = vector(transform, 7, "link transform")
    velocity = vector(velocity, 6, "link velocity")
    quaternion = pose[[6, 3, 4, 5]]  # Tensor API is XYZW; the deployment uses WXYZ.
    rotation = rotation_matrix(quaternion)
    linear = velocity[:3] - np.cross(velocity[3:], rotation @ vector(com, 3, "link COM"))
    acceleration = np.zeros(3) if previous_linear is None else (linear-previous_linear)/.005
    proper = rotation.T @ (acceleration - np.array([0., 0., -9.81]))
    return quaternion, rotation.T @ velocity[3:], proper, linear


def prepare_urdf(source, output):
    """Resolve meshes in an output-only copy, including ROS package:// paths."""
    source = Path(source).resolve(strict=True)
    tree = ET.parse(source)
    hashes = {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}
    for mesh in tree.findall(".//mesh"):
        filename = mesh.attrib["filename"]
        if filename.startswith("package://"):
            package, relative = filename[len("package://"):].split("/", 1)
            root = next((p for p in source.parents if p.name == package), None)
            if root is None:
                raise ValueError(f"Cannot resolve mesh package {package} relative to {source}")
            path = root / relative
        else:
            path = source.parent / filename
        path = path.resolve(strict=True)
        mesh.set("filename", str(path))
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return hashes


def motor_properties(names):
    """G1_MODEL_BRAINCO_CFG rotor inertia and speed limits, in requested order."""
    values = []
    for name in names:
        if any(part in name for part in ("hip_pitch", "hip_roll", "knee")):
            values.append((.025101925, 20.))
        elif "hip_yaw" in name or name == "waist_yaw_joint":
            values.append((.010177520, 32.))
        elif "ankle" in name or name in ("waist_roll_joint", "waist_pitch_joint"):
            values.append((2*.003609725, 37.))
        elif "wrist_pitch" in name or "wrist_yaw" in name:
            values.append((.00425, 22.))
        else:
            values.append((.003609725, 37.))
    return np.asarray(values).T


class Physics:
    def __init__(self, config, app, version):
        # These imports must follow SimulationApp construction.
        import omni.kit.commands
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.utils.stage import add_reference_to_stage
        from pxr import Usd, UsdGeom, UsdUtils, Sdf, UsdPhysics, UsdLux, PhysxSchema

        self.app, self.render, self.steps = app, config["viewer"], 0
        self.live_imu = config.get("live_imu", False)
        if type(self.live_imu) is not bool:
            raise ValueError("live_imu must be a boolean")
        self.limits = np.asarray(config["torque_limits"], dtype=float)
        if (self.limits.shape != (29, 2) or not np.isfinite(self.limits).all()
                or np.any(self.limits[:, 0] >= 0) or np.any(self.limits[:, 1] <= 0)):
            raise ValueError("Invalid hardware-order torque limits")
        self.torque = np.zeros(29)
        self.world = World(physics_dt=.005, rendering_dt=.02, stage_units_in_meters=1., backend="numpy", device="cpu")
        self.world.scene.add_default_ground_plane(static_friction=1., dynamic_friction=1., restitution=0.)
        usd = Path(config["asset"])
        asset_hashes = {str(usd): hashlib.sha256(usd.read_bytes()).hexdigest()}
        if usd.suffix.lower() == ".urdf":
            enable_extension("isaacsim.asset.importer.urdf")
            imported = Path(config["output"]) / "isaac_robot.urdf"
            asset_hashes = prepare_urdf(usd, imported)
            ok, settings = omni.kit.commands.execute("URDFCreateImportConfig")
            if not ok:
                raise RuntimeError("Cannot create Isaac URDF import configuration")
            settings.set_fix_base(False)
            settings.set_import_inertia_tensor(True)
            settings.set_create_physics_scene(False)
            settings.set_make_default_prim(True)
            settings.set_default_drive_type(0)
            settings.set_default_drive_strength(0.)
            settings.set_default_position_drive_damping(0.)
            settings.set_self_collision(True)
            settings.set_merge_fixed_joints(True)
            settings.set_replace_cylinders_with_capsules(True)
            settings.set_distance_scale(1.)
            usd = Path(config["output"]) / "isaac_robot.usd"
            ok, _ = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=str(imported),
                                             import_config=settings, dest_path=str(usd))
            if not ok or not usd.is_file():
                raise RuntimeError("Isaac URDF import failed")
        asset_stage = Usd.Stage.Open(str(usd))
        if (not asset_stage or not np.isclose(UsdGeom.GetStageMetersPerUnit(asset_stage), 1.)
                or UsdGeom.GetStageUpAxis(asset_stage) != "Z"):
            raise ValueError("G1 USD must use metres and Z up")
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd)))
        if unresolved:
            raise ValueError(f"Unresolved USD asset dependencies: {unresolved}")
        for filename in [layer.realPath for layer in layers] + list(assets):
            path = Path(filename).resolve(strict=True)
            asset_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        add_reference_to_stage(usd_path=str(usd), prim_path="/World/G1")
        stage = omni.usd.get_context().get_stage()
        for prim in stage.Traverse():
            if str(prim.GetPath()).startswith("/World/G1/") and prim.IsA(UsdPhysics.FixedJoint):
                joint = UsdPhysics.FixedJoint(prim)
                if not joint.GetBody0Rel().GetTargets() or not joint.GetBody1Rel().GetTargets():
                    raise ValueError("G1 USD must have a floating base, not a joint fixed to the world")
            if str(prim.GetPath()).startswith("/World/G1/") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                props = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                props.CreateDisableGravityAttr(False)
                props.CreateLinearDampingAttr(0.)
                props.CreateAngularDampingAttr(0.)
                props.CreateMaxLinearVelocityAttr(1000.)
                props.CreateMaxAngularVelocityAttr(1000.)
                props.CreateMaxDepenetrationVelocityAttr(1.)
        roots = [str(p.GetPath()) for p in stage.Traverse()
                 if str(p.GetPath()).startswith("/World/G1/") and p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if stage.GetPrimAtPath("/World/G1").HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append("/World/G1")
        if len(roots) != 1:
            raise ValueError(f"Expected one floating G1 articulation, found {roots}")
        light = UsdLux.DomeLight.Define(stage, "/World/Light")
        light.CreateIntensityAttr(800.)
        self.robot = self.world.scene.add(Articulation(roots[0], name="g1"))
        self.world.reset()
        if self.robot.count != 1 or self.robot.body_names[0] != "pelvis":
            raise ValueError("Articulation root must be the G1 pelvis")
        self.indices = joint_indices(self.robot.dof_names, config["joint_names"])
        total_mass = float(np.asarray(self.robot.get_body_masses()).sum())
        self.root_com = vector(self.robot.get_body_coms()[0][0, 0], 3, "root COM")
        self.robot.set_gains(kps=np.zeros((1, 29)), kds=np.zeros((1, 29)))
        armatures, velocities = motor_properties(config["joint_names"])
        self.robot.set_armatures(armatures[None], joint_indices=self.indices)
        self.robot.set_max_joint_velocities(velocities[None], joint_indices=self.indices)
        self.robot.set_max_efforts(np.max(np.abs(self.limits), axis=1)[None], joint_indices=self.indices)
        self.robot.set_enabled_self_collisions(np.array([True]))
        self.robot.set_solver_position_iteration_counts(np.array([8]))
        self.robot.set_solver_velocity_iteration_counts(np.array([4]))
        initial = vector(config["qpos"], 36, "initial state")
        rotation_matrix(initial[3:7])
        self.support_pose = initial[:7].copy()
        self.robot.set_world_poses(initial[None, :3], initial[None, 3:7])
        self.robot.set_velocities(np.zeros((1, 6)))
        self.robot.set_joint_positions(initial[None, 7:], joint_indices=self.indices)
        self.robot.set_joint_velocities(np.zeros((1, 29)))
        self.robot.set_joint_efforts(np.zeros((1, 29)))
        if self.live_imu:
            from isaacsim.core.simulation_manager import SimulationManager
            self.refresh_kinematics = SimulationManager.get_physics_sim_view().update_articulations_kinematic
            self.imu_indices = [self.robot.body_names.index(name) for name in ("pelvis", "torso_link")]
            self.imu_coms = np.asarray(self.robot.get_body_coms()[0])[0, self.imu_indices]
            self.previous_imu_linear = self.previous_joint_velocity = None
            self.refresh_kinematics()
            self.update_imu()
        self.metadata = dict(simulator="isaacsim", isaacsim=version,
                             physics_engine="physx", physics_device="cpu", physics_hz=200,
                             articulation_root=roots[0], joint_names=list(self.robot.dof_names),
                             hardware_joint_indices=self.indices.tolist(), total_mass=total_mass,
                             asset=str(usd), asset_sha256=asset_hashes,
                             self_collision=True, drives="zero stiffness/damping; deployment explicit torque PD at 200 Hz",
                             asset_import="G1 BrainCo URDF/USD; PhysX contact dynamics differ from MuJoCo")
        if self.live_imu:
            self.metadata["imu"] = "Pelvis/torso link-origin WXYZ orientation and local angular velocity; proper acceleration R^T*(finite-difference world origin velocity / 5ms - gravity). Initial rest uses zero derivative. Joint ddq is a 5ms velocity difference. Torque is the explicit PD command, not a force sensor."
            self.metadata["startup_support"] = "Explicit root pose/velocity pin while enabled; released before tracking"
        if self.render:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=np.array([2., 2., 1.5]), target=np.array([0., 0., .7]))
            self.world.render()

    def state(self):
        position, quaternion = self.robot.get_world_poses()
        rotation = rotation_matrix(quaternion[0])
        velocity = np.asarray(self.robot.get_velocities())[0]
        # PhysX root velocity is at the COM in world axes. The policy expects
        # pelvis-origin linear velocity and body-frame angular velocity.
        linear = velocity[:3] - np.cross(velocity[3:], rotation @ self.root_com)
        qpos = np.concatenate((position[0], quaternion[0], self.robot.get_joint_positions()[0, self.indices]))
        qvel = np.concatenate((linear, rotation.T @ velocity[3:], self.robot.get_joint_velocities()[0, self.indices]))
        vector(qpos, 36, "physics qpos")
        vector(qvel, 35, "physics qvel")
        result = dict(qpos=qpos.tolist(), qvel=qvel.tolist(), torque=self.torque.tolist(),
                      time=self.steps*.005, physics_steps=self.steps)
        if getattr(self, "live_imu", False):
            result.update(self.imu_state)
        return result

    def update_imu(self):
        transforms = np.asarray(self.robot._physics_view.get_link_transforms())[0, self.imu_indices]
        velocities = np.asarray(self.robot._physics_view.get_link_velocities())[0, self.imu_indices]
        imu = [link_imu(transform, velocity, com,
                        None if self.previous_imu_linear is None else self.previous_imu_linear[index])
               for index, (transform, velocity, com) in enumerate(zip(transforms, velocities, self.imu_coms))]
        dq = self.robot.get_joint_velocities()[0, self.indices].copy()
        ddq = np.zeros(29) if self.previous_joint_velocity is None else (dq-self.previous_joint_velocity)/.005
        self.imu_state = dict(body_ddq=vector(ddq, 29, "joint acceleration").tolist(),
                              base_acceleration=vector(imu[0][2], 3, "base acceleration").tolist(),
                              torso_quaternion=imu[1][0].tolist(), torso_angular_velocity=imu[1][1].tolist(),
                              torso_acceleration=vector(imu[1][2], 3, "torso acceleration").tolist())
        self.previous_joint_velocity = dq
        self.previous_imu_linear = [values[3].copy() for values in imu]

    def pin_support(self):
        self.robot.set_world_poses(self.support_pose[None, :3], self.support_pose[None, 3:7])
        self.robot.set_velocities(np.zeros((1, 6)))
        if getattr(self, "live_imu", False):
            self.refresh_kinematics()

    def step(self, request):
        target, kp, kd = [vector(request[name], 29, name) for name in ("q_target", "kp", "kd")]
        dq_target = vector(request.get("dq_target", np.zeros(29)), 29, "dq_target")
        tau_ff = vector(request.get("tau_ff", np.zeros(29)), 29, "tau_ff")
        substeps, support = request.get("substeps", 4), request.get("support_enabled", False)
        if type(substeps) is not int or substeps not in (1, 4) or type(support) is not bool:
            raise ValueError("Expected 1 or 4 physics substeps and a boolean support flag")
        if np.any(kp < 0) or np.any(kd < 0):
            raise ValueError("PD gains must be nonnegative")
        for _ in range(substeps):
            if not self.app.is_running() or not self.world.is_playing():
                raise RuntimeError("Isaac window closed or physics paused before playback completed")
            if support:
                self.pin_support()
            q = self.robot.get_joint_positions()[0, self.indices]
            dq = self.robot.get_joint_velocities()[0, self.indices]
            self.torque = np.clip(tau_ff + kp*(target-q) + kd*(dq_target-dq), self.limits[:, 0], self.limits[:, 1])
            vector(self.torque, 29, "PD torque")
            self.robot.set_joint_efforts(self.torque[None], joint_indices=self.indices)
            self.world.step(render=False)
            self.steps += 1
            if support:
                self.pin_support()
            if getattr(self, "live_imu", False):
                self.update_imu()
        if self.render and self.steps % 4 == 0:
            self.world.render()
        return self.state()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket-fd", type=int, required=True)
    args = parser.parse_args()
    wire = JsonSocket(socket.socket(fileno=args.socket_fd))
    app = None
    try:
        config = wire.receive()
        version = isaac_version()
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": not config["viewer"], "sync_loads": True})
        physics = Physics(config, app, version)
        wire.send(dict(physics.metadata, **physics.state()))
        while True:
            try:
                request = wire.receive(timeout=600)
            except EOFError:
                break
            if request.get("command") != "step":
                raise ValueError("Unknown Isaac physics command")
            wire.send(physics.step(request))
        return 0
    except Exception as error:
        traceback.print_exc()
        try:
            wire.send(dict(error=str(error)))
        except OSError:
            pass
        return 1
    finally:
        wire.socket.close()
        if app is not None:
            app.close(wait_for_replicator=False)


if __name__ == "__main__":
    raise SystemExit(main())
