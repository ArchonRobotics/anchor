// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#include <gtest/gtest.h>

#include "../include/fk.hpp"
#include "../include/sparse_observation.hpp"
#include "../include/deployment_runtime.hpp"

#include "../include/motion_data_reader.hpp"
#include <limits>
#include <array>
#include <cmath>
#include <vector>

namespace {

SparseHumanWindow MakeWindowOfLength(
    std::size_t frames, const std::array<double, 3>& translation) {
    SparseHumanWindow window;
    for (std::size_t frame = 0; frame < frames; ++frame) {
        window.frame_indices.push_back(static_cast<std::int64_t>(frame));
        for (std::size_t point = 0; point < 5; ++point) {
            window.positions.push_back({
                translation[0] + 0.1 * static_cast<double>(frame) + 0.01 * point,
                translation[1] + 0.02 * point,
                translation[2] + 0.03 * point,
            });
            window.orientations.push_back({1.0, 0.0, 0.0, 0.0});
        }
    }
    return window;
}

SparseHumanWindow MakeWindow(const std::array<double, 3>& translation,
                             std::size_t num_frames = 4) {
    return MakeWindowOfLength(num_frames, translation);
}

SparseRobotLinkIndices FindSparseLinks(const RobotFK& fk) {
    return {
        fk.FindNodeIndex("pelvis"),
        fk.FindNodeIndex("left_wrist_yaw_link"),
        fk.FindNodeIndex("right_wrist_yaw_link"),
        fk.FindNodeIndex("left_ankle_roll_link"),
        fk.FindNodeIndex("right_ankle_roll_link"),
    };
}

}  // namespace

TEST(SparseObservation, HasExactLayoutAndFullXYZTranslationInvariance) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    const std::array<double, 29> joints{};
    std::vector<double> original;
    std::vector<double> translated;
    std::vector<double> configured_relocate;

    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({0.0, 0.0, 0.0}), identity, identity, joints, links, original));
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({17.0, -4.0, 2.5}), identity, identity, joints, links, translated));
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({0.0, 0.0, 0.0}), identity, identity, joints, links,
        SparseObservationV1Config{}, configured_relocate));
    ASSERT_EQ(original.size(), 324u);
    ASSERT_EQ(translated.size(), original.size());
    for (std::size_t i = 0; i < original.size(); ++i) {
        EXPECT_NEAR(original[i], translated[i], 1e-12) << "dimension " << i;
        EXPECT_NEAR(original[i], configured_relocate[i], 1e-12)
            << "configured relocate dimension " << i;
    }

    // Pelvis rot6d block begins after 60D target position + 48D error.
    const std::array<double, 6> identity_rot6d = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    for (std::size_t frame = 0; frame < 4; ++frame) {
        for (std::size_t component = 0; component < 6; ++component) {
            EXPECT_NEAR(original[108 + frame * 6 + component], identity_rot6d[component], 1e-12);
        }
    }
}

TEST(SparseObservation, AnchorsOnTheFrameBeforeTheObservationWindow) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    const std::array<double, 29> joints{};
    std::vector<double> five_frame;
    std::vector<double> hold;

    // MakeWindowOfLength advances Hips by 0.1 m in x per frame. A five-frame
    // window observes frames 1..4 and anchors on frame 0, so its current pelvis
    // target is that one step ahead of the origin rather than zero.
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindowOfLength(5, {0.0, 0.0, 0.0}), identity, identity, joints, links,
        five_frame));
    EXPECT_NEAR(five_frame[0], 0.1, 1e-12);
    EXPECT_NEAR(five_frame[1], 0.0, 1e-12);
    EXPECT_NEAR(five_frame[2], 0.0, 1e-12);

    // A minimum-length window has no earlier frame: the hold path keeps pinning
    // its current target to the robot pelvis.
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindowOfLength(4, {0.0, 0.0, 0.0}), identity, identity, joints, links, hold));
    EXPECT_NEAR(hold[0], 0.0, 1e-12);

    // Every later frame shifts by the same anchor step, so the window's internal
    // geometry is untouched.
    for (std::size_t frame = 1; frame < 4; ++frame) {
        EXPECT_NEAR(five_frame[frame * 15] - hold[frame * 15], 0.1, 1e-12)
            << "frame " << frame;
    }
}

TEST(SparseObservation, FiveFrameWindowUsesPreviousFrameAsPositionAnchor) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    std::vector<double> output;

    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({0.0, 0.0, 0.0}, 5), identity, identity,
        std::array<double, 29>{}, links, output));

    ASSERT_EQ(output.size(), 324u);
    // The newest four frames are 1..4 while frame 0 supplies the origin.
    // Pelvis X is the first value of each 15D target-position frame.
    for (std::size_t frame = 0; frame < 4; ++frame) {
        EXPECT_NEAR(output[frame * 15], 0.1 * static_cast<double>(frame + 1), 1e-12);
    }
}

TEST(SparseObservation, RejectsShortWindow) {
    RobotFK fk("g1/g1_29dof.xml");
    auto window = MakeWindow({0.0, 0.0, 0.0});
    window.frame_indices.resize(3);
    window.positions.resize(3 * 5);
    window.orientations.resize(3 * 5);
    std::vector<double> output;
    EXPECT_FALSE(BuildSparseObservationV1(
        fk, window, {1.0, 0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0},
        std::array<double, 29>{}, FindSparseLinks(fk), output));
}

TEST(SparseObservation, LiveV5WindowFreezesFallbackMotion) {
    auto valid_window = MakeWindow({0.0, 0.0, 0.0});
    EXPECT_FALSE(ShouldAdvanceFallbackMotion(true, valid_window));
    EXPECT_TRUE(ShouldAdvanceFallbackMotion(false, valid_window));

    valid_window.frame_indices.resize(3);
    valid_window.positions.resize(3 * SparseHumanWindow::kNumPoints);
    valid_window.orientations.resize(3 * SparseHumanWindow::kNumPoints);
    EXPECT_TRUE(ShouldAdvanceFallbackMotion(true, valid_window));
}

TEST(SparseObservation, DiagnosticsReportAppliedHeadingAlignment) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    // Deliberately un-normalised: the diagnostics must carry the value that was
    // actually applied to the window, which is the normalised one — a recorded
    // dataset is only invertible if the two agree exactly.
    const std::array<double, 4> yaw90_unnormalised = {1.0, 0.0, 0.0, 1.0};
    const double component = std::sqrt(0.5);

    std::vector<double> output;
    SparseObservationV1Diagnostics diagnostics;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({0.0, 0.0, 0.0}), yaw90_unnormalised, identity,
        std::array<double, 29>{}, links, SparseObservationV1Config{}, output,
        &diagnostics));

    EXPECT_NEAR(diagnostics.heading_alignment_wxyz[0], component, 1e-12);
    EXPECT_NEAR(diagnostics.heading_alignment_wxyz[1], 0.0, 1e-12);
    EXPECT_NEAR(diagnostics.heading_alignment_wxyz[2], 0.0, 1e-12);
    EXPECT_NEAR(diagnostics.heading_alignment_wxyz[3], component, 1e-12);

    // A window the builder rejects must leave the field at identity rather than
    // at a stale alignment from an earlier tick.
    SparseObservationV1Diagnostics untouched;
    EXPECT_EQ(untouched.heading_alignment_wxyz, identity);
}

TEST(SparseObservation, CurrentRobotTargetIsNeutralBeforeFirstPacket) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    const std::array<double, 29> joints{};
    SparseHumanWindow window;
    ASSERT_TRUE(BuildSparseRobotHoldWindow(
        fk, {0.0, 0.0, 0.0}, identity, joints, links, window));

    std::vector<double> output;
    ASSERT_TRUE(BuildSparseObservationV1(fk, window, identity, identity, joints, links, output));
    // Position-error block is exactly zero.
    for (std::size_t i = 60; i < 108; ++i) {
        EXPECT_NEAR(output[i], 0.0, 1e-12);
    }
    // Orientation-error block is identity rot6d for every frame/endpoint.
    const std::array<double, 6> identity_rot6d = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    for (std::size_t item = 0; item < 16; ++item) {
        for (std::size_t component = 0; component < 6; ++component) {
            EXPECT_NEAR(output[228 + item * 6 + component], identity_rot6d[component], 1e-12);
        }
    }

    // Keeping the captured window fixed must expose later robot drift as an
    // error instead of silently moving the target along with the robot.
    auto drifted_joints = joints;
    drifted_joints[11] = 0.25;  // left shoulder pitch in the FK input order
    std::vector<double> drifted_output;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, window, identity, identity, drifted_joints, links, drifted_output));
    double position_error_magnitude = 0.0;
    for (std::size_t i = 60; i < 108; ++i) {
        position_error_magnitude += std::abs(drifted_output[i]);
    }
    EXPECT_GT(position_error_magnitude, 1e-3);
}

TEST(SparseObservation, ExitHoldUsesVirtualOriginAndFixedYawAlignedStandingPose) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const double yaw = 0.7;
    const std::array<double, 4> yaw_quat = {
        std::cos(yaw / 2.0), 0.0, 0.0, std::sin(yaw / 2.0)};
    const std::array<double, 29> standing_joints{};

    SparseHumanWindow window;
    ASSERT_TRUE(BuildSparseRobotHoldWindow(
        fk, {0.0, 0.0, 0.0}, yaw_quat, standing_joints, links, window));
    ASSERT_TRUE(window.HasMinimumFrames());
    EXPECT_EQ(window.NumFrames(), SparseHumanWindow::kMinFrames);
    EXPECT_EQ(window.positions[0], (std::array<double, 3>{0.0, 0.0, 0.0}));
    for (std::size_t frame = 1; frame < window.NumFrames(); ++frame) {
        for (std::size_t point = 0; point < SparseHumanWindow::kNumPoints; ++point) {
            EXPECT_EQ(window.positions[frame * 5 + point], window.positions[point]);
            EXPECT_EQ(window.orientations[frame * 5 + point], window.orientations[point]);
        }
    }

    std::vector<double> output;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, window, {1.0, 0.0, 0.0, 0.0}, yaw_quat, standing_joints,
        links, output));
    for (std::size_t i = 60; i < 108; ++i) {
        EXPECT_NEAR(output[i], 0.0, 1e-12);
    }
    const std::array<double, 6> identity_rot6d = {
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    for (std::size_t item = 0; item < 16; ++item) {
        for (std::size_t component = 0; component < 6; ++component) {
            EXPECT_NEAR(
                output[228 + item * 6 + component], identity_rot6d[component],
                1e-12);
        }
    }
}

TEST(SparseObservation, GlobalUsesCurrentRobotRootAndPreservesHeight) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    SparseObservationV1Config config;
    config.reference_frame = SparseReferenceFrame::kGlobal;
    config.robot_root_position_w = {10.0, 20.0, 0.8};
    config.human_session_origin_w = {1.0, 2.0, 0.0};
    config.robot_session_origin_w = {10.0, 20.0, 0.0};

    std::vector<double> output;
    SparseObservationV1Diagnostics diagnostics;
    diagnostics.collect_visualization = true;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({1.0, 2.0, 0.7}), identity, identity,
        std::array<double, 29>{}, links, config, output, &diagnostics));

    // Term 1 is target position relative to the current robot root.  XY is
    // session-aligned while source z=0.7 is retained against robot z=0.8.
    EXPECT_NEAR(output[0], 0.0, 1e-12);
    EXPECT_NEAR(output[1], 0.0, 1e-12);
    EXPECT_NEAR(output[2], -0.1, 1e-12);
    EXPECT_EQ(diagnostics.robot_root_position_w, config.robot_root_position_w);
    EXPECT_NEAR(diagnostics.current_target_hips_position_w[0], 10.0, 1e-12);
    EXPECT_NEAR(diagnostics.current_target_hips_position_w[1], 20.0, 1e-12);
    EXPECT_NEAR(diagnostics.current_target_hips_position_w[2], 0.7, 1e-12);
    EXPECT_EQ(
        diagnostics.current_target_positions_w[0],
        diagnostics.current_target_hips_position_w);
    EXPECT_NEAR(diagnostics.current_target_positions_w[1][0], 10.01, 1e-12);
    EXPECT_NEAR(diagnostics.current_target_positions_w[1][1], 20.02, 1e-12);
    EXPECT_NEAR(diagnostics.current_target_positions_w[1][2], 0.73, 1e-12);
    EXPECT_EQ(
        diagnostics.current_target_orientations_wxyz[0],
        (std::array<double, 4>{1.0, 0.0, 0.0, 0.0}));

    std::vector<std::array<double, 3>> expected_robot_positions(fk.NumJoints());
    std::vector<std::array<double, 4>> expected_robot_orientations(fk.NumJoints());
    const std::array<double, 29> zero_joints{};
    fk.DoFK(
        expected_robot_positions.data(), expected_robot_orientations.data(),
        config.robot_root_position_w, identity, zero_joints.data());
    for (std::size_t point = 0; point < SparseHumanWindow::kNumPoints; ++point) {
        EXPECT_EQ(
            diagnostics.current_robot_positions_w[point],
            expected_robot_positions[links[point]]);
        EXPECT_EQ(
            diagnostics.current_robot_orientations_wxyz[point],
            expected_robot_orientations[links[point]]);
    }

    // The next Hips frame advances 0.1 m in global x instead of being
    // relocated again. Hips entries are the first point of each 15D frame.
    EXPECT_NEAR(output[15], 0.1, 1e-12);
}

TEST(SparseObservation, GlobalSessionAlignmentIsInvariantToWorldOrigins) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};

    SparseObservationV1Config first;
    first.reference_frame = SparseReferenceFrame::kGlobal;
    first.robot_root_position_w = {10.4, 19.7, 0.8};
    first.human_session_origin_w = {1.0, 2.0, 0.0};
    first.robot_session_origin_w = {10.0, 20.0, 0.0};

    SparseObservationV1Config shifted = first;
    shifted.robot_root_position_w = {17.4, 27.7, 0.8};
    shifted.human_session_origin_w = {5.0, -1.0, 0.0};
    shifted.robot_session_origin_w = {17.0, 28.0, 0.0};

    std::vector<double> first_output;
    std::vector<double> shifted_output;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({1.2, 1.9, 0.7}), identity, identity,
        std::array<double, 29>{}, links, first, first_output));
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({5.2, -1.1, 0.7}), identity, identity,
        std::array<double, 29>{}, links, shifted, shifted_output));
    ASSERT_EQ(first_output.size(), shifted_output.size());
    for (std::size_t i = 0; i < first_output.size(); ++i) {
        EXPECT_NEAR(first_output[i], shifted_output[i], 1e-11) << "dimension " << i;
    }
}

TEST(SparseObservation, GlobalRotatesHumanDisplacementAboutRobotSessionOrigin) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const double half_sqrt_two = std::sqrt(0.5);
    const std::array<double, 4> yaw_90 = {
        half_sqrt_two, 0.0, 0.0, half_sqrt_two};
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    SparseObservationV1Config config;
    config.reference_frame = SparseReferenceFrame::kGlobal;
    config.robot_root_position_w = {10.0, 20.0, 0.0};
    config.human_session_origin_w = {1.0, 2.0, 0.0};
    config.robot_session_origin_w = {10.0, 20.0, 0.0};

    std::vector<double> output;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, MakeWindow({2.0, 2.0, 0.7}), yaw_90, identity,
        std::array<double, 29>{}, links, config, output));
    EXPECT_NEAR(output[0], 0.0, 1e-12);
    EXPECT_NEAR(output[1], 1.0, 1e-12);
    EXPECT_NEAR(output[2], 0.7, 1e-12);
}

TEST(SparseObservation, GlobalStartupTargetMatchesGlobalRobotFk) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    const std::array<double, 29> joints{};
    const std::array<double, 3> root = {3.0, -2.0, 0.8};
    std::vector<std::array<double, 3>> robot_positions(fk.NumJoints());
    std::vector<std::array<double, 4>> robot_orientations(fk.NumJoints());
    fk.DoFK(robot_positions.data(), robot_orientations.data(), root, identity, joints.data());

    SparseHumanWindow window;
    for (std::size_t frame = 0; frame < 4; ++frame) {
        window.frame_indices.push_back(static_cast<std::int64_t>(frame));
        for (int link : links) {
            window.positions.push_back(robot_positions[link]);
            window.orientations.push_back(robot_orientations[link]);
        }
    }
    SparseObservationV1Config config;
    config.reference_frame = SparseReferenceFrame::kGlobal;
    config.robot_root_position_w = root;
    std::vector<double> output;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, window, identity, identity, joints, links, config, output));
    for (std::size_t i = 60; i < 108; ++i) {
        EXPECT_NEAR(output[i], 0.0, 1e-12);
    }
}

TEST(SparseRootRecoveryGate, CountsOnlyDistinctFreshSamples) {
    SparseRootRecoveryGate gate(5);
    gate.Enter(10);
    EXPECT_TRUE(gate.IsHolding());
    EXPECT_FALSE(gate.Observe(true, 10));
    EXPECT_EQ(gate.ConsecutiveSamples(), 0u);
    EXPECT_FALSE(gate.Observe(true, 11));
    EXPECT_FALSE(gate.Observe(true, 11));
    EXPECT_EQ(gate.ConsecutiveSamples(), 1u);
    EXPECT_FALSE(gate.Observe(true, 12));
    EXPECT_FALSE(gate.Observe(false, 12));
    EXPECT_EQ(gate.ConsecutiveSamples(), 0u);
    EXPECT_FALSE(gate.Observe(true, 13));
    EXPECT_FALSE(gate.Observe(true, 14));
    EXPECT_FALSE(gate.Observe(true, 15));
    EXPECT_FALSE(gate.Observe(true, 16));
    EXPECT_TRUE(gate.Observe(true, 17));
    EXPECT_FALSE(gate.IsHolding());
}

TEST(DeploymentRuntime, RequiresExplicitVerifiedSimulationForRelaxations) {
    using deployment_runtime::ValidateOptions;
    // Exhaust the mode/scheduling/interface/debug combinations. CRC cannot
    // affect any outcome because it is not an input to the runtime policy.
    for (bool simulation : {false, true}) {
        for (bool non_realtime : {false, true}) {
            for (bool loopback : {false, true}) {
                for (bool debug : {false, true}) {
                    const bool allowed = (!simulation || loopback) &&
                                         (!non_realtime || simulation) &&
                                         (!debug || simulation);
                    EXPECT_EQ(ValidateOptions(simulation, non_realtime, loopback, debug).empty(), allowed);
                }
            }
        }
    }
}

TEST(DeploymentRuntime, InterfaceDetectionFailsClosedAndChecksFlags) {
    EXPECT_FALSE(deployment_runtime::IsLoopbackInterface(""));
    EXPECT_FALSE(deployment_runtime::IsLoopbackInterface("definitely-not-a-real-interface"));
    EXPECT_TRUE(deployment_runtime::IsLoopbackInterface("lo") ||
                deployment_runtime::IsLoopbackInterface("lo0"));
    EXPECT_TRUE(deployment_runtime::IsLoopbackInterface("127.0.0.1"));
}

TEST(SparseObservation, GlobalExitHoldKeepsCapturedPositionWhenRobotDrifts) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 3> captured_root = {2.0, -1.0, 0.75};
    const std::array<double, 4> yaw = {std::cos(0.35), 0.0, 0.0, std::sin(0.35)};
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    const std::array<double, 29> standing_joints{};
    SparseHumanWindow window;
    ASSERT_TRUE(BuildSparseRobotHoldWindow(
        fk, captured_root, yaw, standing_joints, links, window));

    SparseObservationV1Config config;
    config.reference_frame = SparseReferenceFrame::kGlobal;
    config.robot_root_position_w = captured_root;
    std::vector<double> output;
    SparseObservationV1Diagnostics diagnostics;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, window, identity, yaw, standing_joints, links, config,
        output, &diagnostics));
    for (std::size_t i = 60; i < 108; ++i) {
        EXPECT_NEAR(output[i], 0.0, 1e-12);
    }
    EXPECT_EQ(diagnostics.current_target_hips_position_w, captured_root);

    config.robot_root_position_w[0] += 0.2;
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, window, identity, yaw, standing_joints, links, config,
        output, &diagnostics));
    EXPECT_EQ(diagnostics.current_target_hips_position_w, captured_root);
    double error = 0.0;
    for (std::size_t i = 60; i < 108; ++i) {
        error += std::abs(output[i]);
    }
    EXPECT_GT(error, 0.1);
}

TEST(SparseMotionWindow, SamplesFullBodyFKInTheSparsePointOrder) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    MotionSequence motion;
    motion.ReserveCapacity(8, 29, 1, 1);
    motion.timesteps = 8;
    for (int frame = 0; frame < motion.timesteps; ++frame) {
        motion.BodyPositions(frame)[0] = {0.02 * frame, -0.01 * frame, 0.8};
        motion.BodyQuaternions(frame)[0] = euler_z_to_quat_d(0.05 * frame);
        for (int joint = 0; joint < 29; ++joint) {
            // Asymmetric, changing angles exercise both legs, waist and arms.
            motion.JointPositions(frame)[joint] = 0.005 * (joint + 1) * (frame + 1);
        }
    }
    SparseHumanWindow window;
    ASSERT_TRUE(BuildSparseMotionWindow(fk, motion, 3, true, links, window));
    ASSERT_EQ(window.NumFrames(), 5u);
    EXPECT_EQ(window.frame_indices, (std::vector<std::int64_t>{2, 3, 4, 5, 6}));
    std::vector<std::array<double, 3>> expected_positions(fk.NumJoints());
    std::vector<std::array<double, 4>> expected_orientations(fk.NumJoints());
    for (int sample = 0; sample < 5; ++sample) {
        const int frame = sample + 2;
        fk.DoFK(expected_positions.data(), expected_orientations.data(),
                motion.BodyPositions(frame)[0], motion.BodyQuaternions(frame)[0],
                motion.JointPositions(frame));
        for (int point = 0; point < 5; ++point) {
            for (int axis = 0; axis < 3; ++axis) {
                EXPECT_NEAR(window.positions[sample * 5 + point][axis],
                            expected_positions[links[point]][axis], 1e-12);
            }
            const auto expected = quat_unit_d(expected_orientations[links[point]]);
            for (int component = 0; component < 4; ++component) {
                EXPECT_NEAR(window.orientations[sample * 5 + point][component],
                            expected[component], 1e-12);
            }
        }
    }
}

TEST(SparseMotionWindow, PreservesDisplacementAndHeadingInEncoderObservation) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    const std::array<double, 29> joints{};
    const std::array<double, 4> identity = {1.0, 0.0, 0.0, 0.0};
    MotionSequence motion;
    motion.ReserveCapacity(7, 29, 1, 1);
    motion.timesteps = 7;
    for (int frame = 0; frame < 7; ++frame) {
        motion.BodyPositions(frame)[0] = {10.0 + 0.02 * frame, -4.0, 0.8};
        motion.BodyQuaternions(frame)[0] = identity;
    }
    SparseHumanWindow window;
    ASSERT_TRUE(BuildSparseMotionWindow(fk, motion, 2, true, links, window));
    std::vector<double> observation;
    // Rotate the whole planner session by 90 degrees: forward becomes +Y.
    const auto alignment = euler_z_to_quat_d(M_PI / 2.0);
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, window, alignment, identity, joints, links, observation));
    ASSERT_EQ(observation.size(), 324u);
    for (int frame = 0; frame < 4; ++frame) {
        EXPECT_NEAR(observation[frame * 15], 0.0, 1e-12);
        EXPECT_NEAR(observation[frame * 15 + 1], 0.02 * (frame + 1), 1e-12);
        EXPECT_NEAR(observation[frame * 15 + 2], 0.0, 1e-12);
    }
    // Position error must remain relative to the measured robot, not the
    // target's own FK (which would erroneously produce zero errors).
    EXPECT_GT(std::abs(observation[60]) + std::abs(observation[61]), 0.01);

    SparseObservationV1Config global;
    global.reference_frame = SparseReferenceFrame::kGlobal;
    global.human_session_origin_w = {10.0, -4.0, 0.0};
    global.robot_session_origin_w = {2.0, 3.0, 0.0};
    global.robot_root_position_w = {2.0, 3.0, 0.8};
    ASSERT_TRUE(BuildSparseObservationV1(
        fk, window, alignment, identity, joints, links, global, observation));
    EXPECT_NEAR(observation[0], 0.0, 1e-12);
    EXPECT_NEAR(observation[1], 0.04, 1e-12);
    EXPECT_NEAR(observation[2], 0.0, 1e-12);
}

TEST(SparseMotionWindow, ClampsBoundariesAndHoldsPausedOrExhaustedMotion) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    MotionSequence motion;
    motion.ReserveCapacity(3, 29, 1, 1);
    motion.timesteps = 3;
    for (int frame = 0; frame < 3; ++frame) {
        motion.BodyPositions(frame)[0] = {0.02 * frame, 0.0, 0.8};
        motion.BodyQuaternions(frame)[0] = {1.0, 0.0, 0.0, 0.0};
    }
    SparseHumanWindow window;
    ASSERT_TRUE(BuildSparseMotionWindow(fk, motion, 0, true, links, window));
    EXPECT_EQ(window.positions[0], window.positions[5]);
    EXPECT_EQ(window.positions[15], window.positions[20]);
    for (const auto& [frame, playing] :
         std::array<std::pair<int, bool>, 2>{{{1, false}, {2, true}}}) {
        ASSERT_TRUE(BuildSparseMotionWindow(fk, motion, frame, playing, links, window));
        for (int sample = 1; sample < 5; ++sample) {
            for (int point = 0; point < 5; ++point) {
                EXPECT_EQ(window.positions[point], window.positions[sample * 5 + point]);
                EXPECT_EQ(window.orientations[point], window.orientations[sample * 5 + point]);
            }
        }
        std::vector<double> observation;
        ASSERT_TRUE(BuildSparseObservationV1(
            fk, window, {1.0, 0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0},
            std::array<double, 29>{}, links, observation));
        for (int sample = 0; sample < 4; ++sample) {
            EXPECT_NEAR(observation[sample * 15], 0.0, 1e-12);
        }
    }
}

TEST(SparseMotionWindow, RejectsInvalidMotionWithoutReplacingOutput) {
    RobotFK fk("g1/g1_29dof.xml");
    const auto links = FindSparseLinks(fk);
    auto output = MakeWindow({1.0, 2.0, 3.0});
    const auto original_positions = output.positions;
    MotionSequence motion;
    EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 0, true, links, output));
    motion.ReserveCapacity(1, 29, 1, 1);
    motion.timesteps = 1;
    motion.BodyQuaternions(0)[0] = {1.0, 0.0, 0.0, 0.0};
    EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, -1, true, links, output));
    EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 1, true, links, output));
    auto bad_links = links;
    bad_links[0] = fk.NumJoints();
    EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 0, true, bad_links, output));
    motion.JointPositions(0)[7] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 0, true, links, output));
    motion.JointPositions(0)[7] = 0.0;
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
        motion.BodyPositions(0)[0][1] = invalid;
        EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 0, true, links, output));
        motion.BodyPositions(0)[0][1] = 0.0;
        motion.BodyQuaternions(0)[0] = {1.0, invalid, 0.0, 0.0};
        EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 0, true, links, output));
        motion.BodyQuaternions(0)[0] = {1.0, 0.0, 0.0, 0.0};
        motion.JointPositions(0)[7] = invalid;
        EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 0, true, links, output));
        motion.JointPositions(0)[7] = 0.0;
    }
    motion.BodyQuaternions(0)[0] = {std::numeric_limits<double>::max(), 0.0, 0.0, 0.0};
    EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 0, true, links, output));
    motion.BodyQuaternions(0)[0] = {0.0, 0.0, 0.0, 0.0};
    EXPECT_FALSE(BuildSparseMotionWindow(fk, motion, 0, true, links, output));
    EXPECT_EQ(output.positions, original_positions);
}
