// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
// Planner integration provenance and MotionBricks third-party terms: see NOTICE.

/** Adapt the planner's blended G1 trajectory to the sparse target contract. */
#include "../include/sparse_observation.hpp"
#include "../include/fk.hpp"
#include "../include/math_utils.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

#include "../include/motion_data_reader.hpp"

namespace {

bool IsFiniteMotionValue(double value) {
    // Release builds enable -ffast-math, which can fold std::isfinite to true.
    // Inspect the IEEE-754 exponent so invalid planner input is still rejected.
    static_assert(sizeof(double) == sizeof(std::uint64_t) &&
                  std::numeric_limits<double>::is_iec559);
    constexpr std::uint64_t kExponentMask = UINT64_C(0x7ff0000000000000);
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & kExponentMask) != kExponentMask;
}

}  // namespace

bool BuildSparseMotionWindow(
    const RobotFK& robot_fk,
    const MotionSequence& motion,
    int current_frame,
    bool playing,
    const SparseRobotLinkIndices& robot_link_indices,
    SparseHumanWindow& output) {
    if (motion.timesteps <= 0 || motion.GetNumJoints() != 29 ||
        motion.GetNumBodies() < 1 || motion.GetNumBodyQuaternions() < 1 ||
        current_frame < 0 || current_frame >= motion.timesteps ||
        std::any_of(robot_link_indices.begin(), robot_link_indices.end(),
                    [&](int index) { return index < 0 || index >= robot_fk.NumJoints(); })) {
        return false;
    }

    constexpr int kWindowFrames = 5;
    SparseHumanWindow window;
    window.frame_indices.reserve(kWindowFrames);
    window.positions.reserve(kWindowFrames * SparseHumanWindow::kNumPoints);
    window.orientations.reserve(kWindowFrames * SparseHumanWindow::kNumPoints);
    std::vector<std::array<double, 3>> positions(robot_fk.NumJoints());
    std::vector<std::array<double, 4>> orientations(robot_fk.NumJoints());
    const bool advancing = playing && current_frame < motion.timesteps - 1;
    for (int sample = 0; sample < kWindowFrames; ++sample) {
        const int frame = advancing
            ? std::clamp(current_frame + sample - 1, 0, motion.timesteps - 1)
            : current_frame;
        const auto& root_position = motion.BodyPositions(frame)[0];
        const auto& root_quat = motion.BodyQuaternions(frame)[0];
        const auto* joints = motion.JointPositions(frame);
        const auto finite = IsFiniteMotionValue;
        double quat_norm_squared = 0.0;
        for (double value : root_quat) { quat_norm_squared += value * value; }
        if (!std::all_of(root_position.begin(), root_position.end(), finite) ||
            !std::all_of(root_quat.begin(), root_quat.end(), finite) ||
            !finite(quat_norm_squared) || quat_norm_squared < 1e-12 ||
            !std::all_of(joints, joints + 29, finite)) {
            return false;
        }
        robot_fk.DoFK(positions.data(), orientations.data(), root_position,
                      quat_unit_d(root_quat), joints);
        // Logical indices stay consecutive even when a boundary pose repeats.
        window.frame_indices.push_back(static_cast<std::int64_t>(current_frame) + sample - 1);
        for (int link : robot_link_indices) {
            window.positions.push_back(positions[link]);
            window.orientations.push_back(quat_unit_d(orientations[link]));
        }
    }
    output = std::move(window);
    return true;
}
