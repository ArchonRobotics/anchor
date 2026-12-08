// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#include "../include/sparse_observation.hpp"

#include "../include/fk.hpp"
#include "../include/math_utils.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace {

constexpr std::size_t kFrames = 4;
constexpr std::size_t kOutputDimension = 324;

std::array<double, 4> InverseUnitQuat(const std::array<double, 4>& q) {
    return quat_conjugate_d(quat_unit_d(q));
}

void AppendRot6dRows(const std::array<double, 4>& quat, std::vector<double>& output) {
    const auto q = quat_unit_d(quat);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    // First two rows, row-major. This matches sparse_observations.quat_to_rot6d.
    output.push_back(1.0 - 2.0 * (y * y + z * z));
    output.push_back(2.0 * (x * y - w * z));
    output.push_back(2.0 * (x * z + w * y));
    output.push_back(2.0 * (x * y + w * z));
    output.push_back(1.0 - 2.0 * (x * x + z * z));
    output.push_back(2.0 * (y * z - w * x));
}

}  // namespace

bool BuildSparseRobotHoldWindow(
    const RobotFK& robot_fk,
    const std::array<double, 3>& robot_root_position_w,
    const std::array<double, 4>& robot_root_quat_wxyz,
    const std::array<double, 29>& robot_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    SparseHumanWindow& output) {
    if (std::any_of(robot_link_indices.begin(), robot_link_indices.end(),
                    [](int index) { return index < 0; })) {
        return false;
    }

    std::vector<std::array<double, 3>> robot_positions(robot_fk.NumJoints());
    std::vector<std::array<double, 4>> robot_orientations(robot_fk.NumJoints());
    robot_fk.DoFK(
        robot_positions.data(), robot_orientations.data(), robot_root_position_w,
        quat_unit_d(robot_root_quat_wxyz), robot_joint_positions.data());
    for (int index : robot_link_indices) {
        if (static_cast<std::size_t>(index) >= robot_positions.size()) {
            return false;
        }
    }

    SparseHumanWindow captured;
    captured.frame_indices.reserve(SparseHumanWindow::kMinFrames);
    captured.positions.reserve(
        SparseHumanWindow::kMinFrames * SparseHumanWindow::kNumPoints);
    captured.orientations.reserve(
        SparseHumanWindow::kMinFrames * SparseHumanWindow::kNumPoints);
    for (std::size_t frame = 0; frame < SparseHumanWindow::kMinFrames; ++frame) {
        captured.frame_indices.push_back(static_cast<std::int64_t>(frame));
        for (int link_index : robot_link_indices) {
            captured.positions.push_back(robot_positions[link_index]);
            captured.orientations.push_back(robot_orientations[link_index]);
        }
    }
    output = std::move(captured);
    return true;
}

bool SparseStartupHold::Initialize(
    const RobotFK& robot_fk,
    const std::array<double, 3>& robot_root_position_w,
    const std::array<double, 4>& measured_root_quat_wxyz,
    const std::array<double, 29>& measured_joint_positions,
    const std::array<double, 29>& standing_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    int blend_ticks) {
    Reset();
    if (!BuildSparseRobotHoldWindow(
            robot_fk, robot_root_position_w, measured_root_quat_wxyz,
            measured_joint_positions, robot_link_indices, from_) ||
        !BuildSparseRobotHoldWindow(
            robot_fk, robot_root_position_w,
            calc_heading_quat_d(quat_unit_d(measured_root_quat_wxyz)),
            standing_joint_positions, robot_link_indices, target_)) {
        Reset();
        return false;
    }
    blend_ticks_ = std::max(1, blend_ticks);
    return true;
}

const SparseHumanWindow* SparseStartupHold::Advance() {
    if (!IsInitialized()) return nullptr;
    if (tick_ >= blend_ticks_) return &target_;
    const double alpha = static_cast<double>(tick_) / blend_ticks_;
    if (!InterpolateSparseHumanWindow(from_, target_, alpha, blended_)) return nullptr;
    ++tick_;
    return &blended_;
}

bool BuildSparseObservationV1(
    const RobotFK& robot_fk,
    const SparseHumanWindow& window,
    const std::array<double, 4>& heading_alignment_wxyz,
    const std::array<double, 4>& robot_root_quat_wxyz,
    const std::array<double, 29>& robot_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    std::vector<double>& output) {
    return BuildSparseObservationV1(
        robot_fk, window, heading_alignment_wxyz, robot_root_quat_wxyz,
        robot_joint_positions, robot_link_indices, SparseObservationV1Config{},
        output, nullptr);
}

bool BuildSparseObservationV1(
    const RobotFK& robot_fk,
    const SparseHumanWindow& window,
    const std::array<double, 4>& heading_alignment_wxyz,
    const std::array<double, 4>& robot_root_quat_wxyz,
    const std::array<double, 29>& robot_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    const SparseObservationV1Config& config,
    std::vector<double>& output,
    SparseObservationV1Diagnostics* diagnostics) {
    if (!window.HasMinimumFrames()) {
        return false;
    }
    if (std::any_of(robot_link_indices.begin(), robot_link_indices.end(),
                    [](int index) { return index < 0; })) {
        return false;
    }

    std::vector<std::array<double, 3>> robot_positions(robot_fk.NumJoints());
    std::vector<std::array<double, 4>> robot_orientations(robot_fk.NumJoints());
    const std::array<double, 3> root_position =
        config.reference_frame == SparseReferenceFrame::kGlobal
            ? config.robot_root_position_w
            : std::array<double, 3>{0.0, 0.0, 0.0};
    const auto root_quat = quat_unit_d(robot_root_quat_wxyz);
    robot_fk.DoFK(robot_positions.data(), robot_orientations.data(), root_position,
                  root_quat, robot_joint_positions.data());

    for (int index : robot_link_indices) {
        if (static_cast<std::size_t>(index) >= robot_positions.size()) {
            return false;
        }
    }

    const auto align = quat_unit_d(heading_alignment_wxyz);
    const auto inverse_root = InverseUnitQuat(root_quat);
    // The observation is the newest kFrames of the window and the frame just
    // before them is the position anchor, so the current target carries one
    // frame of operator displacement instead of being pinned to the robot
    // pelvis. A minimum-length window (both hold windows) has no earlier frame
    // and anchors on its own first frame, which is the original behaviour --
    // and its frames are identical anyway, so a hold is unaffected either way.
    const std::size_t frame_begin = window.NumFrames() - kFrames;
    const std::size_t anchor_frame = frame_begin > 0 ? frame_begin - 1 : 0;
    const auto& packet_reference_origin =
        window.positions[anchor_frame * SparseHumanWindow::kNumPoints];  // anchor Hips

    std::array<std::array<std::array<double, 3>, 5>, kFrames> target_positions{};
    std::array<std::array<std::array<double, 4>, 5>, kFrames> target_quats{};
    for (std::size_t frame = 0; frame < kFrames; ++frame) {
        const std::size_t source = (frame_begin + frame) * SparseHumanWindow::kNumPoints;
        for (std::size_t point = 0; point < SparseHumanWindow::kNumPoints; ++point) {
            const auto& position = window.positions[source + point];
            const auto& reference_origin =
                config.reference_frame == SparseReferenceFrame::kGlobal
                    ? config.human_session_origin_w
                    : packet_reference_origin;
            const std::array<double, 3> relative = {
                position[0] - reference_origin[0],
                position[1] - reference_origin[1],
                position[2] - reference_origin[2],
            };
            auto transformed = quat_rotate_d(align, relative);
            if (config.reference_frame == SparseReferenceFrame::kGlobal) {
                transformed[0] += config.robot_session_origin_w[0];
                transformed[1] += config.robot_session_origin_w[1];
                transformed[2] += config.robot_session_origin_w[2];
            }
            target_positions[frame][point] = transformed;
            target_quats[frame][point] =
                quat_unit_d(quat_mul_d(align, window.orientations[source + point]));
        }
    }

    if (diagnostics != nullptr) {
        diagnostics->robot_root_position_w = root_position;
        diagnostics->current_target_hips_position_w = target_positions[0][0];
        // Report the normalised value that was actually applied above, not the
        // caller's raw argument.
        diagnostics->heading_alignment_wxyz = align;
        if (diagnostics->collect_visualization) {
            for (std::size_t point = 0; point < SparseHumanWindow::kNumPoints; ++point) {
                const int robot_index = robot_link_indices[point];
                diagnostics->current_target_positions_w[point] = target_positions[0][point];
                diagnostics->current_target_orientations_wxyz[point] = target_quats[0][point];
                diagnostics->current_robot_positions_w[point] = robot_positions[robot_index];
                diagnostics->current_robot_orientations_wxyz[point] =
                    robot_orientations[robot_index];
            }
        }
    }

    output.clear();
    output.reserve(kOutputDimension);

    // 1. sparse_target_pos_b_mf_nonflat: 4 * 5 * 3 = 60.
    for (std::size_t frame = 0; frame < kFrames; ++frame) {
        for (std::size_t point = 0; point < 5; ++point) {
            const std::array<double, 3> relative_to_root = {
                target_positions[frame][point][0] - root_position[0],
                target_positions[frame][point][1] - root_position[1],
                target_positions[frame][point][2] - root_position[2],
            };
            const auto local = quat_rotate_d(inverse_root, relative_to_root);
            output.insert(output.end(), local.begin(), local.end());
        }
    }

    // 2. sparse_target_pos_err_b_mf_nonflat: 4 * 4 * 3 = 48.
    for (std::size_t frame = 0; frame < kFrames; ++frame) {
        for (std::size_t point = 1; point < 5; ++point) {
            const int robot_index = robot_link_indices[point];
            const std::array<double, 3> error = {
                target_positions[frame][point][0] - robot_positions[robot_index][0],
                target_positions[frame][point][1] - robot_positions[robot_index][1],
                target_positions[frame][point][2] - robot_positions[robot_index][2],
            };
            const auto local = quat_rotate_d(inverse_root, error);
            output.insert(output.end(), local.begin(), local.end());
        }
    }

    // 3. sparse_pelvis_ori_b_mf_nonflat: 4 * 6 = 24.
    for (std::size_t frame = 0; frame < kFrames; ++frame) {
        AppendRot6dRows(quat_mul_d(inverse_root, target_quats[frame][0]), output);
    }

    // 4. sparse_target_ori_b_mf_nonflat: 4 * 4 * 6 = 96.
    for (std::size_t frame = 0; frame < kFrames; ++frame) {
        for (std::size_t point = 1; point < 5; ++point) {
            AppendRot6dRows(quat_mul_d(inverse_root, target_quats[frame][point]), output);
        }
    }

    // 5. sparse_target_ori_err_mf_nonflat: 4 * 4 * 6 = 96.
    for (std::size_t frame = 0; frame < kFrames; ++frame) {
        for (std::size_t point = 1; point < 5; ++point) {
            const auto inverse_robot = InverseUnitQuat(
                robot_orientations[robot_link_indices[point]]);
            AppendRot6dRows(quat_mul_d(inverse_robot, target_quats[frame][point]), output);
        }
    }

    return output.size() == kOutputDimension;
}

namespace {

/** rot6d (first two rows, row-major) -> rotation matrix, via Gram-Schmidt.
 *
 * A model's rot6d is not exactly on the manifold, and the encoder was trained on
 * rows that are, so this repair is mandatory rather than defensive.
 */
std::array<std::array<double, 3>, 3> Rot6dRowsToMatrix(const double* rot6d) {
    auto normalize = [](std::array<double, 3>& v) {
        const double norm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (norm > 1e-12) {
            v[0] /= norm;
            v[1] /= norm;
            v[2] /= norm;
        }
    };

    std::array<double, 3> r0 = {rot6d[0], rot6d[1], rot6d[2]};
    std::array<double, 3> r1 = {rot6d[3], rot6d[4], rot6d[5]};
    normalize(r0);
    const double projection = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
    r1[0] -= projection * r0[0];
    r1[1] -= projection * r0[1];
    r1[2] -= projection * r0[2];
    normalize(r1);
    const std::array<double, 3> r2 = {
        r0[1] * r1[2] - r0[2] * r1[1],
        r0[2] * r1[0] - r0[0] * r1[2],
        r0[0] * r1[1] - r0[1] * r1[0],
    };
    return {r0, r1, r2};
}

/** The first two rows of R, row-major -- the same six numbers AppendRot6dRows
 *  produces from a quaternion, without the round trip through one.
 *
 *  Everything in the v6 path stays in matrix form for exactly that reason: the
 *  sqrt-branch matrix-to-quaternion extraction loses about sqrt(eps), which
 *  showed up as a 4.6e-8 disagreement with the reference implementation. Only
 *  quaternion-to-matrix is used, which is the exact direction.
 */
void AppendRot6dRowsFromMatrix(const std::array<std::array<double, 3>, 3>& R,
                               std::vector<double>& output) {
    output.push_back(R[0][0]);
    output.push_back(R[0][1]);
    output.push_back(R[0][2]);
    output.push_back(R[1][0]);
    output.push_back(R[1][1]);
    output.push_back(R[1][2]);
}

/** Transpose(a) * b, for row-major rotation matrices. */
std::array<std::array<double, 3>, 3> TransposeTimes(
    const std::array<std::array<double, 3>, 3>& a,
    const std::array<std::array<double, 3>, 3>& b) {
    std::array<std::array<double, 3>, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            out[i][j] = a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j];
        }
    }
    return out;
}

}  // namespace

bool SparseDirectWindowToWorld(
    const SparseDirectWindow& window,
    const std::array<double, 4>& robot_root_quat_wxyz,
    SparseHumanWindow& output) {
    const auto root_R = quat_to_rotation_matrix_d(quat_unit_d(robot_root_quat_wxyz));
    auto rotate_into_world = [&root_R](const std::array<std::array<double, 3>, 3>& body) {
        std::array<std::array<double, 3>, 3> world{};
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                world[i][j] = root_R[i][0] * body[0][j] + root_R[i][1] * body[1][j] +
                              root_R[i][2] * body[2][j];
            }
        }
        return world;
    };

    output.positions.assign(SparseDirectWindow::kFrames * SparseHumanWindow::kNumPoints,
                            {0.0, 0.0, 0.0});
    output.orientations.assign(SparseDirectWindow::kFrames * SparseHumanWindow::kNumPoints,
                               {1.0, 0.0, 0.0, 0.0});
    output.frame_indices.assign(SparseDirectWindow::kFrames, 0);

    for (std::size_t frame = 0; frame < SparseDirectWindow::kFrames; ++frame) {
        output.frame_indices[frame] =
            window.frame_index + static_cast<std::int64_t>(frame);
        for (std::size_t point = 0; point < SparseHumanWindow::kNumPoints; ++point) {
            const std::size_t slot = frame * SparseHumanWindow::kNumPoints + point;
            const double* p_b =
                &window.target_pos_b[(frame * SparseHumanWindow::kNumPoints + point) * 3];
            for (std::size_t i = 0; i < 3; ++i) {
                output.positions[slot][i] =
                    root_R[i][0] * p_b[0] + root_R[i][1] * p_b[1] + root_R[i][2] * p_b[2];
            }
            // Point 0 is the pelvis, which carries its own term; the other four
            // come from the end-effector block, whose index is one lower.
            const auto body_R =
                point == 0
                    ? Rot6dRowsToMatrix(&window.pelvis_ori_b[frame * 6])
                    : Rot6dRowsToMatrix(
                          &window.target_ori_b[(frame * 4 + (point - 1)) * 6]);
            output.orientations[slot] =
                rotation_matrix_to_quat_d(rotate_into_world(body_R));
        }
    }
    return output.HasMinimumFrames();
}

bool InterpolateSparseHumanWindow(
    const SparseHumanWindow& from,
    const SparseHumanWindow& to,
    double alpha,
    SparseHumanWindow& output) {
    if (!from.HasMinimumFrames() || !to.HasMinimumFrames() ||
        from.NumFrames() != to.NumFrames()) {
        return false;
    }
    alpha = std::min(1.0, std::max(0.0, alpha));
    output = to;   // keeps frame_indices and sizing from the destination
    for (std::size_t slot = 0; slot < from.positions.size(); ++slot) {
        for (std::size_t i = 0; i < 3; ++i) {
            output.positions[slot][i] =
                (1.0 - alpha) * from.positions[slot][i] + alpha * to.positions[slot][i];
        }
        output.orientations[slot] =
            quat_slerp_d(from.orientations[slot], to.orientations[slot], alpha);
    }
    return true;
}

bool AssembleSparseObservationV6(
    const SparseDirectWindow& window,
    const std::array<std::array<double, 3>, SparseHumanWindow::kNumPoints>& robot_pos_b,
    const std::array<std::array<double, 4>, SparseHumanWindow::kNumPoints>& robot_ori_b,
    std::vector<double>& output) {
    if (!window.IsComplete()) {
        return false;
    }

    // Orthonormalize once. The same repaired rotation feeds both the target
    // block that goes out verbatim and the error block composed from it, so the
    // two halves of the observation cannot describe different rotations.
    std::array<std::array<std::array<double, 3>, 3>, SparseDirectWindow::kFrames> pelvis_R{};
    std::array<std::array<std::array<std::array<double, 3>, 3>,
                          SparseDirectWindow::kNumEndEffectors>,
               SparseDirectWindow::kFrames> target_R{};
    for (std::size_t frame = 0; frame < SparseDirectWindow::kFrames; ++frame) {
        pelvis_R[frame] = Rot6dRowsToMatrix(&window.pelvis_ori_b[frame * 6]);
        for (std::size_t ee = 0; ee < SparseDirectWindow::kNumEndEffectors; ++ee) {
            target_R[frame][ee] =
                Rot6dRowsToMatrix(&window.target_ori_b[(frame * 4 + ee) * 6]);
        }
    }

    std::array<std::array<std::array<double, 3>, 3>, SparseHumanWindow::kNumPoints> robot_R{};
    for (std::size_t point = 0; point < SparseHumanWindow::kNumPoints; ++point) {
        robot_R[point] = quat_to_rotation_matrix_d(robot_ori_b[point]);
    }

    output.clear();
    output.reserve(kOutputDimension);

    // 1. sparse_target_pos_b_mf_nonflat: 4 * 5 * 3 = 60. Already body-frame.
    output.insert(output.end(), window.target_pos_b.begin(), window.target_pos_b.end());

    // 2. sparse_target_pos_err_b_mf_nonflat: 4 * 4 * 3 = 48. A pure subtraction:
    //    both operands are body-frame already, so nothing is rotated here.
    for (std::size_t frame = 0; frame < SparseDirectWindow::kFrames; ++frame) {
        for (std::size_t point = 1; point < SparseHumanWindow::kNumPoints; ++point) {
            const std::size_t base = (frame * SparseHumanWindow::kNumPoints + point) * 3;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                output.push_back(window.target_pos_b[base + axis] - robot_pos_b[point][axis]);
            }
        }
    }

    // 3. sparse_pelvis_ori_b_mf_nonflat: 4 * 6 = 24.
    for (std::size_t frame = 0; frame < SparseDirectWindow::kFrames; ++frame) {
        AppendRot6dRowsFromMatrix(pelvis_R[frame], output);
    }

    // 4. sparse_target_ori_b_mf_nonflat: 4 * 4 * 6 = 96.
    for (std::size_t frame = 0; frame < SparseDirectWindow::kFrames; ++frame) {
        for (std::size_t ee = 0; ee < SparseDirectWindow::kNumEndEffectors; ++ee) {
            AppendRot6dRowsFromMatrix(target_R[frame][ee], output);
        }
    }

    // 5. sparse_target_ori_err_mf_nonflat: 4 * 4 * 6 = 96.
    //    Point index ee+1 because the error terms skip the pelvis.
    for (std::size_t frame = 0; frame < SparseDirectWindow::kFrames; ++frame) {
        for (std::size_t ee = 0; ee < SparseDirectWindow::kNumEndEffectors; ++ee) {
            AppendRot6dRowsFromMatrix(
                TransposeTimes(robot_R[ee + 1], target_R[frame][ee]), output);
        }
    }

    return output.size() == kOutputDimension;
}

bool BuildSparseObservationV6(
    const RobotFK& robot_fk,
    const SparseDirectWindow& window,
    const std::array<double, 4>& robot_root_quat_wxyz,
    const std::array<double, 29>& robot_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    std::vector<double>& output,
    SparseObservationV1Diagnostics* diagnostics) {
    if (!window.IsComplete()) {
        return false;
    }
    if (std::any_of(robot_link_indices.begin(), robot_link_indices.end(),
                    [](int index) { return index < 0; })) {
        return false;
    }

    // Relocate semantics: the virtual root is the origin, so the root-position
    // subtraction is a no-op and robot_positions[pelvis] comes out exactly zero.
    const std::array<double, 3> root_position = {0.0, 0.0, 0.0};
    const auto root_quat = quat_unit_d(robot_root_quat_wxyz);
    std::vector<std::array<double, 3>> robot_positions(robot_fk.NumJoints());
    std::vector<std::array<double, 4>> robot_orientations(robot_fk.NumJoints());
    robot_fk.DoFK(robot_positions.data(), robot_orientations.data(), root_position,
                  root_quat, robot_joint_positions.data());

    for (int index : robot_link_indices) {
        if (static_cast<std::size_t>(index) >= robot_positions.size()) {
            return false;
        }
    }

    // Put the robot into the same frame the sender's targets are already in.
    // Captured once and shared by all four future frames, as v1 does: the future
    // frames say where the operator is going, not where four robots are.
    const auto inverse_root = InverseUnitQuat(root_quat);
    std::array<std::array<double, 3>, SparseHumanWindow::kNumPoints> robot_pos_b{};
    std::array<std::array<double, 4>, SparseHumanWindow::kNumPoints> robot_ori_b{};
    for (std::size_t point = 0; point < SparseHumanWindow::kNumPoints; ++point) {
        const int robot_index = robot_link_indices[point];
        robot_pos_b[point] = quat_rotate_d(inverse_root, robot_positions[robot_index]);
        robot_ori_b[point] = quat_mul_d(inverse_root, robot_orientations[robot_index]);
    }

    if (diagnostics != nullptr) {
        diagnostics->robot_root_position_w = root_position;
        // v6 carries no session alignment; identity keeps the recorded column
        // meaningful and comparable with the v1 hold rows, which do the same.
        diagnostics->heading_alignment_wxyz = {1.0, 0.0, 0.0, 0.0};
    }

    return AssembleSparseObservationV6(window, robot_pos_b, robot_ori_b, output);
}
