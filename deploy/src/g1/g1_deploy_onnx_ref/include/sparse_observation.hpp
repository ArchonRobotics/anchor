// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

/** Sparse Human Encoder V1 wire data and observation construction. */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>

class RobotFK;

/** A self-contained H-prime sparse target window received over ZMQ v5. */
struct SparseHumanWindow {
    static constexpr std::size_t kNumPoints = 5;
    static constexpr std::size_t kMinFrames = 4;

    // Frame-major, point-major: Hips, LeftHand, RightHand, LeftFoot, RightFoot.
    std::vector<std::array<double, 3>> positions;
    std::vector<std::array<double, 4>> orientations;  // wxyz
    std::vector<std::int64_t> frame_indices;
    std::uint64_t timing_session = 0;  // Receiver-local generation; zero in legacy.

    std::size_t NumFrames() const { return frame_indices.size(); }
    bool HasMinimumFrames() const {
        return NumFrames() >= kMinFrames
            && positions.size() == NumFrames() * kNumPoints
            && orientations.size() == NumFrames() * kNumPoints;
    }
};

/** Legacy/planner motion must remain frozen while a complete v5 window is live. */
inline bool ShouldAdvanceFallbackMotion(
    bool has_sparse_human_data, const SparseHumanWindow& sparse_window) {
    return !has_sparse_human_data || !sparse_window.HasMinimumFrames();
}

/**
 * A self-contained body-frame encoder target received over ZMQ v6.
 *
 * Where a v5 window carries the operator's H-prime pose and the controller has
 * to place it -- relocating, then rotating by the session heading alignment --
 * a v6 window is already in the robot's own body frame. It is 180 of the 324
 * numbers the encoder consumes; the two error terms are the other 144 and are
 * still recomputed here every control tick from live forward kinematics, so a
 * ~9 Hz sender cannot stale them.
 *
 * Consequences worth stating, because they are the whole point of v6: there is
 * no heading alignment, no session origin, and no state carried between
 * windows. Each packet stands alone.
 *
 * Layout matches the recorded dataset columns exactly -- frame-major, then
 * point-major, then component; four frames at 0/20/40/60 ms; rot6d is the first
 * two ROWS of the rotation matrix, row-major.
 */
struct SparseDirectWindow {
    static constexpr std::size_t kFrames = 4;
    static constexpr std::size_t kNumPoints = 5;
    static constexpr std::size_t kNumEndEffectors = 4;

    static constexpr std::size_t kTargetPosDim = kFrames * kNumPoints * 3;      // 60
    static constexpr std::size_t kTargetOriDim = kFrames * kNumEndEffectors * 6;  // 96
    static constexpr std::size_t kPelvisOriDim = kFrames * 6;                   // 24
    static constexpr std::size_t kPredictedDim =
        kTargetPosDim + kTargetOriDim + kPelvisOriDim;                          // 180

    std::array<double, kTargetPosDim> target_pos_b{};
    std::array<double, kTargetOriDim> target_ori_b{};
    std::array<double, kPelvisOriDim> pelvis_ori_b{};
    std::int64_t frame_index = 0;
    bool valid = false;

    bool IsComplete() const { return valid; }
};

/** FK node indices matching the H-prime point order. */
using SparseRobotLinkIndices = std::array<int, SparseHumanWindow::kNumPoints>;

/** Coordinate treatment for Sparse Human Encoder V1 positions. */
enum class SparseReferenceFrame {
    kRelocate,  // Previous sparse-sample pelvis; relocate_prev is a CLI alias.
    kGlobal,
};

/**
 * Runtime position context for building the sparse observation.
 *
 * Relocate mode ignores the three position members: the anchor frame's Hips
 * position is moved to the origin and robot FK is evaluated at the origin.
 *
 * Global mode applies a session-stable transform to H-prime positions:
 *   robot_session_origin_w + heading_alignment *
 *       (human_position_w - human_session_origin_w)
 * and evaluates robot FK at robot_root_position_w.  The controller sets both
 * session origins to XY-only anchors (z == 0), so source and robot heights are
 * retained.
 */
struct SparseObservationV1Config {
    SparseReferenceFrame reference_frame = SparseReferenceFrame::kRelocate;
    std::array<double, 3> robot_root_position_w = {0.0, 0.0, 0.0};
    std::array<double, 3> human_session_origin_w = {0.0, 0.0, 0.0};
    std::array<double, 3> robot_session_origin_w = {0.0, 0.0, 0.0};
};

/** Optional values useful for low-rate runtime diagnostics. */
struct SparseObservationV1Diagnostics {
    bool collect_visualization = false;
    bool has_live_sparse_window = false;
    std::array<double, 3> robot_root_position_w = {0.0, 0.0, 0.0};
    std::array<double, 3> current_target_hips_position_w = {0.0, 0.0, 0.0};
    // The yaw that maps H-prime into the robot frame, as actually applied this
    // tick (normalised). It is captured once per heading initialisation and is
    // otherwise not observable downstream: every other quantity here has already
    // been rotated by it, so a recording cannot separate the two afterwards.
    // Publishing it lets a recorded dataset be mapped back and forth exactly,
    // and makes a heading re-initialisation visible as a step instead of as
    // unexplained drift.
    std::array<double, 4> heading_alignment_wxyz = {1.0, 0.0, 0.0, 0.0};
    std::array<std::array<double, 3>, SparseHumanWindow::kNumPoints>
        current_target_positions_w{};
    std::array<std::array<double, 4>, SparseHumanWindow::kNumPoints>
        current_target_orientations_wxyz{};
    std::array<std::array<double, 3>, SparseHumanWindow::kNumPoints>
        current_robot_positions_w{};
    std::array<std::array<double, 4>, SparseHumanWindow::kNumPoints>
        current_robot_orientations_wxyz{};

    // The 324D block exactly as it entered the encoder input this tick, i.e.
    // the network's real observation rather than a quantity it was derived
    // from. Every other member above is a visualisation intermediate: they are
    // world-frame and cover only the current frame, so the observation cannot
    // be rebuilt from them without re-deriving the body-frame transforms and
    // the three future frames, and a recording that does so is bounded by how
    // well its own sampling matches this tick's. Carrying the vector itself
    // removes that whole class of error.
    // Layout is BuildSparseObservationV1's: term-major 60 + 48 + 24 + 96 + 96,
    // each term frame-major then point-major.
    static constexpr std::size_t kObservationDimension = 324;
    std::array<double, kObservationDimension> encoder_observation{};
    bool has_encoder_observation = false;
};

/** Count distinct fresh root samples before leaving a global-input hold. */
class SparseRootRecoveryGate {
public:
    explicit SparseRootRecoveryGate(std::size_t required_samples = 5)
        : required_samples_(required_samples) {}

    void Enter(std::uint64_t current_generation) {
        holding_ = true;
        last_generation_ = current_generation;
        consecutive_samples_ = 0;
    }

    void Reset() {
        holding_ = false;
        last_generation_ = 0;
        consecutive_samples_ = 0;
    }

    /** Return true exactly once when the recovery threshold is reached. */
    bool Observe(bool fresh, std::uint64_t generation) {
        if (!holding_) { return false; }
        if (!fresh) {
            consecutive_samples_ = 0;
            return false;
        }
        if (generation != last_generation_) {
            last_generation_ = generation;
            ++consecutive_samples_;
        }
        if (consecutive_samples_ < required_samples_) { return false; }
        Reset();
        return true;
    }

    bool IsHolding() const { return holding_; }
    std::size_t ConsecutiveSamples() const { return consecutive_samples_; }

private:
    std::size_t required_samples_;
    bool holding_ = false;
    std::uint64_t last_generation_ = 0;
    std::size_t consecutive_samples_ = 0;
};

/**
 * Capture a fixed four-frame sparse target from one robot FK pose.
 *
 * This is used for policy-driven startup/exit holds.  The returned window is
 * deliberately immutable: later robot motion must appear as tracking error
 * instead of moving the target along with the robot.
 */
bool BuildSparseRobotHoldWindow(
    const RobotFK& robot_fk,
    const std::array<double, 3>& robot_root_position_w,
    const std::array<double, 4>& robot_root_quat_wxyz,
    const std::array<double, 29>& robot_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    SparseHumanWindow& output);

/** One startup transition from captured FK to a fixed, upright standing pose.
 * Only the captured yaw is retained in the destination. Reset on each policy
 * engagement; Advance starts at the measured pose and reaches the destination
 * after blend_ticks control intervals, then keeps it fixed in the world.
 */
class SparseStartupHold {
public:
    void Reset() { *this = SparseStartupHold{}; }
    bool IsInitialized() const { return target_.HasMinimumFrames(); }
    bool Initialize(
        const RobotFK& robot_fk,
        const std::array<double, 3>& robot_root_position_w,
        const std::array<double, 4>& measured_root_quat_wxyz,
        const std::array<double, 29>& measured_joint_positions,
        const std::array<double, 29>& standing_joint_positions,
        const SparseRobotLinkIndices& robot_link_indices,
        int blend_ticks);
    const SparseHumanWindow* Advance();

private:
    SparseHumanWindow from_, target_, blended_;
    int tick_ = 0;
    int blend_ticks_ = 1;
};

/**
 * Build the exact 324D input used by Sparse Human Encoder V1.
 *
 * The observation is the newest four frames of the window; the frame before
 * them is XYZ-relocated to a virtual robot root at the origin, so the current
 * target is one frame of operator displacement away from the robot pelvis
 * rather than pinned to it. A four-frame window anchors on its own first frame.
 * `heading_alignment_wxyz` aligns the session's initial H-prime heading with
 * the robot heading. The returned layout is term-major and matches the Python
 * tokenizer: 60 + 48 + 24 + 96 + 96.
 */
bool BuildSparseObservationV1(
    const RobotFK& robot_fk,
    const SparseHumanWindow& window,
    const std::array<double, 4>& heading_alignment_wxyz,
    const std::array<double, 4>& robot_root_quat_wxyz,
    const std::array<double, 29>& robot_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    std::vector<double>& output);

/**
 * Build the 324D encoder input from a body-frame v6 window.
 *
 * The sender has already done the placing, so this only has to supply the two
 * terms that depend on where the robot actually is right now:
 *
 *   robot_pos_b[p] = R_root^-1 * fk_pos_w[p]          (root sits at the origin)
 *   robot_ori_b[p] = R_root^-1 * R_fk_w[p]
 *   pos_err_b[f,p] = target_pos_b[f,p] - robot_pos_b[p]
 *   ori_err[f,p]   = robot_ori_b[p]^T * target_ori_b[f,p]
 *
 * One FK evaluation is shared by all four future frames, matching v1 -- the
 * future frames describe where the operator is going, not four different robots.
 *
 * The incoming rot6d is orthonormalized before use, and the repaired matrix is
 * used both for the target block and for composing the error, so the two cannot
 * disagree. A model's raw rot6d is not exactly on the manifold; a 10k-step
 * checkpoint measured ~8e-3 off it against ~4e-8 for recorded ground truth.
 *
 * Relocate semantics only: a body-frame target has no world anchor, so the
 * global reference frame is meaningless here and the caller must reject it.
 *
 * Pinned against unit_tests/fixtures/sparse_v6_golden.json, whose samples are
 * real recorded ticks.
 */
/**
 * The frame-independent half of the v6 build: everything except forward kinematics.
 *
 * Split out so it can be pinned directly against tier 1 of
 * unit_tests/fixtures/sparse_v6_golden.json, which supplies the robot pose
 * already in the body frame. That removes FK, joint ordering and the MuJoCo
 * model from the contract, leaving only the two error identities and the
 * term-major layout -- which is all the sender and receiver actually have to
 * agree on.
 *
 * `robot_pos_b` / `robot_ori_b` are indexed by the H-prime point order; index 0
 * (the pelvis) is unused, matching the error terms which cover end effectors only.
 */
bool AssembleSparseObservationV6(
    const SparseDirectWindow& window,
    const std::array<std::array<double, 3>, SparseHumanWindow::kNumPoints>& robot_pos_b,
    const std::array<std::array<double, 4>, SparseHumanWindow::kNumPoints>& robot_ori_b,
    std::vector<double>& output);

bool BuildSparseObservationV6(
    const RobotFK& robot_fk,
    const SparseDirectWindow& window,
    const std::array<double, 4>& robot_root_quat_wxyz,
    const std::array<double, 29>& robot_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    std::vector<double>& output,
    SparseObservationV1Diagnostics* diagnostics = nullptr);

/** A v6 body-frame window expressed in the world frame, as a hold window.
 *
 * The two representations exist for different reasons and neither converts
 * itself: a v6 target is body-frame rot6d because that is what the network
 * predicts, while a hold window is world-frame quaternions because a hold has
 * to stay put while the robot moves under it. Handing the robot back means
 * crossing between them, and the crossing has to happen at a known instant --
 * the base attitude used here is the one from the tick the target was current.
 *
 * Relocate semantics: the root sits at the origin, so only rotation applies.
 */
bool SparseDirectWindowToWorld(
    const SparseDirectWindow& window,
    const std::array<double, 4>& robot_root_quat_wxyz,
    SparseHumanWindow& output);

/** Interpolate two hold windows: positions linearly, orientations by slerp.
 *
 * Both operands must be world-frame windows of the same length. Interpolating
 * there rather than in the body frame is the point of the exercise -- the
 * restoring force that makes a hold a hold survives the whole transition.
 */
bool InterpolateSparseHumanWindow(
    const SparseHumanWindow& from,
    const SparseHumanWindow& to,
    double alpha,
    SparseHumanWindow& output);

/** Configurable overload used by the opt-in global deployment path. */
bool BuildSparseObservationV1(
    const RobotFK& robot_fk,
    const SparseHumanWindow& window,
    const std::array<double, 4>& heading_alignment_wxyz,
    const std::array<double, 4>& robot_root_quat_wxyz,
    const std::array<double, 29>& robot_joint_positions,
    const SparseRobotLinkIndices& robot_link_indices,
    const SparseObservationV1Config& config,
    std::vector<double>& output,
    SparseObservationV1Diagnostics* diagnostics = nullptr);
struct MotionSequence;
bool BuildSparseMotionWindow(
    const RobotFK& robot_fk,
    const MotionSequence& motion,
    int current_frame,
    bool playing,
    const SparseRobotLinkIndices& robot_link_indices,
    SparseHumanWindow& output);
