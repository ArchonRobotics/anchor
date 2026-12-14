// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

/**
 * @file token_source_blender.hpp
 * @brief Token-space easing across a change of motion-token source.
 *
 * The decoder's `token_state` observation can come from two places: an external
 * publisher (VLA motion tokens over ZMQ) or the local encoder (driven by the
 * mocap suit during teleoperation). Which one is live is decided at runtime by
 * `is_using_encoder_`, and the moment it flips the 64-d token — and therefore
 * the whole-body pose the policy decodes from it — jumps.
 *
 * The q_target fade in the deploy loop only eases the **upper** body; the legs
 * are deliberately left on the raw policy output so the closed-loop balance is
 * never overridden. That leaves the lower body snapping on every handover.
 * Easing the token itself covers the whole body, upstream of the policy, and is
 * the same approach `token_relay.py` takes for its stand/default transitions.
 *
 * This matters most for DAgger: a human expert takes over a failing rollout, and
 * hands it back, without the robot lurching at either transition.
 *
 * ## Why the target is re-read every tick
 *
 * `Update()` takes the *current* raw token each tick rather than snapshotting an
 * endpoint. During a takeover the teleoperator keeps moving, so a fixed endpoint
 * would land on a pose they have already left and jump on the first post-blend
 * tick. Chasing the live value converges smoothly onto whatever they are doing.
 *
 * Header-only and dependency-free so it can be unit-tested without CUDA or
 * TensorRT (see `unit_tests/token_source_blender_test.cpp`).
 */

#ifndef TOKEN_SOURCE_BLENDER_HPP
#define TOKEN_SOURCE_BLENDER_HPP

#include <algorithm>
#include <cstddef>
#include <vector>

/**
 * @class TokenSourceBlender
 * @brief Linear per-tick easing of the token vector across a source change.
 *
 * Usage per control tick, after the raw token for this tick is in `token`:
 * @code
 *   blender.Update(token, is_using_encoder);   // rewrites `token` in place
 * @endcode
 * Rewriting in place is intentional: the blended value is what the policy
 * consumes, what is published on the state port, and what a dataset records as
 * `action.motion_token` — so a recording always matches what the robot did.
 */
class TokenSourceBlender {
public:
  /// @param blend_seconds Easing duration; <= 0 disables blending entirely.
  /// @param control_dt    Control period in seconds (0.02 at 50 Hz).
  TokenSourceBlender(double blend_seconds, double control_dt)
      : blend_seconds_(blend_seconds), control_dt_(control_dt) {}

  /// Whether an easing is currently in progress.
  bool active() const { return blend_idx_ >= 0; }

  /// Frames remaining in the current easing (0 when inactive).
  int frames_remaining() const {
    return blend_idx_ >= 0 ? (blend_total_ - blend_idx_) : 0;
  }

  /// True on the tick a new easing was started, so the caller can log it.
  bool just_started() const { return just_started_; }

  /// Total frames of the easing that is running (or last ran).
  int blend_total() const { return blend_total_; }

  /**
   * @brief Ease `token` if the source just changed; always records it as the
   *        next tick's blend start.
   * @param token            This tick's raw token; rewritten in place.
   * @param is_using_encoder Current token source.
   */
  void Update(std::vector<double>& token, bool is_using_encoder) {
    just_started_ = false;
    const std::size_t n = token.size();

    if (prev_is_using_encoder_ != is_using_encoder) {
      prev_is_using_encoder_ = is_using_encoder;
      // last_emitted_ is empty until a first tick has run, which also suppresses
      // a spurious blend before any token exists. A size change (reconfigured
      // encoder) likewise skips rather than reading out of bounds.
      if (blend_seconds_ > 0.0 && last_emitted_.size() == n && n > 0) {
        blend_start_ = last_emitted_;
        blend_total_ = std::max(1, static_cast<int>(blend_seconds_ / control_dt_ + 0.5));
        blend_idx_ = 0;
        just_started_ = true;
      }
    }

    if (blend_idx_ >= 0 && blend_idx_ < blend_total_) {
      // alpha runs 1/N .. 1.0, so the final tick lands exactly on the live value.
      const double alpha = (blend_total_ <= 1)
                               ? 1.0
                               : static_cast<double>(blend_idx_ + 1) /
                                     static_cast<double>(blend_total_);
      for (std::size_t i = 0; i < n; ++i) {
        token[i] = (1.0 - alpha) * blend_start_[i] + alpha * token[i];
      }
      if (++blend_idx_ >= blend_total_) {
        blend_idx_ = -1;
      }
    }

    last_emitted_.assign(token.begin(), token.end());
  }

  /// Forget all history — used when the stream is reset and the previous token
  /// is no longer a meaningful starting point.
  void Reset(bool is_using_encoder) {
    prev_is_using_encoder_ = is_using_encoder;
    last_emitted_.clear();
    blend_start_.clear();
    blend_idx_ = -1;
    blend_total_ = 0;
    just_started_ = false;
  }

private:
  double blend_seconds_;
  double control_dt_;
  bool prev_is_using_encoder_ = false;  ///< matches is_using_encoder_'s initial value
  bool just_started_ = false;
  std::vector<double> last_emitted_;
  std::vector<double> blend_start_;
  int blend_idx_ = -1;  ///< frame index within the easing; -1 = inactive
  int blend_total_ = 0;
};

#endif  // TOKEN_SOURCE_BLENDER_HPP
