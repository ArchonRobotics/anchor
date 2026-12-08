// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#include <gtest/gtest.h>

#include "../include/token_source_blender.hpp"

#include <vector>

namespace {

constexpr double kDt = 0.02;   // 50 Hz control loop
constexpr double kSecs = 1.0;  // -> 50 frames
constexpr int kFrames = 50;

std::vector<double> Filled(std::size_t n, double v) { return std::vector<double>(n, v); }

/// Run one tick with a constant raw token and return what the blender emitted.
std::vector<double> Tick(TokenSourceBlender& b, double raw, bool using_encoder,
                         std::size_t n = 4) {
  std::vector<double> token = Filled(n, raw);
  b.Update(token, using_encoder);
  return token;
}

}  // namespace

TEST(TokenSourceBlender, PassesTokenThroughWhenSourceIsStable) {
  TokenSourceBlender b(kSecs, kDt);
  for (int i = 0; i < 10; ++i) {
    auto out = Tick(b, 0.25, /*using_encoder=*/false);
    for (double v : out) EXPECT_DOUBLE_EQ(v, 0.25);
  }
  EXPECT_FALSE(b.active());
}

TEST(TokenSourceBlender, DoesNotBlendOnTheVeryFirstTick) {
  // There is no previous token to ease from, so an encoder-first startup must
  // emit the raw token rather than easing from zeros.
  TokenSourceBlender b(kSecs, kDt);
  auto out = Tick(b, 0.9, /*using_encoder=*/true);
  for (double v : out) EXPECT_DOUBLE_EQ(v, 0.9);
  EXPECT_FALSE(b.active());
}

TEST(TokenSourceBlender, EasesLinearlyFromOldSourceToNew) {
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, /*using_encoder=*/false);  // establish the VLA token

  // Source flips to the local encoder, whose token sits at 0.0.
  for (int i = 1; i <= kFrames; ++i) {
    auto out = Tick(b, 0.0, /*using_encoder=*/true);
    const double alpha = static_cast<double>(i) / kFrames;
    const double expected = (1.0 - alpha) * 1.0 + alpha * 0.0;
    for (double v : out) EXPECT_NEAR(v, expected, 1e-12) << "frame " << i;
  }
  EXPECT_FALSE(b.active()) << "blend should finish after exactly " << kFrames << " frames";

  // And afterwards it must track the encoder exactly.
  auto out = Tick(b, 0.0, /*using_encoder=*/true);
  for (double v : out) EXPECT_DOUBLE_EQ(v, 0.0);
}

TEST(TokenSourceBlender, LandsExactlyOnTheTargetOnTheFinalFrame) {
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, false);
  std::vector<double> out;
  for (int i = 0; i < kFrames; ++i) out = Tick(b, -0.5, true);
  for (double v : out) EXPECT_DOUBLE_EQ(v, -0.5);
}

TEST(TokenSourceBlender, ChasesAMovingTarget) {
  // The teleoperator keeps moving during the handover. A snapshotted endpoint
  // would leave a step at the end of the blend; chasing must not.
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, false);

  std::vector<double> out;
  for (int i = 1; i <= kFrames; ++i) {
    const double moving_target = 0.01 * i;  // encoder drifts away during the blend
    out = Tick(b, moving_target, true);
  }
  // Final frame has alpha == 1, so it must equal the live value exactly.
  for (double v : out) EXPECT_DOUBLE_EQ(v, 0.01 * kFrames);

  // The very next tick continues from there with no discontinuity.
  auto next = Tick(b, 0.01 * (kFrames + 1), true);
  for (double v : next) EXPECT_DOUBLE_EQ(v, 0.01 * (kFrames + 1));
}

TEST(TokenSourceBlender, EasesInBothDirections) {
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, false);
  for (int i = 0; i < kFrames; ++i) Tick(b, 0.0, true);   // VLA -> teleop
  ASSERT_FALSE(b.active());

  // teleop -> VLA must ease too (the DAgger hand-back).
  auto first = Tick(b, 1.0, false);
  EXPECT_TRUE(b.active());
  for (double v : first) EXPECT_NEAR(v, 1.0 / kFrames, 1e-12);
  std::vector<double> out;
  for (int i = 1; i < kFrames; ++i) out = Tick(b, 1.0, false);
  for (double v : out) EXPECT_DOUBLE_EQ(v, 1.0);
}

TEST(TokenSourceBlender, MidBlendSourceFlipRestartsFromWhereItIs) {
  // Operator changes their mind halfway through a handover. The new ease must
  // start from the partially-blended token actually being commanded, not from
  // the original endpoint — otherwise the robot jumps back.
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, false);
  std::vector<double> mid;
  for (int i = 0; i < kFrames / 2; ++i) mid = Tick(b, 0.0, true);
  const double partial = mid[0];
  EXPECT_GT(partial, 0.0);
  EXPECT_LT(partial, 1.0);

  auto out = Tick(b, 1.0, false);  // flip back mid-blend
  EXPECT_TRUE(b.active());
  const double alpha = 1.0 / kFrames;
  EXPECT_NEAR(out[0], (1.0 - alpha) * partial + alpha * 1.0, 1e-12);
}

TEST(TokenSourceBlender, ZeroDurationDisablesBlending) {
  TokenSourceBlender b(0.0, kDt);
  Tick(b, 1.0, false);
  auto out = Tick(b, 0.0, true);
  for (double v : out) EXPECT_DOUBLE_EQ(v, 0.0) << "blending should be off";
  EXPECT_FALSE(b.active());
}

TEST(TokenSourceBlender, SkipsBlendWhenTokenWidthChanges) {
  // A reconfigured encoder must not read out of bounds off the old vector.
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, /*using_encoder=*/false, /*n=*/4);
  std::vector<double> wider = Filled(8, 0.0);
  b.Update(wider, /*is_using_encoder=*/true);
  for (double v : wider) EXPECT_DOUBLE_EQ(v, 0.0);
  EXPECT_FALSE(b.active());
}

TEST(TokenSourceBlender, ResetForgetsHistory) {
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, false);
  b.Reset(/*is_using_encoder=*/true);
  // No previous token, so the first post-reset tick passes straight through.
  auto out = Tick(b, 0.0, true);
  for (double v : out) EXPECT_DOUBLE_EQ(v, 0.0);
  EXPECT_FALSE(b.active());
}

TEST(TokenSourceBlender, ReportsFrameCountFromDurationAndControlPeriod) {
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, false);
  Tick(b, 0.0, true);
  EXPECT_EQ(b.blend_total(), kFrames);
  EXPECT_TRUE(b.just_started());
  EXPECT_EQ(b.frames_remaining(), kFrames - 1);
}

TEST(TokenSourceBlender, IsActiveOnTheEdgeTickItself) {
  // The deploy loop reads active() on the tick the source flips to decide
  // whether to ALSO fade q_target on Pause (see CreatePolicyCommand): active
  // means the whole body is already being eased in token space, so the
  // upper-body-only q_target fade is skipped. If active() stopped covering the
  // edge tick, that fade would silently come back and the arms would lag again.
  TokenSourceBlender b(kSecs, kDt);
  Tick(b, 1.0, /*using_encoder=*/false);
  Tick(b, 0.0, /*using_encoder=*/true);   // the edge
  EXPECT_TRUE(b.active()) << "the edge tick must report an easing in progress";
  for (int i = 1; i < kFrames; ++i) {
    Tick(b, 0.0, /*using_encoder=*/true);
    EXPECT_TRUE(b.active() || i == kFrames - 1) << "easing ended early at " << i;
  }
  EXPECT_FALSE(b.active()) << "the easing must end, or the fade never returns";
}
