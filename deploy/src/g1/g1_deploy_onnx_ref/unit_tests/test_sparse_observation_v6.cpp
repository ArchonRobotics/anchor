// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#include <gtest/gtest.h>

#include "../include/math_utils.hpp"
#include "../include/sparse_observation.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// Protocol v6 builds the encoder input from a target the sender already placed
// in the robot's body frame, so the only thing left to agree on is the two error
// identities and the term-major layout. That agreement is pinned against
// fixtures/sparse_v6_golden.json, generated from real recorded ticks by
// S1/scripts/make_sparse_v6_fixture.py. If these tests fail after a change to
// either side, the two implementations have diverged -- regenerate nothing until
// you know which one moved.

namespace {

constexpr double kTolerance = 1e-9;

std::string FixturePath() {
    // The test binary runs with CWD = deploy (RobotFK loads a
    // relative model path), so resolve from there.
    return "src/g1/g1_deploy_onnx_ref/unit_tests/fixtures/sparse_v6_golden.json";
}

/** Read the numbers out of the JSON array that follows `key`.
 *
 * The fixture is machine-generated with a fixed shape and only ever contains
 * flat number arrays, so a scanner is enough and avoids pulling a JSON library
 * into the test target.
 */
std::vector<double> Field(const std::string& text, std::size_t from, const char* key) {
    const std::size_t at = text.find(std::string("\"") + key + "\"", from);
    if (at == std::string::npos) {
        return {};
    }
    const std::size_t open = text.find('[', at);
    const std::size_t close = text.find(']', open);
    std::string body = text.substr(open + 1, close - open - 1);
    for (char& c : body) {
        if (c == ',' || c == '\n') {
            c = ' ';
        }
    }
    std::istringstream in(body);
    std::vector<double> out;
    double value = 0.0;
    while (in >> value) {
        out.push_back(value);
    }
    return out;
}

struct Sample {
    SparseDirectWindow window;
    std::array<std::array<double, 3>, 5> robot_pos_b{};
    std::array<std::array<double, 4>, 5> robot_ori_b{};
    std::vector<double> expected;
};

std::vector<Sample> LoadFixture() {
    std::ifstream file(FixturePath());
    if (!file.is_open()) {
        return {};
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    const std::string text = buffer.str();

    std::vector<Sample> samples;
    std::size_t cursor = 0;
    while (true) {
        const std::size_t at = text.find("\"source\"", cursor);
        if (at == std::string::npos) {
            break;
        }
        cursor = at + 1;

        Sample sample;
        const auto pos = Field(text, at, "target_pos_b");
        const auto ori = Field(text, at, "target_ori_b");
        const auto pel = Field(text, at, "pelvis_ori_b");
        const auto rpos = Field(text, at, "robot_pos_b");
        const auto rquat = Field(text, at, "robot_ori_b_quat_wxyz");
        sample.expected = Field(text, at, "expected_observation");
        if (pos.size() != 60 || ori.size() != 96 || pel.size() != 24 ||
            rpos.size() != 12 || rquat.size() != 16 || sample.expected.size() != 324) {
            continue;
        }
        std::copy(pos.begin(), pos.end(), sample.window.target_pos_b.begin());
        std::copy(ori.begin(), ori.end(), sample.window.target_ori_b.begin());
        std::copy(pel.begin(), pel.end(), sample.window.pelvis_ori_b.begin());
        sample.window.valid = true;

        // Index 0 is the pelvis and is unused: the error terms cover end
        // effectors only, which is why they are 48 and 96 rather than 60 and 120.
        for (std::size_t ee = 0; ee < 4; ++ee) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                sample.robot_pos_b[ee + 1][axis] = rpos[ee * 3 + axis];
            }
            for (std::size_t axis = 0; axis < 4; ++axis) {
                sample.robot_ori_b[ee + 1][axis] = rquat[ee * 4 + axis];
            }
        }
        samples.push_back(std::move(sample));
    }
    return samples;
}

}  // namespace

TEST(SparseObservationV6, ReproducesTheGoldenFixture) {
    const auto samples = LoadFixture();
    ASSERT_FALSE(samples.empty())
        << "fixture not found at " << FixturePath()
        << " -- run the test binary from the deploy directory";

    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto& sample = samples[i];
        std::vector<double> output;
        ASSERT_TRUE(AssembleSparseObservationV6(sample.window, sample.robot_pos_b,
                                                sample.robot_ori_b, output))
            << "sample " << i;
        ASSERT_EQ(output.size(), sample.expected.size());
        for (std::size_t k = 0; k < output.size(); ++k) {
            EXPECT_NEAR(output[k], sample.expected[k], kTolerance)
                << "sample " << i << ", dimension " << k;
        }
    }
}

TEST(SparseObservationV6, PredictedBlocksPassStraightThrough) {
    const auto samples = LoadFixture();
    ASSERT_FALSE(samples.empty());
    const auto& sample = samples.front();
    std::vector<double> output;
    ASSERT_TRUE(AssembleSparseObservationV6(sample.window, sample.robot_pos_b,
                                            sample.robot_ori_b, output));

    // The predicted 180 is not contiguous in the 324: it is blocks 1, 3 and 4,
    // with the two computed error blocks interleaved between them.
    for (std::size_t i = 0; i < 60; ++i) {
        EXPECT_NEAR(output[i], sample.window.target_pos_b[i], 1e-12) << "target_pos " << i;
    }
    for (std::size_t i = 0; i < 24; ++i) {
        EXPECT_NEAR(output[108 + i], sample.window.pelvis_ori_b[i], 1e-9) << "pelvis_ori " << i;
    }
    for (std::size_t i = 0; i < 96; ++i) {
        EXPECT_NEAR(output[132 + i], sample.window.target_ori_b[i], 1e-9) << "target_ori " << i;
    }
}

TEST(SparseObservationV6, ErrorTermsVanishWhenTheRobotIsExactlyOnTarget) {
    // The semantics a hold relies on: no error means "you are already there".
    // Matches the v1 assertions in test_sparse_observation.cpp.
    SparseDirectWindow window;
    std::array<std::array<double, 3>, 5> robot_pos{};
    std::array<std::array<double, 4>, 5> robot_ori{};
    const std::array<double, 6> identity_rot6d = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0};

    for (std::size_t frame = 0; frame < 4; ++frame) {
        for (std::size_t point = 0; point < 5; ++point) {
            const std::size_t base = (frame * 5 + point) * 3;
            window.target_pos_b[base + 0] = 0.10 * static_cast<double>(point);
            window.target_pos_b[base + 1] = -0.05 * static_cast<double>(point);
            window.target_pos_b[base + 2] = 0.02 * static_cast<double>(point);
        }
        for (std::size_t ee = 0; ee < 4; ++ee) {
            std::copy(identity_rot6d.begin(), identity_rot6d.end(),
                      window.target_ori_b.begin() + (frame * 4 + ee) * 6);
        }
        std::copy(identity_rot6d.begin(), identity_rot6d.end(),
                  window.pelvis_ori_b.begin() + frame * 6);
    }
    window.valid = true;

    for (std::size_t point = 0; point < 5; ++point) {
        robot_pos[point] = {0.10 * static_cast<double>(point),
                            -0.05 * static_cast<double>(point),
                            0.02 * static_cast<double>(point)};
        robot_ori[point] = {1.0, 0.0, 0.0, 0.0};
    }

    std::vector<double> output;
    ASSERT_TRUE(AssembleSparseObservationV6(window, robot_pos, robot_ori, output));
    for (std::size_t i = 60; i < 108; ++i) {
        EXPECT_NEAR(output[i], 0.0, 1e-12) << "pos_err " << i;
    }
    for (std::size_t item = 0; item < 16; ++item) {
        for (std::size_t component = 0; component < 6; ++component) {
            EXPECT_NEAR(output[228 + item * 6 + component], identity_rot6d[component], 1e-12);
        }
    }
}

TEST(SparseObservationV6, RepairsRot6dThatIsOffTheManifold) {
    // A model's rot6d is not exactly orthonormal; a 10k-step checkpoint measured
    // ~8e-3 off it. The encoder was trained on rows that are, so the builder has
    // to project back -- and must use the repaired value for the error term too,
    // or the two halves of the observation describe different rotations.
    const auto samples = LoadFixture();
    ASSERT_FALSE(samples.empty());
    Sample perturbed = samples.front();
    for (double& value : perturbed.window.target_ori_b) {
        value *= 1.05;
    }

    std::vector<double> output;
    ASSERT_TRUE(AssembleSparseObservationV6(perturbed.window, perturbed.robot_pos_b,
                                            perturbed.robot_ori_b, output));
    for (std::size_t item = 0; item < 16; ++item) {
        const double* row = &output[132 + item * 6];
        const double n0 = std::sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
        const double n1 = std::sqrt(row[3] * row[3] + row[4] * row[4] + row[5] * row[5]);
        const double dot = row[0] * row[3] + row[1] * row[4] + row[2] * row[5];
        EXPECT_NEAR(n0, 1.0, 1e-12);
        EXPECT_NEAR(n1, 1.0, 1e-12);
        EXPECT_NEAR(dot, 0.0, 1e-12);
    }
    // Scaling both rows by the same factor is undone entirely by the repair.
    for (std::size_t k = 132; k < 228; ++k) {
        EXPECT_NEAR(output[k], samples.front().expected[k], 1e-9);
    }
}

TEST(SparseObservationV6, RejectsAnIncompleteWindow) {
    SparseDirectWindow window;  // valid defaults to false
    std::array<std::array<double, 3>, 5> robot_pos{};
    std::array<std::array<double, 4>, 5> robot_ori{};
    for (auto& q : robot_ori) {
        q = {1.0, 0.0, 0.0, 0.0};
    }
    std::vector<double> output;
    EXPECT_FALSE(AssembleSparseObservationV6(window, robot_pos, robot_ori, output));
}

// ---------------------------------------------------------------------------
// Handing the robot back
//
// A v6 target lives in the robot's body frame; a hold lives in the world frame
// so that base motion becomes tracking error and pulls the robot upright. The
// return to standing therefore has to cross between the two, and it has to
// happen in the world frame the whole way -- a body-frame transition would have
// no restoring force exactly while the robot is least under control.
// ---------------------------------------------------------------------------

namespace {

SparseDirectWindow MakeFlatWindow() {
    SparseDirectWindow window;
    const std::array<double, 6> identity_rot6d = {1, 0, 0, 0, 1, 0};
    for (std::size_t frame = 0; frame < SparseDirectWindow::kFrames; ++frame) {
        for (std::size_t point = 0; point < 5; ++point) {
            const std::size_t base = (frame * 5 + point) * 3;
            window.target_pos_b[base + 0] = 0.1 * static_cast<double>(point);
            window.target_pos_b[base + 1] = 0.0;
            window.target_pos_b[base + 2] = -0.2 * static_cast<double>(point);
        }
        for (std::size_t i = 0; i < 6; ++i) {
            window.pelvis_ori_b[frame * 6 + i] = identity_rot6d[i];
            for (std::size_t ee = 0; ee < 4; ++ee) {
                window.target_ori_b[(frame * 4 + ee) * 6 + i] = identity_rot6d[i];
            }
        }
    }
    return window;
}

}  // namespace

TEST(SparseHandback, BodyFrameTargetsBecomeWorldFrameOnes) {
    const SparseDirectWindow window = MakeFlatWindow();
    // 90 degrees of yaw: the body-frame +x of each point must come out as +y.
    const double half = M_PI / 4.0;
    const std::array<double, 4> yaw90 = {std::cos(half), 0.0, 0.0, std::sin(half)};

    SparseHumanWindow world;
    ASSERT_TRUE(SparseDirectWindowToWorld(window, yaw90, world));
    ASSERT_TRUE(world.HasMinimumFrames());

    for (std::size_t point = 1; point < 5; ++point) {
        const double x_b = 0.1 * static_cast<double>(point);
        EXPECT_NEAR(world.positions[point][0], 0.0, 1e-9);
        EXPECT_NEAR(world.positions[point][1], x_b, 1e-9);
        EXPECT_NEAR(world.positions[point][2], -0.2 * static_cast<double>(point), 1e-9);
    }
}

TEST(SparseHandback, TheWorldTargetDoesNotMoveWhenOnlyTheBaseTurns) {
    // The executable definition of the restoring force: a world-frame target is
    // a fact about the room, so re-expressing the same physical target from a
    // rotated base must land in the same place. This is what a body-frame hold
    // cannot do, and why the handback blend lives on this side.
    const SparseDirectWindow body = MakeFlatWindow();
    SparseHumanWindow world_a;
    ASSERT_TRUE(SparseDirectWindowToWorld(body, {1.0, 0.0, 0.0, 0.0}, world_a));

    // Rotate the base by 30 degrees and counter-rotate the body-frame target by
    // the same amount: the physical target is unchanged.
    const double angle = M_PI / 6.0;
    const std::array<double, 4> base = {std::cos(angle / 2), 0.0, 0.0, std::sin(angle / 2)};
    SparseDirectWindow rotated = body;
    for (std::size_t frame = 0; frame < SparseDirectWindow::kFrames; ++frame) {
        for (std::size_t point = 0; point < 5; ++point) {
            const std::size_t base_idx = (frame * 5 + point) * 3;
            const double x = body.target_pos_b[base_idx + 0];
            const double y = body.target_pos_b[base_idx + 1];
            rotated.target_pos_b[base_idx + 0] = std::cos(angle) * x + std::sin(angle) * y;
            rotated.target_pos_b[base_idx + 1] = -std::sin(angle) * x + std::cos(angle) * y;
        }
    }
    SparseHumanWindow world_b;
    ASSERT_TRUE(SparseDirectWindowToWorld(rotated, base, world_b));

    for (std::size_t slot = 0; slot < world_a.positions.size(); ++slot) {
        for (std::size_t i = 0; i < 3; ++i) {
            EXPECT_NEAR(world_a.positions[slot][i], world_b.positions[slot][i], 1e-9);
        }
    }
}

TEST(SparseHandback, TheLastBlendTickLandsExactlyOnTheHold) {
    SparseHumanWindow from;
    ASSERT_TRUE(SparseDirectWindowToWorld(MakeFlatWindow(), {1.0, 0.0, 0.0, 0.0}, from));
    SparseHumanWindow to = from;
    for (auto& position : to.positions) {
        position[0] += 0.5;
        position[2] -= 0.3;
    }

    SparseHumanWindow out;
    const int total = 75;   // kPauseSettleSecs at 50 Hz
    for (int idx = 1; idx <= total; ++idx) {
        ASSERT_TRUE(InterpolateSparseHumanWindow(
            from, to, static_cast<double>(idx) / total, out));
    }
    for (std::size_t slot = 0; slot < to.positions.size(); ++slot) {
        for (std::size_t i = 0; i < 3; ++i) {
            EXPECT_NEAR(out.positions[slot][i], to.positions[slot][i], 1e-12);
        }
    }
}

TEST(SparseHandback, TheBlendIsGradualRatherThanAStep) {
    SparseHumanWindow from;
    ASSERT_TRUE(SparseDirectWindowToWorld(MakeFlatWindow(), {1.0, 0.0, 0.0, 0.0}, from));
    SparseHumanWindow to = from;
    for (auto& position : to.positions) {
        position[0] += 0.5;
    }

    const int total = 75;
    SparseHumanWindow previous = from;
    SparseHumanWindow out;
    double largest_step = 0.0;
    for (int idx = 1; idx <= total; ++idx) {
        ASSERT_TRUE(InterpolateSparseHumanWindow(
            from, to, static_cast<double>(idx) / total, out));
        for (std::size_t slot = 0; slot < out.positions.size(); ++slot) {
            largest_step = std::max(
                largest_step,
                std::abs(out.positions[slot][0] - previous.positions[slot][0]));
        }
        previous = out;
    }
    // Every tick moves about one seventy-fifth of the way, never the whole way.
    EXPECT_LT(largest_step, 0.5 / total * 1.5);
}

TEST(SparseHandback, MismatchedWindowsAreRefusedRatherThanTruncated) {
    SparseHumanWindow from;
    ASSERT_TRUE(SparseDirectWindowToWorld(MakeFlatWindow(), {1.0, 0.0, 0.0, 0.0}, from));
    SparseHumanWindow shorter = from;
    shorter.frame_indices.pop_back();
    shorter.positions.resize(shorter.frame_indices.size() * SparseHumanWindow::kNumPoints);
    shorter.orientations.resize(shorter.frame_indices.size() * SparseHumanWindow::kNumPoints);

    SparseHumanWindow out;
    EXPECT_FALSE(InterpolateSparseHumanWindow(from, shorter, 0.5, out));
}
