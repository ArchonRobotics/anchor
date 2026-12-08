// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

/** Bounded, clock-driven V5 jitter buffer. No transport or robot dependencies. */
#pragma once
#include "sparse_observation.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>

inline double SparseMonotonicNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline std::int64_t SparseMonotonicClockId() {
    std::ifstream file("/proc/sys/kernel/random/boot_id");
    std::string boot;
    char ns[128];
    const auto n = readlink("/proc/self/ns/time", ns, sizeof(ns));
    if (!(file >> boot) || n <= 0 || n == sizeof(ns)) return 0;
    boot += ":" + std::string(ns, n);
    std::uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : boot) { hash ^= c; hash *= 1099511628211ull; }
    return static_cast<std::int64_t>(hash & 0x7fffffffffffffffull);
}
struct SparseTimingOptions {
    bool buffered = false;
    double buffer_ms = 40.0;
    double stale_ms = 500.0;
    double source_timeout_ms = 500.0;
    void Validate() const {
        if (!std::isfinite(buffer_ms) || buffer_ms < 0 || buffer_ms > 500 ||
            !std::isfinite(stale_ms) || stale_ms <= 0)
            throw std::invalid_argument("sparse buffer must be 0..500 ms; stale must be finite and > 0 ms");
        if (!std::isfinite(source_timeout_ms) || source_timeout_ms < 0)
            throw std::invalid_argument("sparse source timeout must be finite and >= 0 ms");
    }
};
// Receive-time fallback for valid V5 packets without source timing metadata.
// This watchdog does not resample the legacy window or add playback latency.
class SparseSourceTimeout {
public:
    explicit SparseSourceTimeout(double timeout_ms = 500.0) : timeout_ms_(timeout_ms) {
        if (!std::isfinite(timeout_ms_) || timeout_ms_ < 0)
            throw std::invalid_argument("sparse source timeout must be finite and >= 0 ms");
    }
    void Observe(double now) {
        // A late recovery packet must latch the gap before refreshing receipt
        // time. Only Reset, called on explicit re-enable, clears expiration.
        CheckTimeout(now);
        last_receive_ = now;
    }
    bool CheckTimeout(double now) {
        if (!std::isfinite(now) || now < 0)
            throw std::invalid_argument("sparse source receive time must be finite and >= 0");
        if (!expired_ && timeout_ms_ > 0 && last_receive_ >= 0 &&
            now - last_receive_ >= timeout_ms_ / 1000.0 - 1e-9)
            expired_ = true;
        return expired_;
    }
    bool Expired() const { return expired_; }
    void Reset() { last_receive_ = -1; expired_ = false; }
private:
    double timeout_ms_;
    double last_receive_ = -1;
    bool expired_ = false;
};
struct SparseWindowTiming {
    std::array<double, 5> times{};
    std::array<std::int64_t, 5> ids{};
    std::array<std::int64_t, 2> session{};
    std::int64_t clock = 0;
};
struct SparseTimingStats {
    std::uint64_t packets = 0, duplicates = 0, rejected = 0, underruns = 0, resets = 0, holds = 0;
    double receive_interval_ms = 0, sample_interval_ms = 0, coverage_ms = 0, age_ms = 0;
    std::size_t samples = 0;
    bool relative_clock = false, holding = false;
};
class SparseTimeBuffer {
public:
    explicit SparseTimeBuffer(SparseTimingOptions options = {},
                              std::int64_t clock = SparseMonotonicClockId())
        : options_(options), clock_(clock) { options_.Validate(); }
    // Explicit operator re-enable clears the latch and time alignment. Retain
    // the current identity as well as retired sessions: the same sender may
    // resume, but switching senders after Reset must still retire the old one.
    void Reset() {
        samples_.clear(); initialized_ = false; expired_ = false;
        last_receive_ = -1; output_frame_ = 0;
    }
    bool Push(const SparseHumanWindow& window, const SparseWindowTiming& timing, double received) {
        ++stats_.packets;
        if (last_receive_ >= 0) stats_.receive_interval_ms = (received - last_receive_) * 1000;
        last_receive_ = received;
        CheckStale(received); // Recovery packets must not undo an expired session.
        if (!Valid(window, timing) || !std::isfinite(received)) return Reject();
        const auto key = std::make_pair(timing.session[0], timing.session[1]);
        if (retired_.count(key)) return Reject();
        const bool new_session = !have_session_ || key != session_;
        if (new_session && have_session_) {
            if (key.first == session_.first && key.second < session_.second) return Reject();
            // Fail closed if pathological restarts exhaust the bounded history.
            if (retired_.size() >= 256) return Reject();
        }
        const bool same_clock = timing.clock != 0 && timing.clock == clock_;
        const bool realign = new_session || samples_.empty();
        const double offset = realign ? (same_clock ? 0.0 : received - timing.times.back()) : offset_;
        if ((!new_session && timing.clock != source_clock_) ||
            timing.times.back() + offset > received + 0.005) return Reject();
        // Validate the complete overlap before mutating anything. A held sample
        // may be repeated but must never change its timestamp or pose.
        for (std::size_t i = 0; i < 5; ++i) {
            if (!new_session) for (const auto& old : samples_) {
                if (old.id != timing.ids[i]) continue;
                if (old.time != timing.times[i]) return Reject();
                for (std::size_t j = 0; j < 5; ++j) {
                    if (old.p[j] != window.positions[i*5+j]) return Reject();
                    double dot = 0;
                    for (int k = 0; k < 4; ++k) dot += old.q[j][k]*window.orientations[i*5+j][k];
                    if (std::abs(dot) < 1.0 - 1e-5) return Reject();
                }
            }
        }
        if (realign) {
            if (new_session && have_session_) retired_.insert(session_);
            session_ = key; have_session_ = true; source_clock_ = timing.clock;
            offset_ = offset; samples_.clear(); initialized_ = false; output_frame_ = 0;
            stats_.relative_clock = !same_clock;
            ++stats_.resets; ++generation_;
        }
        for (std::size_t i = 0; i < 5; ++i) {
            if (!samples_.empty() && timing.ids[i] <= samples_.back().id) {
                ++stats_.duplicates;
                continue;
            }
            if (!samples_.empty() && timing.times[i] <= samples_.back().time) return Reject();
            Sample sample;
            sample.id = timing.ids[i]; sample.time = timing.times[i];
            for (std::size_t j = 0; j < 5; ++j) {
                sample.p[j] = window.positions[i*5+j];
                sample.q[j] = window.orientations[i*5+j];
            }
            if (!samples_.empty()) stats_.sample_interval_ms = (sample.time - samples_.back().time) * 1000;
            samples_.push_back(sample);
            while (samples_.size() > 256 ||
                   (samples_.size() > 1 && samples_.back().time - samples_.front().time > 1.0))
                samples_.pop_front();
        }
        return true;
    }
    bool SampleAt(double now, SparseHumanWindow& out) {
        CheckStale(now);
        if (expired_ || samples_.empty()) return false;
        // Advance by local elapsed time, NEVER by the arrival of the newest packet.
        const double t = now - offset_ - 0.060 - options_.buffer_ms / 1000.0;
        if (!initialized_) {
            // With no extra buffer, the newest target is "now", which a
            // causal same-clock sender cannot cover after transport/scheduling.
            // Require history through the current target and let the normal
            // underrun handling hold any uncovered future slots. Positive
            // buffers retain the full-window startup requirement.
            const double required_end = options_.buffer_ms == 0.0 ? t : t + .060;
            if (samples_.size() < 2 || t - .020 < samples_.front().time - 1e-8 ||
                required_end > samples_.back().time + 1e-8) return false;
            initialized_ = true;
        }
        out = {};
        out.timing_session = generation_;
        bool underrun = false;
        for (int frame = 0; frame < 5; ++frame) {
            const double target = t + (frame - 1)*.020;
            auto upper = std::upper_bound(samples_.begin(), samples_.end(), target + 1e-10,
                [](double time, const Sample& sample) { return time < sample.time; });
            const Sample* left;
            const Sample* right;
            double alpha = 0;
            if (upper == samples_.begin()) {
                left = right = &samples_.front(); underrun = true;
            } else {
                left = &*std::prev(upper); right = left;
                if (upper != samples_.end() && upper->time - left->time <= .100 + 1e-8) {
                    right = &*upper;
                    alpha = std::clamp((target - left->time)/(right->time-left->time), 0.0, 1.0);
                } else if (target > left->time + 1e-8) underrun = true;
            }
            out.frame_indices.push_back(output_frame_ + frame);
            for (int point = 0; point < 5; ++point) {
                std::array<double, 3> position;
                for (int axis = 0; axis < 3; ++axis)
                    position[axis] = left->p[point][axis] + alpha*(right->p[point][axis]-left->p[point][axis]);
                out.positions.push_back(position);
                out.orientations.push_back(Slerp(left->q[point], right->q[point], alpha));
            }
        }
        ++output_frame_;
        if (underrun) ++stats_.underruns;
        return true;
    }
    bool CheckTimeout(double now) { CheckStale(now); return expired_; }
    bool Expired() const { return expired_; }
    SparseTimingStats Stats(double now) const {
        auto result = stats_;
        result.samples = samples_.size(); result.holding = expired_;
        if (!samples_.empty()) {
            result.coverage_ms = (samples_.back().time-samples_.front().time)*1000;
            result.age_ms = std::max(0.0, now-offset_-samples_.back().time)*1000;
        }
        return result;
    }
private:
    struct Sample {
        std::int64_t id;
        double time;
        std::array<std::array<double, 3>, 5> p;
        std::array<std::array<double, 4>, 5> q;
    };
    static std::array<double, 4> Slerp(std::array<double, 4> a, std::array<double, 4> b, double x) {
        double dot = 0;
        for (int i=0;i<4;++i) dot += a[i]*b[i];
        if (dot < 0) { for (double& value : b) value = -value; dot = -dot; }
        dot = std::clamp(dot, 0.0, 1.0);
        double wa = 1-x, wb = x;
        if (dot < .9995) {
            const double angle = std::acos(dot), denominator = std::sin(angle);
            wa = std::sin((1-x)*angle)/denominator; wb = std::sin(x*angle)/denominator;
        }
        double norm = 0;
        for (int i=0;i<4;++i) { a[i] = wa*a[i] + wb*b[i]; norm += a[i]*a[i]; }
        norm = std::sqrt(norm);
        for (double& value : a) value /= norm;
        return a;
    }
    static bool Valid(const SparseHumanWindow& w, const SparseWindowTiming& t) {
        if (!w.HasMinimumFrames() || w.NumFrames()!=5 || t.clock < 0 ||
            t.session[0] < 0 || t.session[1] < 0) return false;
        for (int i=0;i<5;++i) {
            if (!std::isfinite(t.times[i]) || t.times[i]<0 || t.ids[i]<0) return false;
            if (i && (t.ids[i]<t.ids[i-1] || t.times[i]<t.times[i-1] ||
                ((t.ids[i]==t.ids[i-1]) != (t.times[i]==t.times[i-1])))) return false;
            for (int j=0;j<5;++j) {
                double norm = 0;
                for (double p : w.positions[i*5+j]) if (!std::isfinite(p)) return false;
                for (double q : w.orientations[i*5+j]) { if (!std::isfinite(q)) return false; norm += q*q; }
                if (std::abs(norm-1) > 1e-5) return false;
                if (i && t.ids[i]==t.ids[i-1] &&
                    (w.positions[i*5+j]!=w.positions[(i-1)*5+j] ||
                     w.orientations[i*5+j]!=w.orientations[(i-1)*5+j])) return false;
            }
        }
        return true;
    }
    bool Reject() { ++stats_.rejected; return false; }
    void CheckStale(double now) {
        if (!expired_ && !samples_.empty() &&
            now - offset_ - samples_.back().time >= options_.stale_ms / 1000.0 - 1e-9) {
            expired_ = true; ++stats_.holds;
        }
    }
    SparseTimingOptions options_;
    std::int64_t clock_, source_clock_ = 0;
    std::deque<Sample> samples_;
    std::pair<std::int64_t,std::int64_t> session_{};
    std::set<std::pair<std::int64_t,std::int64_t>> retired_;
    SparseTimingStats stats_;
    double offset_ = 0, last_receive_ = -1;
    bool have_session_ = false, initialized_ = false, expired_ = false;
    std::int64_t output_frame_ = 0;
    std::uint64_t generation_ = 0;
};
