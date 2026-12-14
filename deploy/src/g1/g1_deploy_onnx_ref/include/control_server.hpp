// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#ifndef ANCHOR_CONTROL_SERVER_HPP
#define ANCHOR_CONTROL_SERVER_HPP

#include "deployment_control.hpp"
#include <nlohmann/json.hpp>
#include <zmq.hpp>
#include <algorithm>
#include <chrono>
#include <deque>
#include <functional>
#include <iomanip>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>

namespace anchor {

inline double ControlSteadyNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Pure request validator, replay protection and reducer adapter. The network
// transport below is deliberately separate so malformed input needs no robot.
class ControlProtocol {
public:
    using Json = nlohmann::json;
    explicit ControlProtocol(DeploymentControl& control, std::string session)
        : control_(control), session_(std::move(session)) {}

    std::function<ControlResult(const Json&, double)> planner_input;
    void BeginCycle() { start_blocked_ = false; hold_requested_ = false; }
    ControlResult LocalAction(ControlAction action, double now) {
        const bool starts_policy = !(action == ControlAction::TogglePause && control_.RequestedRun()) && (action == ControlAction::Start || action == ControlAction::Prepare ||
                                   action == ControlAction::SwitchMode || action == ControlAction::TogglePause || action == ControlAction::ArmOffline);
        if (starts_policy && start_blocked_) return {false, "pause_priority"};
        if (!starts_policy) { start_blocked_ = true; hold_requested_ = true; }
        return control_.Request(action, now);
    }
    void BlockStartThisCycle() { start_blocked_ = true; }
    bool HoldRequestedThisCycle() const { return hold_requested_; }

    Json Handle(const std::string& wire, double now) {
        if (wire.size() > 2048) return Reply(false, "request_too_large", nullptr, false, now);
        bool duplicate_key = false;
        std::set<std::string> keys;
        auto callback = [&](int, Json::parse_event_t event, Json& value) {
            if (event == Json::parse_event_t::key && !keys.insert(value.get<std::string>()).second)
                duplicate_key = true;
            return true;
        };
        const auto request = Json::parse(wire, callback, false);
        if (request.is_discarded() || !request.is_object() || duplicate_key)
            return Reply(false, "invalid_json", nullptr, false, now);
        if (!request.contains("v") || !IsInteger(request["v"]) || request["v"] != 1 ||
            !request.contains("action") || !request["action"].is_string())
            return Reply(false, "invalid_schema", nullptr, false, now);
        const auto action = request["action"].get<std::string>();
        if (action == "status") {
            if (request.size() != 2) return Reply(false, "invalid_fields", nullptr, false, now);
            return Reply(true, "status", nullptr, false, now);
        }
        std::set<std::string> expected = {"v", "action", "id", "controller_session", "revision", "status_seq"};
        if (action == "planner_input") expected.insert("input");
        if (keys != expected || request.size() != expected.size() ||
            !request["id"].is_string() || !ValidId(request["id"].get<std::string>()) ||
            !request["controller_session"].is_string() ||
            !IsInteger(request["revision"]) || !IsInteger(request["status_seq"]))
            return Reply(false, "invalid_fields", nullptr, false, now);
        const auto id = request["id"].get<std::string>();
        if (action != "start" && action != "prepare" && action != "pause" && action != "eof" && action != "stop" && action != "switch_mode" && action != "toggle_pause" && action != "planner_input" && action != "arm_offline" && action != "disarm_offline")
            return Reply(false, "invalid_action", id, false, now);
        const auto canonical = request.dump();
        for (const auto& entry : commands_) {
            if (entry.id != id) continue;
            if (entry.body != canonical) return Reply(false, "id_conflict", id, false, now);
            return Reply(entry.result.accepted, entry.result.reason, id, true, now);
        }
        ControlResult result{false, "wrong_controller_session"};
        if (request["controller_session"] == session_) {
            if (action == "start" || action == "prepare" || action == "switch_mode" || action == "toggle_pause" || action == "planner_input" || action == "arm_offline" || action == "disarm_offline") {
                if (request["revision"].get<std::uint64_t>() != control_.Revision())
                    result = {false, "stale_revision"};
                else if (!FreshStatus(request["status_seq"].get<std::uint64_t>(), now))
                    result = {false, "stale_status"};
                else if (action == "planner_input") {
                    if (start_blocked_ || !control_.PlannerSelected() || !control_.StreamEnabled() || !planner_input)
                        result = {false, "planner_input_disabled"};
                    else result = planner_input(request["input"], now);
                }
                else result = LocalAction(action == "prepare" ? ControlAction::Prepare :
                    action == "arm_offline" ? ControlAction::ArmOffline :
                    action == "disarm_offline" ? ControlAction::DisarmOffline :
                    action == "switch_mode" ? ControlAction::SwitchMode :
                    action == "toggle_pause" ? ControlAction::TogglePause : ControlAction::Start, now);
            } else if (action == "eof" && request["revision"].get<std::uint64_t>() != control_.Revision()) {
                result = {false, "stale_revision"}; // A finished source must not end a newer operator run.
            } else {
                result = LocalAction(action == "stop" ? ControlAction::Stop :
                                     action == "eof" ? ControlAction::Eof : ControlAction::Pause, now);
            }
        }
        commands_.push_back({id, canonical, result});
        if (commands_.size() > 128) commands_.pop_front();
        return Reply(result.accepted, result.reason, id, false, now);
    }

    Json RejectMultipart(double now) { return Reply(false, "multipart_not_supported", nullptr, false, now); }

private:
    struct StatusRecord { std::uint64_t seq; double time; };
    struct CommandRecord { std::string id, body; ControlResult result; };
    static bool IsInteger(const Json& value) {
        if (!value.is_number_integer() || value.is_boolean()) return false;
        if (value.is_number_unsigned()) return value.get<std::uint64_t>() <= std::numeric_limits<std::int64_t>::max();
        return value.get<std::int64_t>() >= 0;
    }
    static bool ValidId(const std::string& id) {
        if (id.size() < 38 || id.size() > 56 || id[36] != ':') return false;
        for (std::size_t i = 0; i < 36; ++i) {
            if (i == 8 || i == 13 || i == 18 || i == 23) { if (id[i] != '-') return false; }
            else if (!((id[i] >= '0' && id[i] <= '9') || (id[i] >= 'a' && id[i] <= 'f') ||
                       (id[i] >= 'A' && id[i] <= 'F'))) return false;
        }
        if (id[37] < '1' || id[37] > '9') return false;
        std::uint64_t sequence = 0;
        for (std::size_t i = 37; i < id.size(); ++i) {
            if (id[i] < '0' || id[i] > '9') return false;
            const auto digit = static_cast<std::uint64_t>(id[i] - '0');
            if (sequence > (static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - digit) / 10) return false;
            sequence = sequence * 10 + digit;
        }
        return true;
    }
    bool FreshStatus(std::uint64_t seq, double now) const {
        for (const auto& status : statuses_)
            if (status.seq == seq) return now >= status.time && now - status.time <= 1.0;
        return false;
    }
    Json Reply(bool accepted, const std::string& reason, Json id, bool duplicate, double now) {
        statuses_.push_back({++status_seq_, now});
        if (statuses_.size() > 128) statuses_.pop_front();
        return {{"v", 1}, {"controller_session", session_}, {"revision", control_.Revision()},
                {"status_seq", status_seq_}, {"state", control_.StateName()},
                {"mode_switching", control_.ModeSwitching()},
                {"input_mode", control_.PlannerSelected() ? "planner" : "teleop"},
                {"mode_epoch", control_.ModeEpoch()},
                {"offline_selection_required", control_.OfflineSelectionRequired()},
                {"offline_armed", control_.OfflineArmed()},
                {"offline_reselection_supported", true},
                {"offline_selection_ready", control_.OfflineSelectionReady()},
                {"requested_run", control_.RequestedRun()}, {"source_ready", control_.SourceReady()},
                {"accepted", accepted}, {"reason", reason}, {"id", std::move(id)}, {"duplicate", duplicate}};
    }
    DeploymentControl& control_;
    std::string session_;
    std::uint64_t status_seq_ = 0;
    bool start_blocked_ = false, hold_requested_ = false;
    std::deque<StatusRecord> statuses_;
    std::deque<CommandRecord> commands_;
};

// Construct and Poll only on the input thread. No blocking receive/send, no
// callback thread, and no pose socket sharing. Slow/disconnected clients cannot
// stop keyboard/Unitree processing or policy preparation.
class ControlServer {
public:
    explicit ControlServer(const std::string& bind)
        : protocol_(control_, NewSession()), context_(1), socket_(context_, zmq::socket_type::rep) {
        socket_.set(zmq::sockopt::linger, 0);
        socket_.set(zmq::sockopt::rcvhwm, 16);
        socket_.set(zmq::sockopt::sndhwm, 16);
        socket_.set(zmq::sockopt::maxmsgsize, static_cast<std::int64_t>(2048));
        socket_.bind(bind);
    }
    DeploymentControl& Control() { return control_; }
    ControlProtocol& Protocol() { return protocol_; }
    void Poll() {
        for (int frame = 0; frame < 8; ++frame) {
            if (!pending_reply_.empty()) {
                if (!socket_.send(zmq::buffer(pending_reply_), zmq::send_flags::dontwait)) return;
                pending_reply_.clear();
            }
            zmq::message_t request;
            if (!socket_.recv(request, zmq::recv_flags::dontwait)) return;
            if (socket_.get(zmq::sockopt::rcvmore)) { multipart_ = true; continue; }
            if (multipart_) {
                pending_reply_ = protocol_.RejectMultipart(ControlSteadyNow()).dump();
                multipart_ = false;
            } else {
                pending_reply_ = protocol_.Handle(request.to_string(), ControlSteadyNow()).dump();
            }
        }
        if (!pending_reply_.empty() && socket_.send(zmq::buffer(pending_reply_), zmq::send_flags::dontwait))
            pending_reply_.clear();
    }
private:
    static std::string NewSession() {
        std::random_device random;
        std::ostringstream out;
        out << std::hex << std::setfill('0');
        for (int i = 0; i < 4; ++i) out << std::setw(8) << static_cast<std::uint32_t>(random());
        return out.str();
    }
    DeploymentControl control_;
    ControlProtocol protocol_;
    zmq::context_t context_;
    zmq::socket_t socket_;
    std::string pending_reply_;
    bool multipart_ = false;
};

}  // namespace anchor
#endif
