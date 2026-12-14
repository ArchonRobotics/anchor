// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#include "deployment_control.hpp"
#include "control_server.hpp"
#include "feedback_deployment.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

#define CHECK(expression) do { if (!(expression)) throw std::runtime_error( \
    std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #expression); } while (false)

using anchor::ControlAction;
using anchor::ControlPhase;
using anchor::DeploymentControl;
using anchor::DeploymentState;
using Json = nlohmann::json;

static Json Command(const Json& status, const char* action, int sequence) {
    return {{"v", 1}, {"action", action},
            {"id", "b1765bf3-f16c-4e27-b694-7935f750dc6f:" + std::to_string(sequence)},
            {"controller_session", status["controller_session"]},
            {"revision", status["revision"]}, {"status_seq", status["status_seq"]}};
}

static void TestLegacyObservationContract() {
    const std::vector<std::string> encoder = {"encoder_mode", "sparse_observation_v1"};
    const std::vector<std::string> decoder = {"token_state", "his_base_angular_velocity_10frame_step1",
        "his_body_joint_positions_10frame_step1", "his_body_joint_velocities_10frame_step1",
        "his_last_actions_10frame_step1", "his_gravity_dir_10frame_step1"};
    anchor::feedback::ValidateLegacyObservationLayout(decoder, encoder, 64);
    for (int mutation = 0; mutation < 4; ++mutation) {
        auto d = decoder, e = encoder;
        if (mutation == 0) std::swap(d[2], d[3]);
        if (mutation == 1) e[1] = anchor::feedback::kSparseObservation;
        if (mutation == 2) d.push_back(anchor::feedback::kSourceObservation);
        bool rejected = false;
        try { anchor::feedback::ValidateLegacyObservationLayout(d, e, mutation == 3 ? 32 : 64); }
        catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
    }
}

static void TestPrepareOnlyWithContinuousSource() {
    for (bool source_ready : {false, true}) {
        DeploymentControl c;
        c.RequirePreparedStart(true);
        anchor::ControlProtocol protocol(c, "prepare-session");
        c.Observe(ControlPhase::Ready, 0, source_ready, 0);
        CHECK(!c.Request(ControlAction::Start, 0).accepted);
        const auto status = protocol.Handle(R"({"v":1,"action":"status"})", 0);
        CHECK(protocol.Handle(Command(status, "prepare", 1).dump(), 2)["reason"] == "stale_status");
        const auto fresh = protocol.Handle(R"({"v":1,"action":"status"})", 2);
        const auto prepare = Command(fresh, "prepare", 2);
        CHECK(protocol.Handle(prepare.dump(), 2)["accepted"] == true);
        CHECK(c.StartPolicyRequested() && !c.StreamEnabled());
        for (unsigned tick = 0; tick <= 150; ++tick) {
            c.Observe(ControlPhase::Policy, tick, source_ready, 2 + tick * .02);
            CHECK(!c.StreamEnabled() && !c.SourceReady());
            CHECK(c.State() == (tick < 50 ? DeploymentState::Preparing : DeploymentState::Standing));
        }
        CHECK(!c.RequestedRun());
        CHECK(protocol.Handle(prepare.dump(), 5.1)["duplicate"] == true);
        CHECK(!c.RequestedRun());
        CHECK(protocol.Handle(Command(fresh, "prepare", 3).dump(), 5.1)["reason"] == "stale_revision");
        auto standing = protocol.Handle(R"({"v":1,"action":"status"})", 5.1);
        protocol.LocalAction(ControlAction::Pause, 5.1);
        standing = protocol.Handle(R"({"v":1,"action":"status"})", 5.1);
        CHECK(protocol.Handle(Command(standing, "prepare", 4).dump(), 5.1)["reason"] == "pause_priority");
        protocol.BeginCycle();
        CHECK(protocol.Handle(Command(standing, "start", 5).dump(), 5.2)["accepted"] == true);
        c.Observe(ControlPhase::Policy, 200, true, 6.2);
        CHECK(c.State() == DeploymentState::WaitSource);
        c.Observe(ControlPhase::Policy, 201, true, 6.22);
        CHECK(c.State() == DeploymentState::Tracking);
        c.Request(ControlAction::Stop, 6.3);
        CHECK(!c.Request(ControlAction::Prepare, 6.4).accepted);
    }
}

static void TestPreparationAndRevocation() {
    DeploymentControl c;
    CHECK(!c.Request(ControlAction::Start, 0).accepted);
    c.Observe(ControlPhase::Ready, 7, false, 0);
    CHECK(c.Request(ControlAction::Start, 0).accepted);
    CHECK(c.StartPolicyRequested() && !c.StreamEnabled());
    c.Observe(ControlPhase::Policy, 56, false, .98);
    CHECK(c.State() == DeploymentState::Preparing && !c.StreamEnabled());
    c.Observe(ControlPhase::Policy, 57, true, 1.0);
    CHECK(c.State() == DeploymentState::WaitSource && c.StreamEnabled());
    CHECK(!c.SourceReady());  // A pre-enable window must not satisfy the gate.
    c.Observe(ControlPhase::Policy, 58, true, 1.02);
    CHECK(c.State() == DeploymentState::Tracking);
    CHECK(c.Request(ControlAction::Pause, 1.03).accepted);
    CHECK(c.State() == DeploymentState::Standing && !c.RequestedRun());
    c.Observe(ControlPhase::Policy, 100, true, 2);
    CHECK(!c.StreamEnabled());  // Continuing packets cannot undo PAUSE.
    CHECK(c.Request(ControlAction::Start, 2).accepted);
    c.Observe(ControlPhase::Policy, 149, true, 2.98);
    CHECK(!c.StreamEnabled());
    c.Observe(ControlPhase::Policy, 150, false, 3);
    c.Observe(ControlPhase::Policy, 200, false, 4.999);
    CHECK(c.StreamEnabled());
    c.Observe(ControlPhase::Policy, 201, false, 5);
    CHECK(!c.RequestedRun() && c.State() == DeploymentState::Standing);
    c.Observe(ControlPhase::Policy, 202, true, 5.01);
    CHECK(!c.StreamEnabled());
    c.Request(ControlAction::Start, 5.02);
    c.Observe(ControlPhase::Policy, 252, false, 6.02);
    c.Observe(ControlPhase::Policy, 253, true, 6.04);
    CHECK(c.SourceReady());
    c.Observe(ControlPhase::Policy, 254, false, 6.06);
    CHECK(!c.RequestedRun());
    c.Request(ControlAction::Start, 7);
    c.Request(ControlAction::Eof, 7.1);
    c.Observe(ControlPhase::Policy, 400, true, 8);
    CHECK(!c.RequestedRun());
    c.Request(ControlAction::Stop, 8);
    CHECK(c.Stopped() && !c.Request(ControlAction::Start, 8.1).accepted);
    c.Observe(ControlPhase::Ready, 400, true, 9);
    CHECK(c.Stopped());
}

static void TestProtocol() {
    DeploymentControl c;
    anchor::ControlProtocol protocol(c, "test-session");
    auto status = protocol.Handle(R"({"v":1,"action":"status"})", 10);
    auto not_ready = Command(status, "start", 1);
    CHECK(protocol.Handle(not_ready.dump(), 10.1)["reason"] == "not_ready");
    c.Observe(ControlPhase::Ready, 0, false, 10.2);
    status = protocol.Handle(R"({"v":1,"action":"status"})", 10.2);
    auto wrong_session = Command(status, "start", 2);
    wrong_session["controller_session"] = "old-process";
    CHECK(protocol.Handle(wrong_session.dump(), 10.3)["reason"] == "wrong_controller_session");
    auto expired = Command(status, "start", 3);
    CHECK(protocol.Handle(expired.dump(), 11.201)["reason"] == "stale_status");
    status = protocol.Handle(R"({"v":1,"action":"status"})", 12);
    auto start = Command(status, "start", 4);
    const auto ack = protocol.Handle(start.dump(), 12.1);
    CHECK(ack["accepted"] == true && ack["state"] == "PREPARING");
    const auto revision = c.Revision();
    const auto duplicate = protocol.Handle(start.dump(), 14);
    CHECK(duplicate["accepted"] == true && duplicate["duplicate"] == true);
    CHECK(c.Revision() == revision);  // Retry cannot restart preparation.
    auto conflict = start;
    conflict["action"] = "stop";
    CHECK(protocol.Handle(conflict.dump(), 14)["reason"] == "id_conflict");
    auto pause = Command(status, "pause", 5);  // Old revision and status allowed.
    CHECK(protocol.Handle(pause.dump(), 14)["accepted"] == true);
    CHECK(!c.RequestedRun());
    auto old_start = Command(status, "start", 6);
    CHECK(protocol.Handle(old_start.dump(), 14)["reason"] == "stale_revision");
    CHECK(protocol.Handle(start.dump(), 14)["duplicate"] == true);
    CHECK(!c.RequestedRun());  // An accepted pre-pause id is never applied twice.
    status = protocol.Handle(R"({"v":1,"action":"status"})", 14);
    CHECK(protocol.Handle(Command(status, "start", 7).dump(), 14)["reason"] == "pause_priority");
    protocol.BeginCycle();
    CHECK(protocol.Handle(Command(status, "start", 8).dump(), 14)["accepted"] == true);
    CHECK(protocol.Handle(Command(status, "eof", 80).dump(), 14)["reason"] == "stale_revision");
    CHECK(c.RequestedRun()); // A previous motion's delayed EOF cannot cancel this START.
    auto stop = Command(status, "stop", 9);
    CHECK(protocol.Handle(stop.dump(), 15)["accepted"] == true);
    CHECK(c.Stopped());
    protocol.BeginCycle();
    status = protocol.Handle(R"({"v":1,"action":"status"})", 16);
    CHECK(protocol.Handle(Command(status, "start", 10).dump(), 16)["reason"] == "stopped");

    for (const std::string& bad : {
            std::string("{"), std::string("[]"), std::string(2049, ' '),
            std::string(R"({"v":true,"action":"status"})"),
            std::string(R"({"v":1.0,"action":"status"})"),
            std::string(R"({"v":1,"action":"status","extra":0})"),
            std::string(R"({"v":1,"v":1,"action":"status"})")})
        CHECK(protocol.Handle(bad, 16)["accepted"] == false);
    auto malformed = Command(status, "pause", 11);
    malformed["revision"] = -1;
    CHECK(protocol.Handle(malformed.dump(), 16)["accepted"] == false);
    malformed = Command(status, "pause", 11);
    malformed["status_seq"] = true;
    CHECK(protocol.Handle(malformed.dump(), 16)["accepted"] == false);
    malformed = Command(status, "pause", 11);
    malformed["id"] = "not-a-uuid:1";
    CHECK(protocol.Handle(malformed.dump(), 16)["accepted"] == false);
    malformed = Command(status, "pause", 11);
    malformed["action"] = "START";
    CHECK(protocol.Handle(malformed.dump(), 16)["reason"] == "invalid_action");

    DeploymentControl ready;
    ready.Observe(ControlPhase::Ready, 0, false, 20);
    anchor::ControlProtocol bounded(ready, "new-session");
    status = bounded.Handle(R"({"v":1,"action":"status"})", 20);
    for (int i = 0; i < 128; ++i) bounded.Handle(R"({"v":1,"action":"status"})", 20);
    CHECK(bounded.Handle(Command(status, "start", 12).dump(), 20)["reason"] == "stale_status");
}

static void TestWirelessEdges() {
    anchor::WirelessControlEdges edges;
    using E = anchor::WirelessControlEdges;
    CHECK(!edges.Update(E::kStart, true).start);
    CHECK(!edges.Update(E::kStart, true).start);
    edges.Update(0, true);
    CHECK(edges.Update(E::kStart, true).start);
    CHECK(!edges.Update(E::kStart, true).start);
    edges.Update(0, false);
    CHECK(!edges.Update(E::kStart, true).start);
    edges.Update(0, true);
    auto both = edges.Update(E::kStart | E::kPause, true);
    CHECK(both.pause && !both.start);
    edges.Update(E::kPause, true);
    CHECK(!edges.Update(E::kStart | E::kPause, true).start);
    edges.Update(0, true);
    both = edges.Update(E::kStart | E::kStop, true);
    CHECK(both.stop && !both.start);
    edges.Update(0, false);
    CHECK(edges.Update(E::kStop, true).stop);
}

static Json Receive(anchor::ControlServer& server, zmq::socket_t& client) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        server.Poll();
        zmq::message_t reply;
        if (client.recv(reply, zmq::recv_flags::dontwait)) return Json::parse(reply.to_string());
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("REP test reply timeout");
}

static void TestRealRepTransport() {
    const auto path = "/tmp/anchor-control-test-" + std::to_string(getpid()) + ".sock";
    const auto endpoint = "ipc://" + path;
    {
        anchor::ControlServer server(endpoint);
        server.Control().Observe(ControlPhase::Ready, 0, false, anchor::ControlSteadyNow());
        zmq::context_t context(1);
        zmq::socket_t client(context, zmq::socket_type::req);
        client.set(zmq::sockopt::linger, 0);
        client.connect(endpoint);
        server.Protocol().BeginCycle();
        CHECK(client.send(zmq::buffer(std::string(R"({"v":1,"action":"status"})")), zmq::send_flags::none));
        const auto status = Receive(server, client);
        CHECK(status["accepted"] == true && status["state"] == "READY");
        const auto start = Command(status, "start", 20).dump();
        CHECK(client.send(zmq::buffer(start), zmq::send_flags::none));
        CHECK(Receive(server, client)["accepted"] == true);
        CHECK(client.send(zmq::buffer(start), zmq::send_flags::sndmore));
        CHECK(client.send(zmq::buffer(std::string("extra")), zmq::send_flags::none));
        CHECK(Receive(server, client)["reason"] == "multipart_not_supported");
        CHECK(client.send(zmq::buffer(std::string(R"({"v":1,"action":"status"})")), zmq::send_flags::none));
        CHECK(Receive(server, client)["state"] == "PREPARING");
    }
    std::filesystem::remove(path);
}

static void TestHybridModeLifecycle() {
    DeploymentControl c;
    c.EnableModeSwitching(); c.RequirePreparedStart(true);
    anchor::ControlProtocol p(c, "hybrid-session");
    c.Observe(ControlPhase::Ready,0,false,0.);
    CHECK(c.PlannerSelected());
    CHECK(!c.Request(ControlAction::SwitchMode,0.).accepted);
    CHECK(!c.Request(ControlAction::Start,0.).accepted);
    CHECK(c.Request(ControlAction::Prepare,0.).accepted);
    c.Observe(ControlPhase::Policy,49,false,.98);
    CHECK(!c.StreamEnabled());
    CHECK(!c.Request(ControlAction::SwitchMode,.99).accepted);
    c.Observe(ControlPhase::Policy,50,false,1.);
    CHECK(c.State()==DeploymentState::Standing);
    CHECK(c.PlannerSelected() && !c.RequestedRun() && !c.StreamEnabled());
    c.Observe(ControlPhase::Policy,51,true,1.02);
    CHECK(c.State()==DeploymentState::Standing && !c.SourceReady());
    CHECK(c.Request(ControlAction::Prepare,1.02).reason=="already_standing");
    const auto stale=p.Handle(R"({"v":1,"action":"status"})",1.02);
    CHECK(c.Request(ControlAction::SwitchMode,1.03).accepted);
    CHECK(!c.PlannerSelected() && !c.StreamEnabled());
    CHECK(p.Handle(Command(stale,"switch_mode",100).dump(),1.04)["reason"]=="stale_revision");
    c.Observe(ControlPhase::Policy,101,false,2.02);
    c.Observe(ControlPhase::Policy,102,true,2.04);
    CHECK(c.State()==DeploymentState::Tracking);
    p.BeginCycle();
    CHECK(p.LocalAction(ControlAction::TogglePause,2.05).accepted);
    CHECK(!p.LocalAction(ControlAction::SwitchMode,2.05).accepted);
    CHECK(!c.RequestedRun() && !c.PlannerSelected());
    p.BeginCycle();
    CHECK(p.LocalAction(ControlAction::TogglePause,2.06).accepted);
    CHECK(!c.StreamEnabled());
    c.Observe(ControlPhase::Policy,152,false,3.04);
    c.Observe(ControlPhase::Policy,153,false,5.05);
    CHECK(!c.RequestedRun()); // No source -> hold, never automatic resumption.
    c.Observe(ControlPhase::Policy,154,true,5.06);
    CHECK(!c.StreamEnabled());
    p.BeginCycle();
    CHECK(p.LocalAction(ControlAction::Stop,5.07).accepted);
    CHECK(!p.LocalAction(ControlAction::SwitchMode,5.07).accepted);
    CHECK(!c.Request(ControlAction::Prepare,5.08).accepted);
}

static void TestOfflineSelectionGate() {
    DeploymentControl c;
    c.RequirePreparedStart(true);
    c.RequireOfflineSelection(true);
    anchor::ControlProtocol p(c, "offline-session");
    c.Observe(ControlPhase::Ready, 0, true, 0);
    CHECK(!c.Request(ControlAction::ArmOffline, 0).accepted);
    CHECK(c.Request(ControlAction::Start, 0).reason == "prepare_required");
    CHECK(c.Request(ControlAction::Prepare, 0).accepted);
    c.Observe(ControlPhase::Policy, 50, true, 1.);
    CHECK(c.State() == DeploymentState::Standing && !c.RequestedRun());
    CHECK(c.Request(ControlAction::Start, 1.).reason == "offline_not_ready");
    const auto before = p.Handle(R"({"v":1,"action":"status"})", 1.);
    CHECK(p.Handle(Command(before, "arm_offline", 1).dump(), 2.1)["reason"] == "stale_status");
    const auto fresh = p.Handle(R"({"v":1,"action":"status"})", 2.1);
    CHECK(p.Handle(Command(fresh, "arm_offline", 2).dump(), 2.1)["accepted"] == true);
    CHECK(c.OfflineArmed() && !c.RequestedRun() && !c.StreamEnabled());
    CHECK(p.Handle(Command(fresh, "start", 3).dump(), 2.1)["reason"] == "stale_revision");
    const auto ready = p.Handle(R"({"v":1,"action":"status"})", 2.2);
    CHECK(p.Handle(Command(ready, "start", 4).dump(), 2.2)["accepted"] == true);
    c.Observe(ControlPhase::Policy, 100, true, 3.2);
    c.Observe(ControlPhase::Policy, 101, true, 3.22);
    CHECK(c.State() == DeploymentState::Tracking);
    CHECK(!c.Request(ControlAction::ArmOffline, 3.22).accepted);
    const auto old_run = p.Handle(R"({"v":1,"action":"status"})", 3.23);
    p.BeginCycle();
    CHECK(p.Handle(Command(old_run, "disarm_offline", 5).dump(), 3.23)["accepted"] == true);
    CHECK(p.HoldRequestedThisCycle());
    CHECK(c.State() == DeploymentState::Standing && !c.OfflineArmed() && !c.StreamEnabled());
    CHECK(!c.Stopped() && !c.OfflineSelectionReady());
    CHECK(p.Handle(Command(old_run, "start", 6).dump(), 3.24)["reason"] == "stale_revision");
    CHECK(p.Handle(Command(old_run, "eof", 7).dump(), 3.24)["reason"] == "stale_revision");
    c.Observe(ControlPhase::Policy, 150, true, 4.2);
    CHECK(c.Request(ControlAction::ArmOffline, 4.2).reason == "standing_settling");
    c.Observe(ControlPhase::Policy, 151, true, 4.22);
    CHECK(c.OfflineSelectionReady());
    CHECK(c.Request(ControlAction::Start, 4.22).reason == "offline_not_ready");
    CHECK(c.Request(ControlAction::ArmOffline, 4.22).accepted);
    CHECK(!c.RequestedRun());  // Selecting/rearming never starts the next clip.
    c.Request(ControlAction::Eof, 4.3);
    CHECK(c.State() == DeploymentState::Standing && c.OfflineArmed() && !c.RequestedRun());
    c.Request(ControlAction::Stop, 4.4);
    CHECK(!c.Request(ControlAction::ArmOffline, 4.5).accepted);
}

int main() {
    TestHybridModeLifecycle();
    TestLegacyObservationContract();
    try {
        TestPrepareOnlyWithContinuousSource();
        TestOfflineSelectionGate();
        TestPreparationAndRevocation();
        TestProtocol();
        TestWirelessEdges();
        TestRealRepTransport();
        std::cout << "deployment control reducer/protocol/wireless/REP tests PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
