// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// Production input wiring only: real pose PUB/SUB and control REQ/REP, with
// simulated controller phases/tick counts. No G1Deploy, DDS, planner or inference.
#include "input_interface/zmq_endpoint_interface.hpp"
#include "input_interface/keyboard_handler.hpp"
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <thread>

#define REQUIRE(expression) do { if (!(expression)) throw std::runtime_error( \
    std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #expression); } while (false)

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

// Keep the endpoint's existing terminal/logging side effects away from the
// caller's terminal and working tree. This is a local pseudo-terminal, not a robot.
struct TestScope {
    std::filesystem::path previous = std::filesystem::current_path(), folder;
    int saved_stdin = -1, master = -1;
    TestScope() {
        char pattern[] = "/tmp/anchor-endpoint-test-XXXXXX";
        const char* created = mkdtemp(pattern);
        REQUIRE(created);
        folder = created;
        std::filesystem::current_path(folder);
        saved_stdin = dup(STDIN_FILENO);
        master = posix_openpt(O_RDWR | O_NOCTTY);
        REQUIRE(saved_stdin >= 0 && master >= 0);
        REQUIRE(grantpt(master) == 0 && unlockpt(master) == 0);
        const int slave = open(ptsname(master), O_RDWR | O_NOCTTY);
        REQUIRE(slave >= 0 && dup2(slave, STDIN_FILENO) >= 0);
        close(slave);
    }
    ~TestScope() {
        if (saved_stdin >= 0) { dup2(saved_stdin, STDIN_FILENO); close(saved_stdin); }
        if (master >= 0) close(master);
        std::filesystem::current_path(previous);
        std::error_code ignored;
        std::filesystem::remove_all(folder, ignored);
    }
};

static std::string PosePacket(std::int64_t first, bool valid_quaternion = true) {
    Json header = {{"v", 5}, {"endian", is_little_endian() ? "le" : "be"}, {"count", 5},
        {"fields", Json::array({
            {{"name", "sparse_position"}, {"dtype", "f32"}, {"shape", {5, 5, 3}}},
            {{"name", "sparse_orientation"}, {"dtype", "f32"}, {"shape", {5, 5, 4}}},
            {{"name", "frame_index"}, {"dtype", "i64"}, {"shape", {5}}}
        })}};
    const auto json = header.dump();
    REQUIRE(json.size() < ZMQPackedMessageSubscriber::HEADER_SIZE);
    std::string packet = "pose";
    packet.resize(4 + ZMQPackedMessageSubscriber::HEADER_SIZE, '\0');
    std::memcpy(packet.data() + 4, json.data(), json.size());
    std::array<float, 75> position{};
    std::array<float, 100> quaternion{};
    std::array<std::int64_t, 5> frames{};
    for (int i = 0; i < 25; ++i) {
        position[i * 3 + 2] = 1.f;
        quaternion[i * 4] = valid_quaternion ? 1.f : 0.f;
    }
    for (int i = 0; i < 5; ++i) frames[i] = first + i;
    for (const auto& block : {std::pair<const void*, std::size_t>{position.data(), sizeof(position)},
                             {quaternion.data(), sizeof(quaternion)}, {frames.data(), sizeof(frames)}})
        packet.append(static_cast<const char*>(block.first), block.second);
    return packet;
}

class Fixture {
public:
    explicit Fixture(const std::filesystem::path& folder, bool offline = false, bool hybrid = false)
        : context(1), pose(context, zmq::socket_type::pub), client(context, zmq::socket_type::req) {
        pose.set(zmq::sockopt::linger, 0);
        pose.bind("tcp://127.0.0.1:*");
        const auto address = pose.get(zmq::sockopt::last_endpoint);
        const auto port = std::stoi(address.substr(address.rfind(':') + 1));
        auto motion = std::make_shared<MotionSequence>();
        motion->name = "test-standing";
        motion->ReserveCapacity(1);
        motion->timesteps = 1;
        motion->SetEncodeMode(0);
        motion->BodyQuaternions(0)[0] = {1., 0., 0., 0.};
        reader.motions.push_back(motion);
        current = motion;
        heading.SetData(HeadingState{});
        movement.SetData(MovementState{});
        endpoint = std::make_unique<ZMQEndpointInterface>("127.0.0.1", port);
        const auto control_address = "ipc://" + (folder / "control.sock").string();
        endpoint->EnableManagedControl(control_address, offline);
        if(hybrid) endpoint->EnableHybrid(PlannerTuning{});
        endpoint->ConfigureSparseTiming(SparseTimingOptions{});
        Tick();  // Bind REP on the same thread that will own update/handle_input.
        client.set(zmq::sockopt::linger, 0);
        client.connect(control_address);
        Pump(100);  // Allow the real pose SUB subscription to reach the PUB.
    }

    void PlannerReady() { planner_state.initialized=true; }
    bool PlannerEnabled() const { return planner_state.enabled; }
    double HeadingDelta() const { return heading.GetDataWithTime().data->delta_heading; }
    MovementState Movement() const { return *movement.GetDataWithTime().data; }
    void Tick() {
        endpoint->UpdateWirelessRemote(remote.data(), remote.size(), true);
        endpoint->update();
        endpoint->handle_input(reader, current, cursor, op, reinitialize, heading,
                               false, planner_state, movement, motion_mutex, report_temperature);
    }
    void Pump(int milliseconds, bool publish = false) {
        const auto until = Clock::now() + std::chrono::milliseconds(milliseconds);
        do {
            if (publish) Publish();
            Tick();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } while (Clock::now() < until);
    }
    void Wait(const std::function<bool()>& ready, int milliseconds = 1200) {
        const auto until = Clock::now() + std::chrono::milliseconds(milliseconds);
        while (!ready()) {
            REQUIRE(Clock::now() < until);
            Tick();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    Json Exchange(const Json& request) {
        REQUIRE(client.send(zmq::buffer(request.dump()), zmq::send_flags::dontwait));
        Json result;
        Wait([&] {
            zmq::message_t reply;
            if (!client.recv(reply, zmq::recv_flags::dontwait)) return false;
            result = Json::parse(reply.to_string());
            return true;
        });
        return result;
    }
    Json Status() { return Exchange({{"v", 1}, {"action", "status"}}); }
    Json Command(const char* action, const Json* previous_status = nullptr, Json input = nullptr) {
        const auto status = previous_status ? *previous_status : Status();
        Json request={{"v", 1}, {"action", action},
            {"id", "184a9193-a960-4df9-b346-d1ad4f824457:" + std::to_string(++command_sequence)},
            {"controller_session", status["controller_session"]},
            {"revision", status["revision"]}, {"status_seq", status["status_seq"]}};
        if(input!=nullptr) request["input"]=input;
        return Exchange(request);
    }
    void Publish(bool valid = true) {
        REQUIRE(pose.send(zmq::buffer(PosePacket(pose_frame++, valid)), zmq::send_flags::dontwait));
    }
    void Buttons(std::uint16_t buttons) {
        remote[2] = static_cast<std::uint8_t>(buttons);
        remote[3] = static_cast<std::uint8_t>(buttons >> 8);
        Tick();
    }
    void PrepareAndReceive() {
        const auto baseline = op.policy_tick.load();
        for (std::uint64_t tick = 1; tick < 50; ++tick) {
            op.policy_tick = baseline + tick;
            Tick();
            REQUIRE(!endpoint->HasSparseHumanControl() && !endpoint->use_zmq_stream);
        }
        op.policy_tick = baseline + 50;
        Tick();
        REQUIRE(endpoint->use_zmq_stream);
        Pump(30);
        REQUIRE(!endpoint->HasSparseHumanControl());  // Pre-enable buffered window was discarded.
        Publish(false);
        Pump(30);
        REQUIRE(!endpoint->HasSparseHumanControl());  // Existing quaternion validation remains active.
        Publish();
        Wait([&] { return endpoint->HasSparseHumanControl(); });
        const auto status = Status();
        REQUIRE(status["state"] == "TRACKING" && status["source_ready"] == true);
        REQUIRE(endpoint->GetSparseHumanWindow().first);
    }
    void CheckStandingCancellation() {
        REQUIRE(!endpoint->use_zmq_stream && !endpoint->HasSparseHumanControl());
        REQUIRE(endpoint->ConsumeSparseHumanExitHoldRequest());
        REQUIRE(!endpoint->ConsumeSparseHumanExitHoldRequest());
        REQUIRE(!op.pause.load() && op.control_phase.load() == 2);
        const auto status = Status();
        REQUIRE(status["requested_run"] == false && status["state"] == "STANDING");
        Pump(40, true);
        REQUIRE(!endpoint->HasSparseHumanControl() && !endpoint->use_zmq_stream);
        REQUIRE(Status()["requested_run"] == false);
        Pump(40);  // Drain already sent packets before the next preparation gate.
    }

    OperatorState op;
    std::unique_ptr<ZMQEndpointInterface> endpoint;
private:
    zmq::context_t context;
    zmq::socket_t pose, client;
    MotionDataReader reader;
    std::shared_ptr<const MotionSequence> current;
    int cursor = 0, command_sequence = 0;
    std::int64_t pose_frame = 1000;
    bool reinitialize = false, report_temperature = false;
    PlannerState planner_state;
    DataBuffer<HeadingState> heading;
    DataBuffer<MovementState> movement;
    std::mutex motion_mutex;
    std::array<std::uint8_t, 40> remote{};
};

static void TestHybridDirectTeleop(const std::filesystem::path& folder) {
    Fixture f(folder,false,true);
    f.op.control_phase=1; f.Tick();
    f.endpoint->PushStdinChar('S'); f.Tick();
    f.op.control_phase=2; f.op.policy_tick=50; f.Tick();
    f.CheckStandingCancellation();
    REQUIRE(!f.PlannerEnabled());
    f.endpoint->PushStdinChar('M'); f.Tick();
    REQUIRE(f.Status()["input_mode"]=="teleop");
    f.PrepareAndReceive();
    REQUIRE(!f.PlannerEnabled());
}

static void TestHybridEndpoint(const std::filesystem::path& folder) {
    Fixture f(folder,false,true);
    f.op.control_phase=1; f.Tick();
    REQUIRE(f.Status()["input_mode"]=="planner");
    REQUIRE(f.Command("prepare")["accepted"]==true);
    const auto axes=Json::array({0.,1.,0.,1,1});
    REQUIRE(f.Command("planner_input",nullptr,axes)["reason"]=="planner_input_disabled");
    f.op.control_phase=2; f.op.policy_tick=50; f.Tick();
    f.CheckStandingCancellation();
    REQUIRE(!f.PlannerEnabled());
    REQUIRE(f.Command("planner_input",nullptr,axes)["reason"]=="planner_input_disabled");
    f.endpoint->PushStdinChar('w'); f.endpoint->PushStdinChar('q'); f.Tick();
    f.op.policy_tick+=500; f.Tick();
    REQUIRE(f.Status()["state"]=="STANDING");
    REQUIRE(!f.PlannerEnabled() && !f.endpoint->use_zmq_stream);
    REQUIRE(f.HeadingDelta()==0. && f.Movement().locomotion_mode==0);
    f.endpoint->PushStdinChar('\n'); f.Tick();
    f.op.policy_tick+=50; f.Tick();
    REQUIRE(f.PlannerEnabled());
    REQUIRE(!f.endpoint->use_zmq_stream);
    f.PlannerReady(); f.Tick();
    REQUIRE(f.Status()["state"]=="TRACKING");
    // The live-input route must forward the same bindings as standalone Planner.
    f.endpoint->PushStdinChar('a'); f.Tick();
    REQUIRE(f.Movement().movement_direction[0]==0.);
    REQUIRE(f.Movement().movement_direction[1]==1.);
    REQUIRE(f.Movement().facing_direction[1]==0.);
    f.endpoint->PushStdinChar('D'); f.Tick();
    REQUIRE(f.Movement().movement_direction[1]==-1.);
    f.endpoint->PushStdinChar(','); f.Tick(); f.Pump(30);
    REQUIRE(f.Movement().movement_direction[0]>.99);
    REQUIRE(f.Movement().facing_direction[1]>0.);
    f.endpoint->PushStdinChar('q'); f.Tick();
    REQUIRE(f.Movement().locomotion_mode==0);
    REQUIRE((f.Movement().movement_direction==std::array<double,3>{}));
    f.Pump(510);
    REQUIRE(f.Movement().locomotion_mode==0);
    // Pause/resume releases keyboard ownership before the Pico-input checks.
    REQUIRE(f.Command("toggle_pause")["accepted"]==true);
    REQUIRE(f.Command("toggle_pause")["accepted"]==true);
    f.op.policy_tick+=50; f.Tick(); f.PlannerReady(); f.Tick();
    REQUIRE(f.Command("planner_input",nullptr,Json::array({0.,0.,0.,1,1}))["accepted"]==true);
    REQUIRE(f.Command("planner_input",nullptr,Json::array({0.,0.,0.,1,1}))["reason"]=="stale_input_clock");
    REQUIRE(f.Command("planner_input",nullptr,Json::array({0.,2.,0.,1,2}))["reason"]=="invalid_axes");
    // The turn dead zone matches Unitree's .05, not the translation .1.
    REQUIRE(f.Command("planner_input",nullptr,Json::array({0.,0.,.06,1,3}))["accepted"]==true);
    f.Pump(80);
    REQUIRE(f.Movement().locomotion_mode==0);
    REQUIRE(f.Movement().facing_direction[1]<0.);
    REQUIRE(f.Command("planner_input",nullptr,Json::array({0.,1.,0.,1,4}))["accepted"]==true);
    f.Pump(240);
    REQUIRE(f.Movement().locomotion_mode==1);
    REQUIRE(f.Movement().movement_speed>0. && f.Movement().movement_speed<=.3);
    f.Pump(120); // Stationary device packet clock cannot keep locomotion alive.
    REQUIRE(f.Movement().locomotion_mode==0);
    REQUIRE(f.Status()["requested_run"]==false);
    REQUIRE(f.Command("toggle_pause")["accepted"]==true);
    f.op.policy_tick+=50; f.Tick(); f.PlannerReady(); f.Tick();

    f.Publish(); f.Pump(40);
    REQUIRE(!f.endpoint->HasSparseHumanControl());
    f.endpoint->PushStdinChar('M'); f.Tick();
    REQUIRE(f.Status()["input_mode"]=="teleop");
    REQUIRE(!f.PlannerEnabled());
    REQUIRE(!f.endpoint->use_zmq_stream);
    f.PrepareAndReceive();
    REQUIRE(f.Command("switch_mode")["accepted"]==true);
    REQUIRE(!f.endpoint->HasSparseHumanControl());
    f.op.policy_tick+=50; f.Tick(); f.PlannerReady(); f.Tick();
    REQUIRE(f.PlannerEnabled());
    REQUIRE(f.Status()["input_mode"]=="planner");
    REQUIRE(f.Command("toggle_pause")["accepted"]==true);
    REQUIRE(!f.PlannerEnabled());
    REQUIRE(!f.Status()["requested_run"].get<bool>());
    f.Publish(); f.Pump(30);
    REQUIRE(!f.PlannerEnabled() && !f.endpoint->HasSparseHumanControl());
    REQUIRE(f.Command("stop")["accepted"]==true);
    REQUIRE(!f.Command("switch_mode")["accepted"].get<bool>());
}

static void TestLegacyKeyboardBindings() {
    for (char key : std::string("aAdD,.<>")) {
        SimpleKeyboard input;
        input.use_planner=true;
        input.planner_use_movement_mode=LocomotionMode::SLOW_WALK;
        MotionDataReader reader;
        auto motion=std::make_shared<MotionSequence>();
        motion->name="planner_motion";
        reader.motions.push_back(motion);
        std::shared_ptr<const MotionSequence> current=motion;
        OperatorState op;
        PlannerState planner;
        planner.enabled=true; planner.initialized=true;
        DataBuffer<HeadingState> heading;
        heading.SetData(HeadingState{});
        DataBuffer<MovementState> movement;
        std::mutex mutex;
        int frame=0;
        bool reheading=false, report=false;
        input.PushStdinChar(key); input.update();
        input.handle_input(reader,current,frame,op,reheading,heading,true,planner,movement,mutex,report);
        const auto command=*movement.GetDataWithTime().data;
        REQUIRE(command.locomotion_mode==static_cast<int>(LocomotionMode::SLOW_WALK));
        if (key=='a'||key=='A'||key=='d'||key=='D') {
            REQUIRE(command.movement_direction[0]==0.);
            REQUIRE(command.movement_direction[1]==((key=='a'||key=='A')?1.:-1.));
            REQUIRE(command.facing_direction[0]==1. && command.facing_direction[1]==0.);
        } else {
            const double angle=(key==','||key=='<')?.1:-.1;
            REQUIRE(std::abs(command.movement_direction[0]-std::cos(angle))<1e-12);
            REQUIRE(std::abs(command.movement_direction[1]-std::sin(angle))<1e-12);
            REQUIRE(command.movement_direction==command.facing_direction);
        }
    }
}

int main() {
    try {
        { TestScope scope; TestLegacyKeyboardBindings(); }
        { TestScope scope; TestHybridDirectTeleop(scope.folder); }
        { TestScope scope; TestHybridEndpoint(scope.folder); }
        TestScope scope;
        {
            Fixture offline(scope.folder, true);
            offline.op.control_phase = 1;
            offline.op.start_permitted = true;
            offline.Tick();
            REQUIRE(offline.Status()["offline_selection_required"] == true);
            REQUIRE(offline.Command("start")["reason"] == "prepare_required");
            offline.endpoint->PushStdinChar('S'); offline.Tick();
            REQUIRE(offline.op.start.load());
            offline.op.control_phase = 2;
            offline.op.policy_tick = 50;
            offline.Tick();
            REQUIRE(offline.Status()["state"] == "STANDING");
            offline.endpoint->PushStdinChar('A'); offline.Tick();
            REQUIRE(offline.Status()["requested_run"] == false);
            offline.Buttons(anchor::WirelessControlEdges::kR2);
            REQUIRE(offline.Status()["requested_run"] == false);
            offline.Buttons(0);
            REQUIRE(offline.Command("arm_offline")["accepted"] == true);
            REQUIRE(offline.Status()["requested_run"] == false);
            offline.endpoint->PushStdinChar('A'); offline.Tick();
            REQUIRE(offline.Status()["requested_run"] == true);
            offline.PrepareAndReceive();
            offline.endpoint->PushStdinChar('B'); offline.Tick();
            offline.CheckStandingCancellation();
            offline.Buttons(anchor::WirelessControlEdges::kR2);
            REQUIRE(offline.Status()["requested_run"] == true);
            offline.PrepareAndReceive();
            offline.Buttons(anchor::WirelessControlEdges::kL1);
            offline.CheckStandingCancellation();
            offline.Buttons(0);
            offline.endpoint->PushStdinChar('A'); offline.endpoint->PushStdinChar('B');
            offline.Tick();
            REQUIRE(offline.Status()["requested_run"] == false);
            offline.Buttons(anchor::WirelessControlEdges::kR2 | anchor::WirelessControlEdges::kL1);
            REQUIRE(offline.Status()["requested_run"] == false);
            offline.Buttons(0);
            offline.Buttons(anchor::WirelessControlEdges::kR2);
            offline.PrepareAndReceive();
            REQUIRE(offline.Command("disarm_offline")["accepted"] == true);
            offline.CheckStandingCancellation();
            REQUIRE(!offline.op.stop.load() && !offline.Status()["offline_armed"].get<bool>());
            const auto disarm_tick = offline.op.policy_tick.load();
            offline.Buttons(0);
            offline.Buttons(anchor::WirelessControlEdges::kR2);
            offline.endpoint->PushStdinChar('A'); offline.Tick();
            REQUIRE(offline.Status()["requested_run"] == false);
            offline.op.policy_tick = disarm_tick + 49; offline.Tick();
            REQUIRE(offline.Command("arm_offline")["reason"] == "standing_settling");
            offline.op.policy_tick = disarm_tick + 50; offline.Tick();
            REQUIRE(offline.Status()["offline_selection_ready"] == true);
            REQUIRE(offline.Command("arm_offline")["accepted"] == true);
            offline.Buttons(anchor::WirelessControlEdges::kR2);  // Still held: no new start.
            REQUIRE(offline.Status()["requested_run"] == false);
            offline.Buttons(0);
            offline.Buttons(anchor::WirelessControlEdges::kR2);
            offline.PrepareAndReceive();  // New stream discards previously buffered windows.
        }
        Fixture f(scope.folder);
        REQUIRE(f.Command("start")["accepted"] == false);
        REQUIRE(!f.op.start.load() && !f.endpoint->use_zmq_stream);
        f.op.control_phase = 1;
        f.op.start_permitted = false;
        REQUIRE(f.Command("start")["accepted"] == false);
        const auto not_ready_ticket = f.Status();
        f.op.start_permitted = true;
        f.Tick();
        REQUIRE(!f.op.start.load() && f.Status()["requested_run"] == false);
        REQUIRE(f.Command("start", &not_ready_ticket)["reason"] == "stale_revision");

        // Continuous PNL packets cannot skip manual preparation or start tracking.
        REQUIRE(f.Command("start")["reason"] == "prepare_required");
        REQUIRE(write(scope.master, "\n", 1) == 1);  // Enter cannot skip standing.
        f.Pump(30, true);
        REQUIRE(!f.op.start.load() && !f.endpoint->use_zmq_stream);
        REQUIRE(write(scope.master, "]", 1) == 1);
        f.Wait([&] { return f.op.start.load(); });
        f.op.control_phase = 2;
        for (unsigned tick = 1; tick <= 60; ++tick) {
            f.op.policy_tick = tick;
            f.Publish();
            f.Tick();
            REQUIRE(!f.endpoint->use_zmq_stream && !f.endpoint->HasSparseHumanControl());
        }
        REQUIRE(f.Status()["state"] == "STANDING");
        f.CheckStandingCancellation();
        REQUIRE(write(scope.master, "]", 1) == 1);
        f.Pump(30, true);  // Repeating stand cannot engage teleop.
        REQUIRE(f.Status()["state"] == "STANDING" && !f.endpoint->use_zmq_stream);

        f.Publish();
        f.Pump(60);  // Buffer a legitimate old window while the gate is closed.
        REQUIRE(write(scope.master, "\n", 1) == 1);
        f.Wait([&] { return f.Status()["requested_run"] == true; });
        f.PrepareAndReceive();

        // Robot readiness loss must revoke a live request; recovery is not START.
        f.op.start_permitted = false;
        f.Tick();
        f.CheckStandingCancellation();
        f.op.start_permitted = true;
        f.Pump(20, true);
        REQUIRE(f.Status()["requested_run"] == false);
        f.Pump(40);
        REQUIRE(f.Command("start")["accepted"] == true);
        f.PrepareAndReceive();
        REQUIRE(f.Command("pause")["accepted"] == true);
        f.CheckStandingCancellation();

        // Exercise the actual 40-byte endpoint hook, not the reducer helper.
        f.Buttons(anchor::WirelessControlEdges::kStart);
        REQUIRE(f.Status()["requested_run"] == true);
        f.PrepareAndReceive();
        f.Buttons(anchor::WirelessControlEdges::kPause);
        f.CheckStandingCancellation();
        f.Buttons(0);
        f.Buttons(anchor::WirelessControlEdges::kStart);
        f.Buttons(0);
        f.PrepareAndReceive();
        f.Wait([&] { return !f.endpoint->use_zmq_stream; });  // Real default 500 ms source watchdog.
        f.CheckStandingCancellation();
        f.Buttons(anchor::WirelessControlEdges::kStart | anchor::WirelessControlEdges::kStop);
        REQUIRE(f.op.stop.load() && f.Status()["state"] == "STOPPED");
        std::cout << "managed production ZMQ endpoint CPU integration PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
