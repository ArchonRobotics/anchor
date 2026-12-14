// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// Integration fixture: receives real Python V5 packets; never connects to a robot.
#include <mutex>
#include "input_interface/zmq_endpoint_interface.hpp"
int main(int argc, char** argv) {
    if (argc < 3 || argc > 6) return 2;
    ZMQEndpointInterface endpoint("localhost", std::stoi(argv[1]));
    SparseTimingOptions options;
    options.buffered = std::string(argv[2]) == "buffered";
    if (argc >= 4) options.buffer_ms = std::stod(argv[3]);
    if (argc >= 5) options.source_timeout_ms = std::stod(argv[4]);
    if (argc >= 6) options.stale_ms = std::stod(argv[5]);
    endpoint.ConfigureSparseTiming(options);
    MotionDataReader reader;
    auto motion = std::make_shared<MotionSequence>();
    motion->name = "test_hold";
    motion->ReserveCapacity(1,29,1,1,0,0);
    reader.motions.push_back(motion);
    std::shared_ptr<const MotionSequence> current = motion;
    int frame=0;
    OperatorState state;
    bool reinitialize=false, temperature=false;
    PlannerState planner;
    DataBuffer<HeadingState> heading;
    heading.SetData(HeadingState());
    DataBuffer<MovementState> movement;
    std::mutex motion_mutex;
    std::cout << "FIXTURE_READY" << std::endl;
    bool was_ready=false;
    bool was_streaming=false;
    const double start=SparseMonotonicNow();
    while (!state.stop && SparseMonotonicNow()-start<12) {
        endpoint.update();
        endpoint.handle_input(reader,current,frame,state,reinitialize,heading,false,
                              planner,movement,motion_mutex,temperature);
        const auto sample=endpoint.GetSparseHumanWindow();
        if (sample.first != was_ready) {
            std::cout << "FIXTURE_SAMPLE " << sample.first << std::endl;
            if (sample.first) {
                const auto& window=sample.second;
                std::cout << "FIXTURE_WINDOW " << window.NumFrames() << ' '
                          << window.frame_indices.front() << ' ' << window.frame_indices.back() << ' '
                          << std::setprecision(17) << window.positions.front()[0] << ' '
                          << window.positions.back()[0] << ' '
                          << window.timing_session << std::endl;
            }
            was_ready=sample.first;
        }
        if (endpoint.use_zmq_stream != was_streaming) {
            std::cout << "FIXTURE_STREAM " << endpoint.use_zmq_stream << std::endl;
            was_streaming=endpoint.use_zmq_stream;
        }
        if (endpoint.ConsumeSparseTimingHoldRequest())
            std::cout << "FIXTURE_TIMEOUT" << std::endl;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}
