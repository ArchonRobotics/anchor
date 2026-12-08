// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// CPU-only wire integration test: actual publisher, no DDS/CUDA/robot.
#include <span>
#include <mutex>
#include <thread>
#include <cassert>
#include "utils.hpp"
#include "robot_parameters.hpp"
#include "output_interface/zmq_output_handler.hpp"
int main(int argc,char** argv) {
  const int port=argc==2?std::stoi(argv[1]):59139;
  StateLogger logger("",32,29,29,.02,false,{{"control_frequency",50.0}});
  DataBuffer<SparseObservationV1Diagnostics> sparse;
  DataBuffer<anchor::feedback::FeedbackDiagnosticsSnapshot> feedback;
  ZMQOutputHandler publisher(logger,port,"g1_debug",&sparse,&feedback);
  zmq::context_t context;
  zmq::socket_t subscriber(context,ZMQ_SUB);
  subscriber.set(zmq::sockopt::subscribe,"g1_debug");
  subscriber.set(zmq::sockopt::rcvtimeo,1000);
  subscriber.connect("tcp://127.0.0.1:"+std::to_string(port));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  std::array<double,4> quat{1,0,0,0};std::array<double,3> xyz{1,2,3};
  std::array<double,29> joints{},dq{},action{},torque{},errors{};
  for(std::size_t i=0;i<29;++i){joints[i]=.01*i;dq[i]=.02*i;torque[i]=i+.5;errors[i]=i;}
  std::span<double> empty;
  const auto index=logger.LogFullState(quat,xyz,xyz,quat,xyz,xyz,
      std::span(joints),std::span(dq),std::span(action),empty,std::span(errors),std::span(torque),80.,
      empty,empty,empty,empty,empty,empty);
  std::vector<double> token(64,.25);assert(logger.LogPostState(std::span(token)));
  anchor::feedback::FeedbackDiagnosticsSnapshot snapshot;snapshot.BeginTick(10,true,"test-session");
  snapshot.state_index=index;snapshot.inference_time_s=123.;snapshot.error_source=1.;
  snapshot.decoder.valid=true;snapshot.decoder_input.fill(0.f);snapshot.decoder_input.back()=1.f;
  std::fill_n(snapshot.decoder_input.begin(),64,.25f);assert(snapshot.Commit());
  DataBuffer<HeadingState> heading;heading.SetData(HeadingState{});
  const auto receive=[&]() {
    feedback.SetData(snapshot);
    publisher.publish({}, {}, {}, {}, {}, quat,heading,nullptr,0);
    zmq::message_t message;assert(subscriber.recv(message));
    const std::string prefix="g1_debug";assert(message.size()>prefix.size());
    assert(std::memcmp(message.data(),prefix.data(),prefix.size())==0);
    std::size_t offset=0;const auto* data=static_cast<const char*>(message.data())+prefix.size();
    const auto size=message.size()-prefix.size();
    auto handle=msgpack::unpack(data,size,offset);assert(offset==size);
    std::map<std::string,msgpack::object> fields;handle.get().convert(fields);
    assert(handle.get().via.map.size==fields.size()); // no duplicate keys
    assert(fields.at("policy_state_schema_version").as<int>()==1);
    assert(fields.at("index").as<std::uint64_t>()==index);
    assert(fields.at("state_time_unix_ns").as<std::int64_t>()>0);
    assert(fields.at("publish_time_monotonic_ns").as<std::int64_t>()>=fields.at("state_time_monotonic_ns").as<std::int64_t>());
    assert(fields.at("motor_torque").as<std::vector<double>>()==std::vector<double>(torque.begin(),torque.end()));
    assert(fields.at("motor_error").as<std::vector<double>>()==std::vector<double>(errors.begin(),errors.end()));
    assert(fields.at("token_state").as<std::vector<double>>()==token);
    const auto measured=fields.at("body_q").as<std::vector<double>>();
    const auto velocity=fields.at("body_dq").as<std::vector<double>>();
    for(std::size_t i=0;i<29;++i){assert(measured[i]==joints[isaaclab_to_mujoco[i]]+default_angles[i]);assert(velocity[i]==dq[isaaclab_to_mujoco[i]]);}
    if(snapshot.state_index==index) {
      assert(fields.at("policy_state_same_tick").as<bool>());
      assert(fields.at("feedback_state_index").as<std::vector<double>>()[0]==index);
      assert(fields.at("feedback_decoder_input").as<std::vector<double>>().size()==1319);
      assert(fields.at("feedback_deployment_session_id").as<std::string>()=="test-session");
    }else{
      assert(!fields.at("policy_state_same_tick").as<bool>());
      assert(!fields.contains("feedback_decoder_input") && !fields.contains("feedback_state_index"));
      assert(fields.at("feedback_diagnostics_valid").as<std::vector<double>>()[0]==0.);
    }
  };
  receive();snapshot.state_index=index+1;receive();
  std::cout<<"policy-state msgpack count/timestamps/order/torque/same-tick/mismatch checks passed\n";
}
