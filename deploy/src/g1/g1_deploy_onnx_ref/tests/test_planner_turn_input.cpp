// CPU-only input mapping regression. No DDS, sockets, model or robot state.
#include "input_interface/planner_turn_input.hpp"
#include <cassert>
#include <iostream>
#include <limits>

static void Near(double a, double b) { assert(std::abs(a-b)<1e-10); }
int main() {
  // Independent oracle: original standalone Unitree update, including
  // proportional partial-stick turns, reversals and release filter tails.
  PlannerTurnInput input;
  double filtered=0.;
  for(double raw : {1.,.2,-1.,0.,.049,.06,0.}) {
    for(int tick=0;tick<80;++tick) {
      const double deadzoned=std::abs(raw)<.05?0.:raw;
      filtered=.7*filtered+.3*deadzoned;
      const double expected=std::abs(filtered)>.05?.02*filtered:0.;
      Near(input.Step(raw,.01),expected);
    }
  }
  // Polling at 50Hz must not halve the turn, nor double the filter time.
  PlannerTurnInput fine, coarse;
  for(double raw : {1.,-1.,0.}) for(int tick=0;tick<50;++tick) {
    const double first=fine.Step(raw,.01), second=fine.Step(raw,.01);
    Near(coarse.Step(raw,.02),first+second);
  }
  for(double dt : {0.,-.01,.051,1.,std::numeric_limits<double>::quiet_NaN()}) {
    input.Step(1.,.01);
    Near(input.Step(1.,dt),0.);
    Near(input.Step(0.,.01),0.);
  }
  input.Step(1.,.01);
  Near(input.Step(std::numeric_limits<double>::infinity(),.01),0.);
  Near(input.Step(0.,.01),0.);
  input.Reset(); Near(input.Step(.049,.01),0.);
  input.Reset(); Near(input.Step(100.,.01),.006);
  input.Reset(); Near(input.Step(-100.,.01),-.006);
  input.Reset(); Near(input.Step(0.,.01),0.);
  std::cout<<"PASS Unitree filter oracle, dead zone, partial stick, reversal, release, polling rate, invalid clocks and reset\n";
}
