// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "planner_foot_separation.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
// Offline projector for independently checking generated reference clips in MuJoCo.
int main(int argc,char**argv) {
  if(argc!=5 && argc!=6) { std::cerr<<"Usage: planner_noncross FK.xml INPUT.csv OUTPUT.csv MARGIN [pairwise]\n";return 2; }
  try {
    if(argc==6 && std::string(argv[5])!="pairwise")throw std::runtime_error("Unknown constraint mode");
    RobotFK fk(argv[1]); PlannerFootSeparation constraint(fk,argc==6);
    std::ifstream input(argv[2]);std::ofstream output(argv[3]);
    if(!input || !output) throw std::runtime_error("Cannot open reference CSV");
    output.precision(12);std::string line;int count=0;double minimum=1e9;
    while(std::getline(input,line)) {
      if(line.empty()) {output<<'\n';continue;}
      std::replace(line.begin(),line.end(),',',' ');std::istringstream stream(line);
      std::array<double,36> pose;for(auto& v:pose) if(!(stream>>v)) throw std::runtime_error("Invalid CSV pose");
      std::array<double,29> joints;
      for(int j=0;j<29;++j) joints[isaaclab_to_mujoco[j]]=pose[j+7];
      try { minimum=std::min(minimum,constraint.Project({pose[0],pose[1],pose[2]},
                  {pose[3],pose[4],pose[5],pose[6]},joints.data(),std::stod(argv[4]))); }
      catch(const std::exception& e) {throw std::runtime_error("frame "+std::to_string(count)+": "+e.what());}
      for(int j=0;j<29;++j) pose[j+7]=joints[isaaclab_to_mujoco[j]];
      for(auto v:pose)output<<v<<',';output<<'\n';++count;
    }
    std::cout<<"PASS frames="<<count<<" min_sole_margin_m="<<minimum<<'\n';
  } catch(const std::exception&e) {std::cerr<<e.what()<<'\n';return 1;}
}
