// LimX 2.8.7 MoveP and MoveL. One SDK TCP target in base_Link, SI units, wxyz.
#include <robot_motion/MoveL.h>
#include <robot_motion/MoveP.h>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
using namespace mbl::robot_motion;
using namespace Eigen;
using Vec=VectorXd;
int main(int argc,char**argv){
 if(argc!=3)return 1;
 std::ifstream names(argv[1]);
 MovePConfig pc;
 auto &j=pc.joint_trajectory;
 auto &k=pc.kinematics;
 auto &m=k.model;
 auto &s=k.solver;
 m.urdf_path=argv[2];
 m.fixed_joints={"head_yaw_Joint","head_pitch_Joint"};
 m.end_effectors={"L_ee_link","R_ee_link"};
 m.shoulder_frames={"proximal_pitch_L_Joint","proximal_pitch_R_Joint"};
 for(int i=0;i<14;++i){
  JointPositionLimit b;
  if(!(names>>b.joint_name>>b.lower>>b.upper))return 2;
  j.joint_names.push_back(b.joint_name);j.joint_position_limits.push_back(b);
  m.joint_position_limits.push_back({b.joint_name,b.lower+1e-6,b.upper-1e-6});
 }
 k.wrist_cbf.mode=mbl::WristCbfMode::Enforce;
 k.wrist_cbf.expand_ik_limits=true;k.wrist_cbf.safety_margin=.03;k.wrist_cbf.gain=10;
 for(int a:{0,1}){
  mbl::KinematicChainConfig c;
  c.name=a?"right_arm":"left_arm";c.ee_frame_name=m.end_effectors[a];
  c.joint_names.assign(j.joint_names.begin()+a*7,j.joint_names.begin()+a*7+7);
  k.multi_chain_config.chains.push_back(c);
  k.wrist_cbf.chains.push_back({c.name,c.joint_names[5],c.joint_names[6]});
 }
 s.weight_translation=80;s.weight_rotation=10;s.weight_regularization=1;
 s.weight_velocity_smoothness=.05;s.weight_acceleration_smoothness=.01;
 s.frame_lm_damping=.05;s.frame_gain=.8;s.dt=1./300;s.q0=Vec::Zero(14);s.joint_limit_margin=0;
 j.wrist_cbf=k.wrist_cbf;j.max_joint_velocity=3;j.max_joint_acceleration=30;j.max_duration=100;
 j.command_similarity_filter_enabled=true;j.command_similarity_tolerance=Vec::Constant(14,.001);
 pc.command_similarity_filter_enabled=true;
 pc.command_translation_tolerance=Vector3d::Constant(.001);
 pc.command_rotation_tolerance=Vector3d::Constant(M_PI/360.);
 MoveLConfig lc;
 lc.kinematics=k;
 lc.joint_names=j.joint_names;
 lc.max_cartesian_velocity=.5;
 lc.max_cartesian_acceleration=2;
 lc.path_position_tolerance=.01;
 lc.path_orientation_tolerance=.8;
 lc.max_duration=100;
 lc.validate_every_point_fk=false;
 lc.command_similarity_filter_enabled=true;
 lc.command_translation_tolerance=pc.command_translation_tolerance;
 lc.command_rotation_tolerance=pc.command_rotation_tolerance;
 MoveP planner;
 MoveL linear;
 std::string error;
 if(!planner.Initialize(pc,error)||!linear.Initialize(lc,error)){std::cerr<<error<<std::endl;return 3;}
 int arm;
 double duration,w,x,y,z;
 Vec q(14);
 while(std::cin>>arm>>duration){
   // 0/1 retain the MoveP wire format, 2/3 address MoveL left/right.
   if(arm<0||arm>3)return 4;
   const bool line=arm>=2;
   arm%=2;
   for(int i=0;i<14;i++)std::cin>>q[i];
   mbl::Pose g;
   if(!(std::cin>>g.position[0]>>g.position[1]>>g.position[2]>>w>>x>>y>>z))return 4;
   g.quaternion=Quaterniond(w,x,y,z).normalized();
   auto send=[&](const auto& res){
   if(!res.success||res.skipped){
     std::cout<<"MOVE "<<(res.skipped?-1:(int)res.error.code)<<" 0 "<<res.error.message<<std::endl;
     return;
   }
   auto& path=res.trajectory;
   if(path.dof()!=14||path.joint_names!=j.joint_names||!path.position.allFinite())throw std::runtime_error("Invalid native trajectory");
   std::cout<<"MOVE 0 "<<path.size()<<std::endl;
   std::cout.write((char*)path.position.data(),8*path.position.size());
   std::cout.flush();
   };
   if(line){
     MoveLCommand cmd;
     cmd.duration=duration;
     cmd.end_effectors.push_back({m.end_effectors[arm],g});
     send(linear.Plan(cmd,q));
   }else{
     MovePCommand cmd;
     cmd.duration=duration;
     cmd.end_effectors.push_back({m.end_effectors[arm],g});
     send(planner.Plan(cmd,q));
   }
 }
}
