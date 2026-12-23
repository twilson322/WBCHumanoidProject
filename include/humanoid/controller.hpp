#pragma once
#include "humanoid/robot_model.hpp"
#include "humanoid/step_planner.hpp"
#include "humanoid/whole_body_network.hpp"
#include "humanoid/whole_body_qp.hpp"

namespace humanoid {

struct RobotState {
  VectorXd q, v;                             // floating base then joints, in the model's layout
  std::array<double, 2> foot_load = {0, 0};  // N, measured
};

class WalkingController {
 public:
  WalkingController(const mjModel* nominal, const GaitParameters& gait);

  const VectorXd& update(double dt, const RobotState& state);

  void setCommand(const VelocityCommand& command) { planner_.setCommand(command); }
  void setWalking(bool walking) { planner_.setWalking(walking); }
  // Tells the controller that a motor delivers only this share of what it is asked for.
  void setMotorStrength(int joint, double strength) { strength_[joint] = strength; }

  void setTerrain(const Terrain& terrain) { planner_.setTerrain(terrain); }
  void setMapOffset(const Vector3d& offset) { planner_.setMapOffset(offset); }
  // Holds the arms still in front of the body.
  void holdBox();
  // Tells the controller how heavy the box in its hands is.
  void setCarriedMass(double mass) { robot_.carry(mass); }

  // Lets a trained network find the torques in place of the optimizer.
  void useNetwork(std::unique_ptr<WholeBodyNetwork> network) { network_ = std::move(network); }

  static VectorXd standingPose(const RobotModel& robot);
  static VectorXd carryingPose(const RobotModel& robot);
  const RobotModel& robot() const { return robot_; }
  StepPlanner& planner() { return planner_; }
  const StepPlanner& planner() const { return planner_; }
  const PlannerOutput& plan() const { return plan_; }
  const WholeBodyTask& task() const { return task_; }
  const WholeBodySolution& solution() const { return *solution_; }
  WholeBodyQp& qp() { return qp_; }
  int failedSolves() const { return failed_solves_; }

 private:
  struct SwingPath {
    Vector3d position = Vector3d::Zero();
    Vector3d velocity = Vector3d::Zero();
    Vector3d acceleration = Vector3d::Zero();
  };

  void updatePlan(const RobotState& state);
  double groundHeight(const std::array<FootPose, 2>& soles) const;
  WholeBodyTask wholeBodyTask(const RobotState& state) const;
  void updatePlannedMotion();
  VectorXd motorTorque() const;
  SwingPath horizontalSwing() const;
  void addLift(SwingPath& path) const;
  Eigen::Matrix<double, 6, 1> swingAcceleration(const SoleState& sole) const;
  VectorXd postureAcceleration(const RobotState& state) const;

  RobotModel robot_;
  StepPlanner planner_;
  WholeBodyQp qp_;
  std::unique_ptr<WholeBodyNetwork> network_;
  WholeBodyTask task_;
  PlannerOutput plan_;
  const WholeBodySolution* solution_ = nullptr;
  VectorXd standing_, torque_, torque_limit_, strength_, friction_, planned_velocity_,
      planned_position_, joints_, joint_rates_;
  FootPose liftoff_;
  bool carrying_ = false;
  bool started_ = false, was_swinging_ = false;
  int failed_solves_ = 0;
  double heading_ = 0, height_ = 0, dt_ = 0.001;
};

double yawOf(const Matrix3d& rotation);

}  // namespace humanoid
