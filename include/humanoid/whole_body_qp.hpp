#pragma once
#include <memory>

#include "humanoid/robot_model.hpp"

namespace eiquadprog::solvers {
class EiquadprogFast;
}

namespace humanoid {

struct WholeBodyTask {
  Vector3d com_acceleration = Vector3d::Zero();
  Vector3d pelvis_angular_acceleration = Vector3d::Zero();
  std::array<bool, 2> in_contact = {true, true};
  std::array<double, 2> load_share = {1, 1};
  Eigen::Matrix<double, 6, 1> swing_acceleration = Eigen::Matrix<double, 6, 1>::Zero();
  VectorXd joint_acceleration;  // posture, one per motor
  VectorXd torque_limit;        // Nm, reduced when a motor is weak
};

struct WholeBodySolution {
  bool ok = false;
  VectorXd acceleration, torque;
  std::array<Eigen::Matrix<double, 6, 1>, 2>
      sole_wrench;  // force then moment about the sole center, world axes
  int iterations = 0;
};

struct WholeBodyWeights {
  double com = 300, com_height = 8, pelvis = 3, pelvis_yaw = 0.3, swing_linear = 5,
         swing_height = 22.5, swing_angular = 2, contact = 2000;
  double legs = 0.02, waist = 0.225, arms = 0.5, force = 2e-5;
};

// Finds the joint accelerations and contact forces that best satisfy every task at once, subject to
// the equations of motion, friction, and the torque each motor can deliver.
class WholeBodyQp {
 public:
  explicit WholeBodyQp(const RobotModel& robot);
  ~WholeBodyQp();
  const WholeBodySolution& solve(const RobotModel& robot, const VectorXd& joint_velocity,
                                 const VectorXd& joint_position, const WholeBodyTask& task);
  WholeBodyWeights weights;
  void applyPostureWeights(const RobotModel& robot);

 private:
  void addTask(const MatrixXd& jacobian, const VectorXd& target, double weight, int column);

  std::unique_ptr<eiquadprog::solvers::EiquadprogFast> solver_;
  WholeBodySolution solution_;
  VectorXd posture_weight_;
  MatrixXd hessian_, equality_, inequality_;
  VectorXd gradient_, equality_offset_, inequality_offset_, x_;
};

}  // namespace humanoid
