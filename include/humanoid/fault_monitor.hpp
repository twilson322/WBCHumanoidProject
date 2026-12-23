#pragma once
#include "humanoid/state_estimator.hpp"

namespace humanoid {

struct ActuatorFault {
  int joint = -1;
  double strength = 1;  // share of the commanded torque that arrives
  double detected_at = 0;
};

// Estimates how much of each commanded torque reaches the joint. It compares the motion the robot
// made with the motion the commands should have produced, using momentum so that no joint
// acceleration has to be measured. What is missing, divided by what was commanded, is the motor's
// lost strength.
class FaultMonitor {
 public:
  explicit FaultMonitor(const RobotModel& robot);

  void update(double dt, double time, const RobotModel& robot, const VectorXd& v,
              const VectorXd& commanded_torque, const SensorReading& reading);

  const std::vector<ActuatorFault>& faults() const { return faults_; }
  double strength(int joint) const { return strength_[joint]; }
  const VectorXd& residual() const { return residual_; }  // Nm, torque missing at each joint

  // Arms that share a box push against each other through it, which this model cannot tell from a
  // weak motor.
  void ignoreArms(const RobotModel& robot);

 private:
  VectorXd previous_momentum_, residual_, filtered_command_, delivered_command_;
  RowMatrix previous_mass_, foot_jacobian_, foot_jacobian_rotation_;
  VectorXd missing_, energy_, strength_, suspect_time_;
  std::vector<ActuatorFault> faults_;
  std::vector<bool> declared_, ignored_;
  std::array<int, 2> ankle_site_, foot_body_;
  bool started_ = false;
};

}  // namespace humanoid
