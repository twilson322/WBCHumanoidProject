#include "humanoid/fault_monitor.hpp"

#include <cmath>

namespace humanoid {
namespace {
constexpr double kGravity = 9.81;
constexpr double kResidualBandwidth = 40;  // rad/s
constexpr double kMotorLag = 0.002;        // s, matches the drive's rated response
constexpr double kMemory = 0.35;           // s of commands the strength estimate looks back on
constexpr double kMinimumCommand =
    25;                            // Nm, below this a motor is not working hard enough to judge
constexpr double kEvidence = 400;  // Nm^2 s of squared command needed before judging
constexpr double kDeclareBelow = 0.78;
constexpr double kDeclareAfter = 0.04;   // s
constexpr double kFrictionSpeed = 0.05;  // rad/s
}  // namespace

void FaultMonitor::ignoreArms(const RobotModel& robot) {
  for (int i = 0; i < robot.nu(); ++i) {
    const std::string name = mj_id2name(robot.mj(), mjOBJ_ACTUATOR, i);
    for (const char* part : {"shoulder", "elbow", "wrist"}) {
      if (name.find(part) != name.npos) {
        ignored_[i] = true;
      }
    }
  }
}

FaultMonitor::FaultMonitor(const RobotModel& robot)
    : declared_(robot.nu(), false), ignored_(robot.nu(), false) {
  const int nu = robot.nu();
  residual_.setZero(nu);
  filtered_command_.setZero(nu);
  delivered_command_.setZero(nu);
  missing_.setZero(nu);
  energy_.setZero(nu);
  strength_.setOnes(nu);
  suspect_time_.setZero(nu);
  foot_jacobian_.resize(3, robot.nv());
  foot_jacobian_rotation_.resize(3, robot.nv());
  for (int side = 0; side < 2; ++side) {
    ankle_site_[side] = mj_name2id(robot.mj(), mjOBJ_SITE, side == kLeft ? "l_ankle" : "r_ankle");
    foot_body_[side] = robot.mj()->site_bodyid[ankle_site_[side]];
  }
}

void FaultMonitor::update(double dt, double time, const RobotModel& robot, const VectorXd& v,
                          const VectorXd& commanded_torque, const SensorReading& reading) {
  const int nu = robot.nu();
  const mjModel* model = robot.mj();
  const mjData* data = robot.data();
  const VectorXd momentum = robot.massMatrix() * v;
  delivered_command_ += (1 - std::exp(-dt / kMotorLag)) * (commanded_torque - delivered_command_);
  if (!started_) {
    previous_momentum_ = momentum;
    previous_mass_ = robot.massMatrix();
    delivered_command_ = commanded_torque;
    started_ = true;
    return;
  }

  // Generalized force the motion required: M a + h, where M a is the momentum rate less the rate of
  // M itself.
  VectorXd required =
      (momentum - previous_momentum_ - (robot.massMatrix() - previous_mass_) * v) / dt +
      robot.bias();
  previous_momentum_ = momentum;
  previous_mass_ = robot.massMatrix();

  for (int side = 0; side < 2; ++side) {
    mj_jacSite(model, data, foot_jacobian_.data(), foot_jacobian_rotation_.data(),
               ankle_site_[side]);
    const Matrix3d axes = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
        data->site_xmat + 9 * ankle_site_[side]);
    const double foot_weight = model->body_mass[foot_body_[side]] * kGravity;
    const Vector3d ground_force =
        -axes * reading.foot_wrench[side].head<3>() + Vector3d(0, 0, foot_weight);
    const Vector3d ground_moment = -axes * reading.foot_wrench[side].tail<3>();
    required -= foot_jacobian_.transpose() * ground_force +
                foot_jacobian_rotation_.transpose() * ground_moment;
  }

  const double blend = 1 - std::exp(-kResidualBandwidth * dt);
  const double forget = std::exp(-dt / kMemory);
  for (int i = 0; i < nu; ++i) {
    const int dof = 6 + i;
    const double losses = model->dof_damping[dof] * v[dof] +
                          model->dof_frictionloss[dof] * std::tanh(v[dof] / kFrictionSpeed);
    residual_[i] += blend * (delivered_command_[i] - losses - required[dof] - residual_[i]);
    filtered_command_[i] += blend * (delivered_command_[i] - filtered_command_[i]);

    missing_[i] *= forget;
    energy_[i] *= forget;
    if (std::abs(filtered_command_[i]) > kMinimumCommand) {
      missing_[i] += dt * residual_[i] * filtered_command_[i];
      energy_[i] += dt * filtered_command_[i] * filtered_command_[i];
    }
    if (ignored_[i] || energy_[i] < kEvidence) {
      continue;
    }
    const double estimate = std::clamp(1 - missing_[i] / energy_[i], 0.0, 1.2);
    suspect_time_[i] = estimate < kDeclareBelow ? suspect_time_[i] + dt : 0;
    if (!declared_[i] && suspect_time_[i] > kDeclareAfter) {
      declared_[i] = true;
      strength_[i] = estimate;
      faults_.push_back({i, estimate, time});
    }
    if (declared_[i]) {
      strength_[i] += dt / 0.2 * (std::min(estimate, 1.0) - strength_[i]);
      for (auto& fault : faults_) {
        if (fault.joint == i) {
          fault.strength = strength_[i];
        }
      }
    }
  }
}

}  // namespace humanoid
