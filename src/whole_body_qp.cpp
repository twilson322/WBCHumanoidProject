#include "humanoid/whole_body_qp.hpp"

#include <eiquadprog/eiquadprog-fast.hpp>

namespace humanoid {
namespace {
constexpr double kGravity = 9.81;
constexpr double kFriction = 0.6;       // assumed by the controller, below the floor's 0.8
constexpr double kMaxSoleForce = 1600;  // N
constexpr int kCorners = 4;
constexpr int kForcesPerFoot = 3 * kCorners;
constexpr int kConesPerCorner = 5;
constexpr double kLimitHorizon =
    0.05;  // s over which a joint must be able to stop before its limit
using eiquadprog::solvers::EIQUADPROG_FAST_OPTIMAL;

Matrix3d skew(const Vector3d& r) {
  Matrix3d s;
  s << 0, -r.z(), r.y(), r.z(), 0, -r.x(), -r.y(), r.x(), 0;
  return s;
}

Vector3d cornerOffset(const SoleState& sole, int corner) {
  return sole.rotation *
         Vector3d(corner & 1 ? RobotModel::kSoleHalfLength : -RobotModel::kSoleHalfLength,
                  corner & 2 ? RobotModel::kSoleHalfWidth : -RobotModel::kSoleHalfWidth, 0);
}
}  // namespace

WholeBodyQp::WholeBodyQp(const RobotModel& robot)
    : solver_(std::make_unique<eiquadprog::solvers::EiquadprogFast>()),
      posture_weight_(robot.nu()) {
  applyPostureWeights(robot);
  solution_.acceleration.setZero(robot.nv());
  solution_.torque.setZero(robot.nu());
}

void WholeBodyQp::applyPostureWeights(const RobotModel& robot) {
  for (int i = 0; i < robot.nu(); ++i) {
    const std::string name = mj_id2name(robot.mj(), mjOBJ_ACTUATOR, i);
    const bool leg = name.find("hip") != name.npos || name.find("knee") != name.npos ||
                     name.find("ankle") != name.npos;
    posture_weight_[i] = leg                               ? weights.legs
                         : name.find("torso") != name.npos ? weights.waist
                                                           : weights.arms;
  }
}

WholeBodyQp::~WholeBodyQp() = default;

void WholeBodyQp::addTask(const MatrixXd& jacobian, const VectorXd& target, double weight,
                          int column) {
  const int width = jacobian.cols();
  hessian_.block(column, column, width, width).noalias() +=
      weight * jacobian.transpose() * jacobian;
  gradient_.segment(column, width).noalias() -= weight * jacobian.transpose() * target;
}

const WholeBodySolution& WholeBodyQp::solve(const RobotModel& robot, const VectorXd& joint_velocity,
                                            const VectorXd& joint_position,
                                            const WholeBodyTask& task) {
  const int nv = robot.nv();
  const int nu = robot.nu();
  int contacts = 0;
  std::array<int, 2> force_column = {-1, -1};
  for (int side = 0; side < 2; ++side) {
    if (task.in_contact[side]) {
      force_column[side] = nv + kForcesPerFoot * contacts++;
    }
  }
  const int forces = kForcesPerFoot * contacts;
  const int n = nv + forces;

  hessian_.setZero(n, n);
  gradient_.setZero(n);
  MatrixXd corner_jacobian = MatrixXd::Zero(forces, nv);
  MatrixXd total_force = MatrixXd::Zero(3, forces);

  for (int side = 0; side < 2; ++side) {
    const SoleState& sole = robot.sole(Side(side));
    if (task.in_contact[side]) {
      const int first = force_column[side] - nv;
      for (int corner = 0; corner < kCorners; ++corner) {
        const int row = first + 3 * corner;
        corner_jacobian.middleRows<3>(row) =
            sole.jacobian.topRows<3>() -
            skew(cornerOffset(sole, corner)) * sole.jacobian.bottomRows<3>();
        total_force.block<3, 3>(0, row).setIdentity();
      }
      Eigen::Matrix<double, 6, 1> hold;
      hold << -30 * sole.velocity, -30 * sole.angular_velocity;
      addTask(sole.jacobian, hold - sole.bias, weights.contact, 0);
    } else {
      const Eigen::Matrix<double, 6, 1> target = task.swing_acceleration - sole.bias;
      addTask(sole.jacobian.topRows<2>(), target.head<2>(), weights.swing_linear, 0);
      addTask(sole.jacobian.middleRows<1>(2), target.segment<1>(2), weights.swing_height, 0);
      addTask(sole.jacobian.bottomRows<3>(), target.tail<3>(), weights.swing_angular, 0);
    }
  }

  const Vector3d force_target = task.com_acceleration + Vector3d(0, 0, kGravity);
  total_force /= robot.mass();
  addTask(total_force.topRows<2>(), force_target.head<2>(), weights.com, nv);
  addTask(total_force.bottomRows<1>(), force_target.tail<1>(), weights.com_height, nv);
  addTask(robot.pelvisAngularJacobian().topRows<2>(), task.pelvis_angular_acceleration.head<2>(),
          weights.pelvis, 0);
  addTask(robot.pelvisAngularJacobian().bottomRows<1>(), task.pelvis_angular_acceleration.tail<1>(),
          weights.pelvis_yaw, 0);
  for (int i = 0; i < nu; ++i) {
    hessian_(6 + i, 6 + i) += posture_weight_[i];
    gradient_[6 + i] -= posture_weight_[i] * task.joint_acceleration[i];
  }
  hessian_.diagonal().head(nv).array() += 1e-4;
  hessian_.diagonal().tail(forces).array() += weights.force;

  // Equations of motion of the floating base: M a + h = J' f, with no motor to help.
  equality_.resize(6, n);
  equality_ << robot.massMatrix().topRows<6>(), -corner_jacobian.leftCols<6>().transpose();
  equality_offset_ = robot.bias().head<6>();

  // Joints whose range matters in walking also get an acceleration bound that stops them short of
  // the limit.
  const int cones = contacts * kCorners * kConesPerCorner;
  inequality_.setZero(cones + 2 * contacts + 4 * nu, n);
  inequality_offset_.setZero(inequality_.rows());
  int row = 0;
  for (int side = 0; side < 2; ++side) {
    if (!task.in_contact[side]) {
      continue;
    }
    const Matrix3d& axes = robot.sole(Side(side)).rotation;
    const double side_friction = kFriction / std::sqrt(2.0);
    for (int corner = 0; corner < kCorners; ++corner) {
      const int column = force_column[side] + 3 * corner;
      for (int direction = 0; direction < 4; ++direction) {
        const Vector3d tangent = (direction & 1 ? 1 : -1) * axes.col(direction / 2);
        inequality_.block<1, 3>(row++, column) =
            (side_friction * axes.col(2) + tangent).transpose();
      }
      inequality_.block<1, 3>(row++, column) = axes.col(2).transpose();
      inequality_.block<1, 3>(cones + (force_column[side] > nv), column) = -axes.col(2).transpose();
    }
    inequality_offset_[cones + (force_column[side] > nv)] = kMaxSoleForce * task.load_share[side];
  }
  row = cones + contacts;
  MatrixXd torque_rows(nu, n);
  torque_rows << robot.massMatrix().bottomRows(nu), -corner_jacobian.rightCols(nu).transpose();
  const VectorXd torque_bias = robot.bias().tail(nu);
  inequality_.middleRows(row, nu) = torque_rows;
  inequality_offset_.segment(row, nu) = torque_bias + task.torque_limit;
  row += nu;
  inequality_.middleRows(row, nu) = -torque_rows;
  inequality_offset_.segment(row, nu) = task.torque_limit - torque_bias;
  row += nu;
  for (int i = 0; i < nu; ++i) {
    const double room_up =
        robot.upperLimit()[i] - joint_position[i] - kLimitHorizon * joint_velocity[i];
    const double room_down =
        joint_position[i] + kLimitHorizon * joint_velocity[i] - robot.lowerLimit()[i];
    if (room_up < 0.15) {
      inequality_(row, 6 + i) = -1;
      inequality_offset_[row++] = std::max(2 * room_up / (kLimitHorizon * kLimitHorizon), -150.0);
    }
    if (room_down < 0.15) {
      inequality_(row, 6 + i) = 1;
      inequality_offset_[row++] = std::max(2 * room_down / (kLimitHorizon * kLimitHorizon), -150.0);
    }
  }
  inequality_.conservativeResize(row, n);
  inequality_offset_.conservativeResize(row);

  x_.resize(n);
  solver_->reset(n, 6, row);
  const auto status = solver_->solve_quadprog(hessian_, gradient_, equality_, equality_offset_,
                                              inequality_, inequality_offset_, x_);
  solution_.iterations = solver_->getIteratios();
  solution_.ok = status == EIQUADPROG_FAST_OPTIMAL && x_.allFinite();
  if (!solution_.ok) {
    return solution_;
  }

  solution_.acceleration = x_.head(nv);
  solution_.torque = torque_rows * x_ + torque_bias;
  for (int side = 0; side < 2; ++side) {
    solution_.sole_wrench[side].setZero();
    if (!task.in_contact[side]) {
      continue;
    }
    for (int corner = 0; corner < kCorners; ++corner) {
      const Vector3d force = x_.segment<3>(force_column[side] + 3 * corner);
      solution_.sole_wrench[side].head<3>() += force;
      solution_.sole_wrench[side].tail<3>() +=
          cornerOffset(robot.sole(Side(side)), corner).cross(force);
    }
  }
  return solution_;
}

}  // namespace humanoid
