#pragma once
#include <mujoco/mujoco.h>

#include <Eigen/Dense>
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace humanoid {

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

enum Side { kLeft = 0, kRight = 1 };
inline Side other(Side side) {
  return side == kLeft ? kRight : kLeft;
}

struct SoleState {
  Vector3d position;
  Matrix3d rotation;
  Vector3d velocity;
  Vector3d angular_velocity;
  RowMatrix jacobian;  // 6 x nv, linear rows first, world axes, at the center of the sole
  Eigen::Matrix<double, 6, 1> bias;  // jacobian time derivative times velocity
};

// Rigid-body quantities the controller needs, computed from the controller's own copy of the robot.
// The controller never touches the simulated plant's data.
class RobotModel {
 public:
  explicit RobotModel(const mjModel* nominal);

  void update(const VectorXd& q, const VectorXd& v);

  int nq() const { return model_->nq; }
  int nv() const { return model_->nv; }
  int nu() const { return model_->nu; }
  double mass() const { return mass_; }
  // Adds a load shared by the two hands to the robot's own model of itself.
  void carry(double mass);
  double carriedMass() const { return carried_; }
  const mjModel* mj() const { return model_.get(); }
  const mjData* data() const { return data_.get(); }

  const RowMatrix& massMatrix() const { return mass_matrix_; }
  const VectorXd& bias() const { return bias_; }
  const Vector3d& com() const { return com_; }
  const Vector3d& comVelocity() const { return com_velocity_; }
  const SoleState& sole(Side side) const { return soles_[side]; }
  Matrix3d bodyRotation(int body) const;
  Vector3d bodyAngularVelocity(int body) const;
  const RowMatrix& pelvisAngularJacobian() const { return pelvis_jacobian_; }

  int joint(const std::string& name) const;  // actuated index, equal to its velocity index minus 6
  const VectorXd& torqueLimit() const { return torque_limit_; }
  const VectorXd& lowerLimit() const { return lower_; }
  const VectorXd& upperLimit() const { return upper_; }

  static constexpr double kSoleHalfLength = 0.10;
  static constexpr double kSoleHalfWidth = 0.0425;

 private:
  struct ModelDeleter {
    void operator()(mjModel* m) const { mj_deleteModel(m); }
  };
  struct DataDeleter {
    void operator()(mjData* d) const { mj_deleteData(d); }
  };
  std::unique_ptr<mjModel, ModelDeleter> model_;
  std::unique_ptr<mjData, DataDeleter> data_;
  double mass_ = 0, carried_ = 0;
  std::array<double, 2> hand_mass_;
  std::array<Vector3d, 2> hand_center_, load_center_;
  std::array<int, 2> hand_body_;
  RowMatrix mass_matrix_, pelvis_jacobian_, jacp_, jacr_;
  VectorXd bias_, torque_limit_, lower_, upper_;
  Vector3d com_, com_velocity_;
  std::array<SoleState, 2> soles_;
  std::array<int, 2> sole_geom_, foot_body_;
  int pelvis_ = 0;
};

}  // namespace humanoid
