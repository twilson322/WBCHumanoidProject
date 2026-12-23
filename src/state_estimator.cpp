#include "humanoid/state_estimator.hpp"

#include <cmath>

namespace humanoid {
namespace {
constexpr double kGravity = 9.81;
constexpr double kSoleHalfThickness = 0.009;
constexpr double kAccelNoise = 0.05;  // m/s^2, widened to cover foot impacts
constexpr double kGyroNoise = 0.001;  // rad/s
constexpr double kAccelBiasDrift = 0.004;
constexpr double kGyroBiasDrift = 0.0004;
constexpr double kPlantedFootDrift = 0.01;  // m/sqrt(s)
constexpr double kKinematicNoise = 0.004;   // m
constexpr double kPlantedForce = 120;       // N
constexpr double kReleasedForce = 60;       // N

using MapMatrix3 = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>;
using MapVector3 = Eigen::Map<const Vector3d>;

Matrix3d skew(const Vector3d& r) {
  Matrix3d s;
  s << 0, -r.z(), r.y(), r.z(), 0, -r.x(), -r.y(), r.x(), 0;
  return s;
}

Matrix3d exponential(const Vector3d& rotation) {
  const double angle = rotation.norm();
  return angle < 1e-12 ? Matrix3d::Identity()
                       : Eigen::AngleAxisd(angle, rotation / angle).toRotationMatrix();
}
}  // namespace

StateEstimator::StateEstimator(const mjModel* nominal) : model_(mj_copyModel(nullptr, nominal)) {
  data_.reset(mj_makeData(model_.get()));
  imu_site_ = mj_name2id(model_.get(), mjOBJ_SITE, "imu");
  imu_body_ = model_->site_bodyid[imu_site_];
  const char* prefix[2] = {"l", "r"};
  for (int side = 0; side < 2; ++side) {
    sole_geom_[side] = mj_name2id(model_.get(), mjOBJ_GEOM,
                                  (std::string("collision_") + prefix[side] + "_sole").c_str());
    foot_body_[side] =
        mj_name2id(model_.get(), mjOBJ_BODY, (std::string(prefix[side]) + "_foot_link").c_str());
  }
  imu_jacobian_.resize(3, model_->nv);
  imu_jacobian_rotation_.resize(3, model_->nv);
  state_.q.setZero(model_->nq);
  state_.v.setZero(model_->nv);
}

// Places the pelvis at the origin and reads every pose relative to it.
void StateEstimator::computeKinematics(const SensorReading& reading) {
  mjData* data = data_.get();
  mju_zero(data->qpos, 7);
  data->qpos[3] = 1;
  mju_copy(data->qpos + 7, reading.joint_position.data(), model_->nu);
  mj_kinematics(model_.get(), data);
  mj_comPos(model_.get(), data);
  const Matrix3d imu_rotation = MapMatrix3(data->site_xmat + 9 * imu_site_);
  const Vector3d imu_position = MapVector3(data->site_xpos + 3 * imu_site_);
  base_from_imu_rotation_ = imu_rotation.transpose();
  base_from_imu_ = -(base_from_imu_rotation_ * imu_position);
  mj_jac(model_.get(), data, imu_jacobian_.data(), imu_jacobian_rotation_.data(),
         imu_position.data(), imu_body_);
  for (int side = 0; side < 2; ++side) {
    const int geom = sole_geom_[side];
    const Matrix3d sole_rotation = MapMatrix3(data->geom_xmat + 9 * geom);
    const Vector3d sole =
        MapVector3(data->geom_xpos + 3 * geom) - kSoleHalfThickness * sole_rotation.col(2);
    foot_from_imu_[side] = base_from_imu_rotation_ * (sole - imu_position);
  }
}

// Vertical force from the floor. The ankle sensor also feels the foot being swung, so only the
// vertical part is kept and the foot's weight is taken out.
double StateEstimator::groundForce(int side, const SensorReading& reading) const {
  const mjData* data = data_.get();
  const int body = foot_body_[side];
  const Matrix3d foot_axes =
      rotation_ * base_from_imu_rotation_ * MapMatrix3(data->xmat + 9 * body);
  const Vector3d from_leg = foot_axes * reading.foot_wrench[side].head<3>();
  return model_->body_mass[body] * kGravity - from_leg.z();
}

void StateEstimator::initialize(const VectorXd& q) {
  SensorReading reading;
  reading.joint_position = q.tail(model_->nu);
  computeKinematics(reading);
  const Matrix3d base = Eigen::Quaterniond(q[3], q[4], q[5], q[6]).toRotationMatrix();
  rotation_ = base * base_from_imu_rotation_.transpose();
  position_ = q.head<3>() - rotation_ * base_from_imu_;
  velocity_.setZero();
  accel_bias_.setZero();
  gyro_bias_.setZero();
  for (int side = 0; side < 2; ++side) {
    foot_[side] = position_ + rotation_ * foot_from_imu_[side];
  }
  Eigen::Matrix<double, kStates, 1> deviation;
  deviation << Vector3d::Constant(0.01), Vector3d::Constant(0.05), Vector3d::Constant(0.03),
      Vector3d::Constant(0.1), Vector3d::Constant(0.01),
      Eigen::Matrix<double, 6, 1>::Constant(0.01);
  covariance_ = deviation.array().square().matrix().asDiagonal();
}

void StateEstimator::predict(double dt, const SensorReading& reading) {
  omega_ = reading.gyro - gyro_bias_;
  const Vector3d force = reading.accelerometer - accel_bias_;
  const Vector3d acceleration = rotation_ * force - Vector3d(0, 0, kGravity);

  Covariance transition = Covariance::Identity();
  transition.block<3, 3>(kPosition, kVelocity) = dt * Matrix3d::Identity();
  transition.block<3, 3>(kVelocity, kAttitude) = -dt * skew(rotation_ * force);
  transition.block<3, 3>(kVelocity, kAccelBias) = -dt * rotation_;
  transition.block<3, 3>(kAttitude, kGyroBias) = -dt * rotation_;

  position_ += dt * velocity_ + 0.5 * dt * dt * acceleration;
  velocity_ += dt * acceleration;
  rotation_ = rotation_ * exponential(dt * omega_);
  rotation_ = Eigen::Quaterniond(rotation_).normalized().toRotationMatrix();

  covariance_ = transition * covariance_ * transition.transpose();
  const auto addNoise = [&](int block, double variance) {
    covariance_.diagonal().segment<3>(block).array() += variance;
  };
  addNoise(kVelocity, kAccelNoise * kAccelNoise * dt);
  addNoise(kAttitude, kGyroNoise * kGyroNoise * dt);
  addNoise(kAccelBias, kAccelBiasDrift * kAccelBiasDrift * dt);
  addNoise(kGyroBias, kGyroBiasDrift * kGyroBiasDrift * dt);
  for (int side = 0; side < 2; ++side) {
    addNoise(kFeet + 3 * side, kPlantedFootDrift * kPlantedFootDrift * dt);
  }
}

void StateEstimator::correct(int side, double confidence) {
  const int block = kFeet + 3 * side;
  const Vector3d lever = rotation_ * foot_from_imu_[side];
  Eigen::Matrix<double, 3, kStates> measurement = Eigen::Matrix<double, 3, kStates>::Zero();
  measurement.block<3, 3>(0, kPosition) = Matrix3d::Identity();
  measurement.block<3, 3>(0, kAttitude) = -skew(lever);
  measurement.block<3, 3>(0, block) = -Matrix3d::Identity();
  const Vector3d residual = foot_[side] - (position_ + lever);
  const Matrix3d innovation = measurement * covariance_ * measurement.transpose() +
                              kKinematicNoise * kKinematicNoise / confidence * Matrix3d::Identity();
  const Eigen::Matrix<double, kStates, 3> gain =
      covariance_ * measurement.transpose() * innovation.inverse();
  const Eigen::Matrix<double, kStates, 1> correction = gain * residual;
  const Covariance keep = Covariance::Identity() - gain * measurement;
  covariance_ = keep * covariance_;
  covariance_ = 0.5 * (covariance_ + covariance_.transpose()).eval();

  position_ += correction.segment<3>(kPosition);
  velocity_ += correction.segment<3>(kVelocity);
  rotation_ = exponential(correction.segment<3>(kAttitude)) * rotation_;
  accel_bias_ += correction.segment<3>(kAccelBias);
  gyro_bias_ += correction.segment<3>(kGyroBias);
  for (int foot = 0; foot < 2; ++foot) {
    foot_[foot] += correction.segment<3>(kFeet + 3 * foot);
  }
}

void StateEstimator::writeBaseState(const SensorReading& reading) {
  const Matrix3d base = rotation_ * base_from_imu_rotation_;
  const Vector3d lever = rotation_ * base_from_imu_;
  // The IMU sits above the waist, so the waist joints' own motion has to be removed.
  const Vector3d waist_rate =
      base * imu_jacobian_rotation_.rightCols(model_->nu) * reading.joint_velocity;
  const Vector3d waist_velocity =
      base * imu_jacobian_.rightCols(model_->nu) * reading.joint_velocity;
  const Vector3d base_rate = rotation_ * omega_ - waist_rate;
  const Vector3d base_velocity = velocity_ - waist_velocity + base_rate.cross(lever);

  state_.q.head<3>() = position_ + lever;
  const Eigen::Quaterniond attitude(base);
  state_.q.segment<4>(3) << attitude.w(), attitude.x(), attitude.y(), attitude.z();
  state_.q.tail(model_->nu) = reading.joint_position;
  state_.v.head<3>() = base_velocity;
  state_.v.segment<3>(3) = base.transpose() * base_rate;
  state_.v.tail(model_->nu) = reading.joint_velocity;
}

const RobotState& StateEstimator::update(double dt, const SensorReading& reading) {
  computeKinematics(reading);
  predict(dt, reading);
  for (int side = 0; side < 2; ++side) {
    const double load = groundForce(side, reading);
    state_.foot_load[side] = load;
    const bool was_planted = planted_[side];
    planted_[side] = load > (was_planted ? kReleasedForce : kPlantedForce);
    if (!planted_[side]) {
      continue;
    }
    if (!was_planted) {
      // A new foothold: start from where the leg says the foot is and forget the old one.
      const int block = kFeet + 3 * side;
      foot_[side] = position_ + rotation_ * foot_from_imu_[side];
      covariance_.middleRows<3>(block) = covariance_.middleRows<3>(kPosition);
      covariance_.middleCols<3>(block) = covariance_.middleCols<3>(kPosition);
      covariance_.block<3, 3>(block, block) =
          covariance_.block<3, 3>(kPosition, kPosition) + 1e-4 * Matrix3d::Identity();
      continue;
    }
    correct(side, std::min(load / 400, 1.0));
  }
  writeBaseState(reading);
  return state_;
}

}  // namespace humanoid
