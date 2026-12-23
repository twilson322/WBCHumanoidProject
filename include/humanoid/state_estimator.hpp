#pragma once
#include "humanoid/controller.hpp"

namespace humanoid {

// Everything the robot can measure. There is no position or velocity sensor for the body.
struct SensorReading {
  Vector3d gyro = Vector3d::Zero();           // rad/s, IMU axes
  Vector3d accelerometer = Vector3d::Zero();  // m/s^2, IMU axes
  VectorXd joint_position, joint_velocity;
  std::array<Eigen::Matrix<double, 6, 1>, 2>
      foot_wrench;  // what the leg applies to the foot at the ankle: force, moment
};

// Error-state Kalman filter for the pose and velocity of the IMU, its biases and the position of
// each planted foot. The IMU predicts at every tick. A foot that carries load is assumed not to
// move, so the leg's joint angles then measure where the body is.
class StateEstimator {
 public:
  explicit StateEstimator(const mjModel* nominal);

  void initialize(const VectorXd& q);
  const RobotState& update(double dt, const SensorReading& reading);

  const Vector3d& accelerometerBias() const { return accel_bias_; }
  const Vector3d& gyroBias() const { return gyro_bias_; }

 private:
  static constexpr int kStates =
      21;  // position, velocity, attitude, accelerometer bias, gyro bias, two feet
  enum Block {
    kPosition = 0,
    kVelocity = 3,
    kAttitude = 6,
    kAccelBias = 9,
    kGyroBias = 12,
    kFeet = 15
  };
  using Covariance = Eigen::Matrix<double, kStates, kStates>;

  void computeKinematics(const SensorReading& reading);
  double groundForce(int side, const SensorReading& reading) const;
  void predict(double dt, const SensorReading& reading);
  void correct(int side, double confidence);
  void writeBaseState(const SensorReading& reading);

  struct ModelDeleter {
    void operator()(mjModel* m) const { mj_deleteModel(m); }
  };
  struct DataDeleter {
    void operator()(mjData* d) const { mj_deleteData(d); }
  };
  std::unique_ptr<mjModel, ModelDeleter> model_;
  std::unique_ptr<mjData, DataDeleter> data_;
  int imu_site_ = 0, imu_body_ = 0;
  std::array<int, 2> sole_geom_, foot_body_;

  Vector3d position_, velocity_, accel_bias_, gyro_bias_, omega_;
  Matrix3d rotation_;
  std::array<Vector3d, 2> foot_;           // planted foot positions, world
  std::array<Vector3d, 2> foot_from_imu_;  // measured by the joints, IMU axes
  Matrix3d base_from_imu_rotation_;
  Vector3d base_from_imu_;
  RowMatrix imu_jacobian_, imu_jacobian_rotation_;  // of the IMU in the pelvis frame
  Covariance covariance_;
  std::array<bool, 2> planted_ = {true, true};
  RobotState state_;
};

}  // namespace humanoid
