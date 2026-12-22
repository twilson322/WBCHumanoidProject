#include "humanoid/plant.hpp"

#include <cmath>

namespace humanoid {
namespace {
constexpr double kGyroNoise = 0.005;         // rad/s
constexpr double kGyroBias = 0.003;          // rad/s
constexpr double kAccelNoise = 0.06;         // m/s^2
constexpr double kAccelBias = 0.05;          // m/s^2
constexpr double kEncoderStep = 9.6e-5;      // rad, 16-bit encoder
constexpr double kJointVelocityNoise = 0.01; // rad/s
constexpr double kFootForceNoise = 4;        // N
constexpr double kFootMomentNoise = 0.3;     // Nm
}  // namespace

Plant::Plant(const mjModel* nominal, const PlantOptions& options)
    : model_(mj_copyModel(nullptr, nominal)), options_(options), random_(options.seed) {
  mjModel* m = model_.get();
  torso_ = mj_name2id(m, mjOBJ_BODY, "torso_link");
  if (options.payload > 0) {
    const Vector3d offset(0.30, 0, 0.12);
    const double before = m->body_mass[torso_], after = before + options.payload;
    Eigen::Map<Vector3d> center(m->body_ipos + 3 * torso_);
    const Vector3d arm = offset - center;
    center += options.payload / after * arm;
    const double reduced = before * options.payload / after;
    for (int axis = 0; axis < 3; ++axis) m->body_inertia[3 * torso_ + axis] += reduced * arm.squaredNorm() * 2.0 / 3;
    m->body_mass[torso_] = after;
  }
  for (int i = 0; i < m->npair; ++i)
    if (m->pair_dim[i] == 4) m->pair_friction[5 * i] = m->pair_friction[5 * i + 1] = options.floor_friction;
  data_.reset(mj_makeData(m));
  if (options.payload > 0) mj_setConst(m, data_.get());
  torque_.setZero(m->nu);
  strength_.setOnes(m->nu);
  std::normal_distribution<double> normal;
  for (int axis = 0; axis < 3; ++axis) {
    gyro_bias_[axis] = options.sensor_noise * kGyroBias * normal(random_);
    accel_bias_[axis] = options.sensor_noise * kAccelBias * normal(random_);
  }
}

void Plant::place(const VectorXd& q) {
  mjModel* m = model_.get();
  mjData* d = data_.get();
  mj_resetData(m, d);
  mju_copy(d->qpos, q.data(), m->nq);
  mj_forward(m, d);
  double lowest = 1e9;
  for (const char* name : {"collision_l_sole", "collision_r_sole"}) {
    const int geom = mj_name2id(m, mjOBJ_GEOM, name);
    for (int corner = 0; corner < 4; ++corner) {
      const double local[3] = {(corner & 1 ? 1 : -1) * m->geom_size[3 * geom],
                               (corner & 2 ? 1 : -1) * m->geom_size[3 * geom + 1], -m->geom_size[3 * geom + 2]};
      double world[3];
      mju_mulMatVec3(world, d->geom_xmat + 9 * geom, local);
      lowest = std::min(lowest, world[2] + d->geom_xpos[3 * geom + 2]);
    }
  }
  d->qpos[2] -= lowest;
  mj_forward(m, d);
}

void Plant::step(const VectorXd& torque_command) {
  mjData* d = data_.get();
  const double blend = 1 - std::exp(-timestep() / options_.motor_lag);
  torque_ += blend * (torque_command - torque_);
  Eigen::Map<VectorXd>(d->ctrl, model_->nu) = torque_.cwiseProduct(strength_);
  Eigen::Map<Vector3d>(d->xfrc_applied + 6 * torso_) = push_;
  mj_step(model_.get(), d);
}

RobotState Plant::truth() const {
  const mjData* d = data_.get();
  RobotState state;
  state.q = Eigen::Map<const VectorXd>(d->qpos, model_->nq);
  state.v = Eigen::Map<const VectorXd>(d->qvel, model_->nv);
  for (int side = 0; side < 2; ++side) {
    const int sole = mj_name2id(model_.get(), mjOBJ_GEOM, side == kLeft ? "collision_l_sole" : "collision_r_sole");
    for (int i = 0; i < d->ncon; ++i) {
      if (d->contact[i].geom[0] != sole && d->contact[i].geom[1] != sole) continue;
      double wrench[6];
      mj_contactForce(model_.get(), d, i, wrench);
      state.foot_load[side] += wrench[0];
    }
  }
  return state;
}

bool Plant::hitsRiser() const {
  const mjData* d = data_.get();
  for (int i = 0; i < d->ncon; ++i) {
    if (d->contact[i].dim != 4 || std::abs(d->contact[i].frame[2]) > 0.7) continue;
    double wrench[6];
    mj_contactForce(model_.get(), d, i, wrench);
    if (wrench[0] > 50) return true;
  }
  return false;
}

SensorReading Plant::sense() {
  const mjModel* m = model_.get();
  const mjData* d = data_.get();
  const double scale = options_.sensor_noise;
  std::normal_distribution<double> normal;
  const auto measure = [&](const char* name, double noise) {
    const Vector3d value =
        Eigen::Map<const Vector3d>(d->sensordata + m->sensor_adr[mj_name2id(m, mjOBJ_SENSOR, name)]);
    return Vector3d(value + scale * noise * Vector3d(normal(random_), normal(random_), normal(random_)));
  };
  SensorReading reading;
  reading.gyro = measure("imu_gyro", kGyroNoise) + gyro_bias_;
  reading.accelerometer = measure("imu_accel", kAccelNoise) + accel_bias_;
  reading.joint_position = Eigen::Map<const VectorXd>(d->qpos + 7, m->nu);
  reading.joint_velocity = Eigen::Map<const VectorXd>(d->qvel + 6, m->nu);
  if (scale > 0) {
    reading.joint_position = kEncoderStep * (reading.joint_position / kEncoderStep).array().round().matrix();
    for (int i = 0; i < m->nu; ++i) reading.joint_velocity[i] += scale * kJointVelocityNoise * normal(random_);
  }
  reading.foot_wrench[kLeft] << measure("l_foot_force", kFootForceNoise), measure("l_foot_torque", kFootMomentNoise);
  reading.foot_wrench[kRight] << measure("r_foot_force", kFootForceNoise), measure("r_foot_torque", kFootMomentNoise);
  return reading;
}

bool Plant::fallen() const {
  return data_->qpos[2] - options_.terrain.height(data_->qpos[0]) < 0.65 || data_->xmat[9 * torso_ + 8] < 0.6 || !std::isfinite(data_->qpos[2]);
}

}  // namespace humanoid
