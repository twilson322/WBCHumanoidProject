#include "humanoid/controller.hpp"

#include <cmath>

namespace humanoid {
namespace {
constexpr double kFootLoadedForce = 80;      // N that counts as touchdown
constexpr double kPlanLeak = 12;             // 1/s, pulls the planned joint motion back to the measured one
constexpr double kFrictionCompensation = 0.7;
constexpr double kFrictionSpeed = 0.08;      // rad/s over which friction compensation fades in

double minimumJerk(double s) { return s * s * s * (10 + s * (6 * s - 15)); }
double minimumJerkRate(double s) { return 30 * s * s * (1 + s * (s - 2)); }
double minimumJerkCurvature(double s) { return 60 * s * (1 + s * (2 * s - 3)); }

Matrix3d yawRotation(double yaw) { return Eigen::AngleAxisd(yaw, Vector3d::UnitZ()).toRotationMatrix(); }

// Rotation that carries `from` to `to`, as a world-axes rotation vector.
Vector3d rotationError(const Matrix3d& from, const Matrix3d& to) {
  const Eigen::AngleAxisd error(to * from.transpose());
  return error.angle() * error.axis();
}

double wrap(double angle) { return std::remainder(angle, 2 * M_PI); }
}  // namespace

double yawOf(const Matrix3d& rotation) { return std::atan2(rotation(1, 0), rotation(0, 0)); }

WalkingController::WalkingController(const mjModel* nominal, const GaitParameters& gait)
    : robot_(nominal), planner_(gait), qp_(robot_) {
  standing_ = standingPose(robot_).tail(robot_.nu());
  torque_.setZero(robot_.nu());
  torque_limit_ = 0.95 * robot_.torqueLimit();
  strength_.setOnes(robot_.nu());
  friction_ = Eigen::Map<const VectorXd>(robot_.mj()->dof_frictionloss + 6, robot_.nu());
}

VectorXd WalkingController::standingPose(const RobotModel& robot) {
  VectorXd q = VectorXd::Zero(robot.nq());
  q.head<7>() << 0, 0, 1.0, 1, 0, 0, 0;
  const std::pair<const char*, double> pose[] = {
      {"l_shoulder_aa", 0.15}, {"r_shoulder_aa", -0.15}, {"l_shoulder_fe", 0.1},  {"r_shoulder_fe", 0.1},
      {"l_elbow_fe", -0.6},    {"r_elbow_fe", -0.6},     {"l_hip_aa", 0.0},       {"r_hip_aa", 0.0},
      {"l_hip_fe", -0.55},     {"r_hip_fe", -0.55},      {"l_knee_fe", 1.15},     {"r_knee_fe", 1.15},
      {"l_ankle_pd", -0.62},   {"r_ankle_pd", -0.62}};
  for (const auto& [name, angle] : pose) q[7 + robot.joint(name)] = angle;
  return q;
}

VectorXd WalkingController::carryingPose(const RobotModel& robot) {
  VectorXd q = standingPose(robot);
  const std::pair<const char*, double> pose[] = {
      {"l_shoulder_aa", 0.0}, {"r_shoulder_aa", 0.0}, {"l_shoulder_fe", -0.1}, {"r_shoulder_fe", -0.1},
      {"l_shoulder_ie", 0.1}, {"r_shoulder_ie", -0.1}, {"l_elbow_fe", -1.8}, {"r_elbow_fe", -1.8}};
  for (const auto& [name, angle] : pose) q[7 + robot.joint(name)] = angle;
  return q;
}

void WalkingController::holdBox() {
  carrying_ = true;
  standing_ = carryingPose(robot_).tail(robot_.nu());
}

Eigen::Matrix<double, 6, 1> WalkingController::swingAcceleration(const SoleState& sole) {
  const double phase = plan_.swing_phase, rate = plan_.swing_rate;
  const Vector3d goal = plan_.foothold.position;
  const Matrix3d heading = yawRotation(heading_);
  const Vector3d travel = heading.transpose() * (goal - liftoff_.position);

  Vector3d position = Vector3d::Zero(), velocity = Vector3d::Zero(), acceleration = Vector3d::Zero();
  // On stairs the foot goes up before it goes forward, and forward before it goes down.
  constexpr double kStair = 0.03;  // m of height change
  const double climb = goal.z() - liftoff_.position.z();
  const bool up = climb > kStair, down = climb < -kStair;
  const double peak = down ? 0.62 : 0.45;  // fraction of the swing at which lift tops out
  const double delay = up ? 0.18 : 0;
  const double arrivals[2] = {up || down ? (up ? 1.0 : 0.74) : planner_.gait().forward_arrival, planner_.gait().sideways_arrival};
  for (int axis = 0; axis < 2; ++axis) {
    const double wait = axis == 0 ? delay : 0, span = arrivals[axis] - wait;
    const double s = std::clamp((phase - wait) / span, 0.0, 1.0), s_rate = rate / span;
    // An arrival after touchdown still has to put the foot on its target when it lands.
    const double reach = travel[axis] / minimumJerk(std::min((1 - wait) / span, 1.0));
    position[axis] = minimumJerk(s) * reach;
    velocity[axis] = minimumJerkRate(s) * s_rate * reach;
    acceleration[axis] = minimumJerkCurvature(s) * s_rate * s_rate * reach;
  }
  position = liftoff_.position + heading * position;
  velocity = heading * velocity;
  acceleration = heading * acceleration;

  const bool rising = phase < peak;
  const double top = std::max({liftoff_.position.z(), goal.z(),
                               planner_.terrain().level() ? goal.z() : planner_.highestGround(liftoff_.position.x(), goal.x())}) +
                     planner_.gait().clearance;
  const double from = rising ? liftoff_.position.z() : top;
  const double to = rising ? top : goal.z() - 0.004;
  const double span = rising ? peak : 1 - peak;
  const double u = (rising ? phase : phase - peak) / span, u_rate = rate / span;
  position.z() = from + minimumJerk(u) * (to - from);
  velocity.z() = minimumJerkRate(u) * u_rate * (to - from);
  acceleration.z() = minimumJerkCurvature(u) * u_rate * u_rate * (to - from);
  if (plan_.swing_overtime > 0) {
    velocity.setZero();
    acceleration.setZero();
    constexpr double kSearchSpeed = 0.25;  // m/s, downward until the sole finds the floor
    position.z() = goal.z() - 0.004 - kSearchSpeed * plan_.swing_overtime;
    velocity.z() = -kSearchSpeed;
  }

  Eigen::Matrix<double, 6, 1> out;
  out.head<3>() = acceleration + 400 * (position - sole.position) + 40 * (velocity - sole.velocity);
  const double yaw = liftoff_.yaw + minimumJerk(phase) * wrap(plan_.foothold.yaw - liftoff_.yaw);
  out.tail<3>() = 400 * rotationError(sole.rotation, plan_.foothold_tilt * yawRotation(yaw)) - 40 * sole.angular_velocity;
  return out;
}

VectorXd WalkingController::postureAcceleration(const RobotState& state) const {
  VectorXd target = standing_;
  // Arms swing against the legs, which cancels part of the yaw momentum of the swing leg.
  const Vector3d stride = robot_.sole(kLeft).position - robot_.sole(kRight).position;
  const double lead = std::cos(heading_) * stride.x() + std::sin(heading_) * stride.y();
  const double swing = carrying_ ? 0 : (planner_.terrain().level() ? 0.8 : 0.3) * lead;
  target[robot_.joint("l_shoulder_fe")] += swing;
  target[robot_.joint("r_shoulder_fe")] -= swing;
  return 100 * (target - state.q.tail(robot_.nu())) - 20 * state.v.tail(robot_.nu());
}

const VectorXd& WalkingController::update(double dt, const RobotState& state) {
  dt_ = dt;
  robot_.update(state.q, state.v);
  std::array<FootPose, 2> soles;
  std::array<bool, 2> loaded;
  for (int side = 0; side < 2; ++side) {
    const SoleState& sole = robot_.sole(Side(side));
    soles[side] = {sole.position, yawOf(sole.rotation)};
    loaded[side] = state.foot_load[side] > kFootLoadedForce;
  }
  const VectorXd joints = state.q.tail(robot_.nu()), joint_rates = state.v.tail(robot_.nu());
  if (!started_) {
    planner_.reset(soles[kLeft], soles[kRight]);
    planned_position_ = joints;
    planned_velocity_ = joint_rates;
    heading_ = 0.5 * (soles[0].yaw + soles[1].yaw);
    started_ = true;
  }

  const Side support = plan_.swinging ? other(plan_.swing) : kLeft;
  const double mean_sole = 0.5 * (soles[0].position.z() + soles[1].position.z());
  const bool level = planner_.terrain().level();
  const double ground = !level && was_updated_ ? plan_.ground : plan_.swinging ? soles[support].position.z() : mean_sole;
  const double height = robot_.com().z() - ground;
  plan_ = planner_.update(dt, robot_.com().head<2>(), robot_.comVelocity().head<2>(), height, soles, loaded);
  was_updated_ = true;
  if (plan_.swinging && !was_swinging_) liftoff_ = soles[plan_.swing];
  was_swinging_ = plan_.swinging;
  heading_ += std::clamp(4 * dt * wrap(plan_.heading - heading_), -0.8 * dt, 0.8 * dt);

  WholeBodyTask task;
  task.in_contact = plan_.in_contact;
  task.load_share = plan_.load_share;
  task.com_acceleration.head<2>() = plan_.com_acceleration;
  task.com_acceleration.z() =
      80 * (planner_.gait().com_height - height) - 16 * robot_.comVelocity().z();
  if (!level) task.com_acceleration.z() += 16 * plan_.ground_velocity + plan_.ground_acceleration;
  const int pelvis = 1;
  task.pelvis_angular_acceleration = 120 * rotationError(robot_.bodyRotation(pelvis), yawRotation(heading_)) -
                                     18 * robot_.bodyAngularVelocity(pelvis);
  if (plan_.swinging) task.swing_acceleration = swingAcceleration(robot_.sole(plan_.swing));
  task.joint_acceleration = postureAcceleration(state);
  task.torque_limit = torque_limit_.cwiseProduct(strength_);

  solution_ = &qp_.solve(robot_, joint_rates, joints, task);
  if (!solution_->ok) {
    ++failed_solves_;
    planned_velocity_ *= 0.98;
  } else {
    planned_velocity_ += dt * solution_->acceleration.tail(robot_.nu());
  }
  planned_velocity_ += kPlanLeak * dt * (joint_rates - planned_velocity_);
  planned_position_ += dt * (planned_velocity_ + kPlanLeak * (joints - planned_position_));

  // A joint-level loop around the planned motion absorbs what the rigid model leaves out: friction and soft contact.
  const VectorXd inertia = robot_.massMatrix().diagonal().tail(robot_.nu());
  const VectorXd feedback = inertia.cwiseProduct(200 * (planned_position_ - joints) + 25 * (planned_velocity_ - joint_rates))
                                .cwiseMin(80.0).cwiseMax(-80.0);
  const VectorXd friction = kFrictionCompensation * friction_.cwiseProduct(
      (planned_velocity_ / kFrictionSpeed).array().tanh().matrix());
  torque_ = (solution_->torque + feedback + friction).cwiseQuotient(strength_.cwiseMax(0.2));
  torque_ = torque_.cwiseMin(robot_.torqueLimit()).cwiseMax(-robot_.torqueLimit());
  return torque_;
}

}  // namespace humanoid
