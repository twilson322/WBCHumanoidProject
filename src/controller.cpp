#include "humanoid/controller.hpp"

#include <cmath>

namespace humanoid {
namespace {
constexpr double kFootLoadedForce = 80;  // N that counts as touchdown
constexpr double kPlanLeak = 12;  // 1/s, pulls the planned joint motion back to the measured one
constexpr double kFrictionCompensation = 0.7;
constexpr double kStairHeight = 0.03;    // m of height change that counts as a step up or down
constexpr double kFrictionSpeed = 0.08;  // rad/s over which friction compensation fades in

double minimumJerk(double progress) {
  return progress * progress * progress * (10 + progress * (6 * progress - 15));
}
double minimumJerkRate(double progress) {
  return 30 * progress * progress * (1 + progress * (progress - 2));
}
double minimumJerkCurvature(double progress) {
  return 60 * progress * (1 + progress * (2 * progress - 3));
}

Matrix3d yawRotation(double yaw) {
  return Eigen::AngleAxisd(yaw, Vector3d::UnitZ()).toRotationMatrix();
}

// Rotation that carries `from` to `to`, as a world-axes rotation vector.
Vector3d rotationError(const Matrix3d& from, const Matrix3d& to) {
  const Eigen::AngleAxisd error(to * from.transpose());
  return error.angle() * error.axis();
}

double wrap(double angle) {
  return std::remainder(angle, 2 * M_PI);
}
}  // namespace

double yawOf(const Matrix3d& rotation) {
  return std::atan2(rotation(1, 0), rotation(0, 0));
}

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
      {"l_shoulder_aa", 0.15}, {"r_shoulder_aa", -0.15}, {"l_shoulder_fe", 0.1},
      {"r_shoulder_fe", 0.1},  {"l_elbow_fe", -0.6},     {"r_elbow_fe", -0.6},
      {"l_hip_aa", 0.0},       {"r_hip_aa", 0.0},        {"l_hip_fe", -0.55},
      {"r_hip_fe", -0.55},     {"l_knee_fe", 1.15},      {"r_knee_fe", 1.15},
      {"l_ankle_pd", -0.62},   {"r_ankle_pd", -0.62}};
  for (const auto& [name, angle] : pose) {
    q[7 + robot.joint(name)] = angle;
  }
  return q;
}

VectorXd WalkingController::carryingPose(const RobotModel& robot) {
  VectorXd q = standingPose(robot);
  const std::pair<const char*, double> pose[] = {{"l_shoulder_aa", 0.0},  {"r_shoulder_aa", 0.0},
                                                 {"l_shoulder_fe", -0.1}, {"r_shoulder_fe", -0.1},
                                                 {"l_shoulder_ie", 0.1},  {"r_shoulder_ie", -0.1},
                                                 {"l_elbow_fe", -1.8},    {"r_elbow_fe", -1.8}};
  for (const auto& [name, angle] : pose) {
    q[7 + robot.joint(name)] = angle;
  }
  return q;
}

void WalkingController::holdBox() {
  carrying_ = true;
  standing_ = carryingPose(robot_).tail(robot_.nu());
}

// Path of the swinging foot forward and sideways, measured from where it left the ground.
WalkingController::SwingPath WalkingController::horizontalSwing() const {
  // On stairs the foot goes up before it goes forward, and forward before it goes down.
  const double climb = plan_.foothold.position.z() - liftoff_.position.z();
  const bool climbing = climb > kStairHeight;
  const bool descending = climb < -kStairHeight;
  const double forward_arrival = climbing     ? 1.0
                                 : descending ? 0.74
                                              : planner_.gait().forward_arrival;
  const double arrivals[2] = {forward_arrival, planner_.gait().sideways_arrival};
  const double waits[2] = {climbing ? 0.18 : 0, 0};
  const Matrix3d heading = yawRotation(heading_);
  const Vector3d travel = heading.transpose() * (plan_.foothold.position - liftoff_.position);

  SwingPath path;
  for (int axis = 0; axis < 2; ++axis) {
    const double span = arrivals[axis] - waits[axis];
    const double progress = std::clamp((plan_.swing_phase - waits[axis]) / span, 0.0, 1.0);
    const double progress_rate = plan_.swing_rate / span;
    // An arrival after touchdown still has to put the foot on its target when it lands.
    const double reach = travel[axis] / minimumJerk(std::min((1 - waits[axis]) / span, 1.0));
    path.position[axis] = minimumJerk(progress) * reach;
    path.velocity[axis] = minimumJerkRate(progress) * progress_rate * reach;
    path.acceleration[axis] =
        minimumJerkCurvature(progress) * progress_rate * progress_rate * reach;
  }
  path.position = liftoff_.position + heading * path.position;
  path.velocity = heading * path.velocity;
  path.acceleration = heading * path.acceleration;
  return path;
}

void WalkingController::addLift(SwingPath& path) const {
  constexpr double kPressDepth = 0.004;  // m below the floor, so that the sole surely lands
  constexpr double kSearchSpeed = 0.25;  // m/s, downward until the sole finds the floor
  const double start = liftoff_.position.z();
  const double goal = plan_.foothold.position.z();
  const double highest_ground =
      planner_.terrain().level()
          ? goal
          : planner_.highestGround(liftoff_.position.x(), plan_.foothold.position.x());
  const double top = std::max({start, goal, highest_ground}) + planner_.gait().clearance;
  const double peak_phase = goal - start < -kStairHeight ? 0.62 : 0.45;

  const bool rising = plan_.swing_phase < peak_phase;
  const double from = rising ? start : top;
  const double to = rising ? top : goal - kPressDepth;
  const double span = rising ? peak_phase : 1 - peak_phase;
  const double progress = (rising ? plan_.swing_phase : plan_.swing_phase - peak_phase) / span;
  const double progress_rate = plan_.swing_rate / span;
  path.position.z() = from + minimumJerk(progress) * (to - from);
  path.velocity.z() = minimumJerkRate(progress) * progress_rate * (to - from);
  path.acceleration.z() =
      minimumJerkCurvature(progress) * progress_rate * progress_rate * (to - from);
  if (plan_.swing_overtime > 0) {
    path.velocity.setZero();
    path.acceleration.setZero();
    path.position.z() = goal - kPressDepth - kSearchSpeed * plan_.swing_overtime;
    path.velocity.z() = -kSearchSpeed;
  }
}

Eigen::Matrix<double, 6, 1> WalkingController::swingAcceleration(const SoleState& sole) const {
  constexpr double kStiffness = 400;
  constexpr double kDamping = 40;
  SwingPath path = horizontalSwing();
  addLift(path);
  const double yaw =
      liftoff_.yaw + minimumJerk(plan_.swing_phase) * wrap(plan_.foothold.yaw - liftoff_.yaw);
  Eigen::Matrix<double, 6, 1> acceleration;
  acceleration.head<3>() = path.acceleration + kStiffness * (path.position - sole.position) +
                           kDamping * (path.velocity - sole.velocity);
  acceleration.tail<3>() =
      kStiffness * rotationError(sole.rotation, plan_.foothold_tilt * yawRotation(yaw)) -
      kDamping * sole.angular_velocity;
  return acceleration;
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
  joints_ = state.q.tail(robot_.nu());
  joint_rates_ = state.v.tail(robot_.nu());
  updatePlan(state);
  task_ = wholeBodyTask(state);
  solution_ =
      network_ ? &network_->solve(robot_, task_) : &qp_.solve(robot_, joint_rates_, joints_, task_);
  updatePlannedMotion();
  torque_ = motorTorque();
  return torque_;
}

void WalkingController::updatePlan(const RobotState& state) {
  std::array<FootPose, 2> soles;
  std::array<bool, 2> loaded;
  for (int side = 0; side < 2; ++side) {
    const SoleState& sole = robot_.sole(Side(side));
    soles[side] = {sole.position, yawOf(sole.rotation)};
    loaded[side] = state.foot_load[side] > kFootLoadedForce;
  }
  if (!started_) {
    planner_.reset(soles[kLeft], soles[kRight]);
    planned_position_ = joints_;
    planned_velocity_ = joint_rates_;
    heading_ = 0.5 * (soles[kLeft].yaw + soles[kRight].yaw);
  }
  height_ = robot_.com().z() - groundHeight(soles);
  started_ = true;
  plan_ = planner_.update(dt_, robot_.com().head<2>(), robot_.comVelocity().head<2>(), height_,
                          soles, loaded);
  if (plan_.swinging && !was_swinging_) {
    liftoff_ = soles[plan_.swing];
  }
  was_swinging_ = plan_.swinging;
  heading_ += std::clamp(4 * dt_ * wrap(plan_.heading - heading_), -0.8 * dt_, 0.8 * dt_);
}

double WalkingController::groundHeight(const std::array<FootPose, 2>& soles) const {
  if (!planner_.terrain().level() && started_) {
    return plan_.ground;
  }
  if (plan_.swinging) {
    return soles[other(plan_.swing)].position.z();
  }
  return 0.5 * (soles[kLeft].position.z() + soles[kRight].position.z());
}

WholeBodyTask WalkingController::wholeBodyTask(const RobotState& state) const {
  constexpr int kPelvis = 1;
  WholeBodyTask task;
  task.in_contact = plan_.in_contact;
  task.load_share = plan_.load_share;
  task.com_acceleration.head<2>() = plan_.com_acceleration;
  task.com_acceleration.z() =
      80 * (planner_.gait().com_height - height_) - 16 * robot_.comVelocity().z();
  if (!planner_.terrain().level()) {
    task.com_acceleration.z() += 16 * plan_.ground_velocity + plan_.ground_acceleration;
  }
  task.pelvis_angular_acceleration =
      120 * rotationError(robot_.bodyRotation(kPelvis), yawRotation(heading_)) -
      18 * robot_.bodyAngularVelocity(kPelvis);
  if (plan_.swinging) {
    task.swing_acceleration = swingAcceleration(robot_.sole(plan_.swing));
  }
  task.joint_acceleration = postureAcceleration(state);
  task.torque_limit = torque_limit_.cwiseProduct(strength_);
  return task;
}

void WalkingController::updatePlannedMotion() {
  if (solution_->ok) {
    planned_velocity_ += dt_ * solution_->acceleration.tail(robot_.nu());
  } else {
    ++failed_solves_;
    planned_velocity_ *= 0.98;
  }
  planned_velocity_ += kPlanLeak * dt_ * (joint_rates_ - planned_velocity_);
  planned_position_ += dt_ * (planned_velocity_ + kPlanLeak * (joints_ - planned_position_));
}

// A joint-level loop around the planned motion absorbs what the rigid model leaves out: friction
// and soft contact.
VectorXd WalkingController::motorTorque() const {
  constexpr double kMaxFeedback = 80;  // Nm
  const VectorXd inertia = robot_.massMatrix().diagonal().tail(robot_.nu());
  const VectorXd feedback = inertia
                                .cwiseProduct(200 * (planned_position_ - joints_) +
                                              25 * (planned_velocity_ - joint_rates_))
                                .cwiseMin(kMaxFeedback)
                                .cwiseMax(-kMaxFeedback);
  const VectorXd friction =
      kFrictionCompensation *
      friction_.cwiseProduct((planned_velocity_ / kFrictionSpeed).array().tanh().matrix());
  return (solution_->torque + feedback + friction)
      .cwiseQuotient(strength_.cwiseMax(0.2))
      .cwiseMin(robot_.torqueLimit())
      .cwiseMax(-robot_.torqueLimit());
}

}  // namespace humanoid
