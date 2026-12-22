// The same controller, estimator and physics as every study, exported for the web page.
#include <emscripten.h>

#include <memory>

#include "humanoid/scenario.hpp"

using namespace humanoid;

namespace {

struct Live {
  std::unique_ptr<Plant> plant;
  std::unique_ptr<WalkingController> controller;
  std::unique_ptr<StateEstimator> estimator;
  std::unique_ptr<FaultMonitor> monitor;
  VectorXd torque;
  VelocityCommand command, applied;
  Vector3d push = Vector3d::Zero();
  double push_until = 0, speed_scale = 1;
  double fell_at = -1;  // s, negative while upright
  bool respond = true, walking = true;
};

mjModel* model = nullptr;
Live live;
std::vector<float> body_poses;
float telemetry[48];
constexpr double kCollapseSeconds = 2;

void writeTelemetry(const RobotState& truth) {
  const mjData* d = live.plant->data();
  for (int body = 0; body < model->nbody; ++body) {
    for (int i = 0; i < 3; ++i) body_poses[7 * body + i] = float(d->xpos[3 * body + i]);
    for (int i = 0; i < 4; ++i) body_poses[7 * body + 3 + i] = float(d->xquat[4 * body + i]);
  }
  const PlannerOutput& plan = live.controller->plan();
  const RobotModel& robot = live.controller->robot();
  // The page draws the plan in the true world, so the estimate's drift is taken out here.
  const Vector2d drift = (truth.q.head<3>() - robot.data()->qpos[0] * Vector3d::UnitX() -
                          robot.data()->qpos[1] * Vector3d::UnitY()).head<2>();
  float* out = telemetry;
  const auto put = [&](double value) { *out++ = float(value); };
  put(live.plant->time());
  put(live.fell_at >= 0);
  put(plan.swinging ? plan.swing : -1);
  put(plan.foothold.position.x() + drift.x());
  put(plan.foothold.position.y() + drift.y());
  put(plan.foothold.yaw);
  put(plan.dcm.x() + drift.x());
  put(plan.dcm.y() + drift.y());
  put(plan.zmp.x() + drift.x());
  put(plan.zmp.y() + drift.y());
  put(truth.foot_load[0]);
  put(truth.foot_load[1]);
  put(truth.v.head<2>().norm());
  put(live.applied.forward);
  put(live.controller->planner().stepsTaken());
  put(live.controller->solution().iterations);
  put(live.monitor->faults().size());
  for (int i = 0; i < 4; ++i) {
    const bool present = i < int(live.monitor->faults().size());
    put(present ? live.monitor->faults()[i].joint : -1);
    put(present ? live.monitor->faults()[i].strength : 1);
    put(present ? live.monitor->faults()[i].detected_at : 0);
  }
  put(live.push.x());
  put(live.push.y());
  put(robot.com().x() + drift.x());
  put(robot.com().y() + drift.y());
  put(robot.com().z());
}
}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int live_load(const char* path) {
  char error[500];
  model = mj_loadXML(path, nullptr, error, sizeof error);
  if (!model) return std::fprintf(stderr, "%s\n", error), 0;
  body_poses.resize(7 * model->nbody);
  return model->nbody;
}

EMSCRIPTEN_KEEPALIVE void live_reset(double payload, double floor_friction, int seed) {
  PlantOptions options;
  options.payload = payload;
  options.floor_friction = floor_friction;
  options.seed = unsigned(seed);
  live.plant = std::make_unique<Plant>(model, options);
  live.controller = std::make_unique<WalkingController>(model, GaitParameters{});
  live.estimator = std::make_unique<StateEstimator>(model);
  live.monitor = std::make_unique<FaultMonitor>(live.controller->robot());
  live.plant->place(WalkingController::standingPose(live.controller->robot()));
  live.estimator->initialize(live.plant->truth().q);
  live.torque.setZero(model->nu);
  live.applied = {};
  live.push.setZero();
  live.push_until = 0;
  live.speed_scale = 1;
  live.fell_at = -1;
}

EMSCRIPTEN_KEEPALIVE void live_command(double forward, double sideways, double turn, int walking) {
  live.command = {forward, sideways, turn};
  live.walking = walking;
}

EMSCRIPTEN_KEEPALIVE void live_push(double x, double y, double seconds) {
  live.push = {x, y, 0};
  live.push_until = live.plant->time() + seconds;
}

EMSCRIPTEN_KEEPALIVE void live_weaken(int joint, double strength) { live.plant->weakenMotor(joint, strength); }
EMSCRIPTEN_KEEPALIVE void live_respond(int respond) { live.respond = respond; }
EMSCRIPTEN_KEEPALIVE const char* live_joint_name(int joint) { return mj_id2name(model, mjOBJ_ACTUATOR, joint); }
EMSCRIPTEN_KEEPALIVE const char* live_body_name(int body) { return mj_id2name(model, mjOBJ_BODY, body); }
EMSCRIPTEN_KEEPALIVE const float* live_poses() { return body_poses.data(); }
EMSCRIPTEN_KEEPALIVE const float* live_telemetry() { return telemetry; }

EMSCRIPTEN_KEEPALIVE void live_step(int ticks) {
  constexpr double kAcceleration = 0.35;  // m/s^2 at which the commanded speed changes
  const auto approach = [](double& value, double target, double rate) {
    value += std::clamp(target - value, -rate * kControlPeriod, rate * kControlPeriod);
  };
  for (int tick = 0; tick < ticks; ++tick) {
    const double t = live.plant->time();
    if (live.fell_at >= 0 || live.plant->fallen()) {
      // The motors let go, so the robot folds up on the floor.
      if (live.fell_at < 0) live.fell_at = t;
      if (t - live.fell_at > kCollapseSeconds) break;
      live.torque *= 0.99;
      live.plant->push(Vector3d::Zero());
      for (int i = 0; i < 2; ++i) live.plant->step(live.torque);
      continue;
    }
    if (t >= live.push_until) live.push.setZero();
    live.plant->push(live.push);
    const SensorReading reading = live.plant->sense();
    const RobotState& state = live.estimator->update(kControlPeriod, reading);
    approach(live.speed_scale, live.respond ? supervisedSpeedScale(live.monitor->faults()) : 1, 1);
    approach(live.applied.forward, live.speed_scale * live.command.forward, kAcceleration);
    approach(live.applied.sideways, live.speed_scale * live.command.sideways, kAcceleration);
    approach(live.applied.turn, live.speed_scale * live.command.turn, 0.6);
    live.controller->setWalking(live.walking && t > 0.5);
    live.controller->setCommand(live.applied);
    const VectorXd previous_torque = live.torque;
    live.torque = live.controller->update(kControlPeriod, state);
    live.monitor->update(kControlPeriod, t, live.controller->robot(), state.v, previous_torque, reading);
    if (live.respond)
      for (const auto& fault : live.monitor->faults()) live.controller->setMotorStrength(fault.joint, fault.strength);
    for (int i = 0; i < 2; ++i) live.plant->step(live.torque);
  }
  writeTelemetry(live.plant->truth());
}
}
