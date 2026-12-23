// The same controller, estimator and physics as every study, exported for the web page.
#include <emscripten.h>

#include <memory>

#include "humanoid/scenario.hpp"

using namespace humanoid;

namespace {

enum Ground { kFlat, kStairs, kRamps };

struct Live {
  std::unique_ptr<Plant> plant;
  std::unique_ptr<WalkingController> controller;
  std::unique_ptr<StateEstimator> estimator;
  std::unique_ptr<FaultMonitor> monitor;
  std::unique_ptr<LearnedWalker> learned;
  LoadScale scale;
  MapTracker map{0.01, 1};
  Terrain terrain;
  double weighed = 0;
  VectorXd torque;
  VelocityCommand command, applied;
  Vector3d push = Vector3d::Zero();
  double push_until = 0, speed_scale = 1;
  double fell_at = -1;  // s, negative while upright
  bool respond = true, walking = true, holds_box = false;
  Vector3d map_offset = Vector3d::Zero();
};

mjModel* model = nullptr;  // the robot as published, which is all the controller knows
mjModel* world = nullptr;  // what is simulated: the robot, the ground and the box
std::string robot_file;
Policy policy;
std::vector<int> world_body;  // where each of the robot's bodies sits in the world's list
int box_geom[2] = {-1, -1};
std::vector<float> strips;
Live live;
std::vector<float> body_poses;
float telemetry[64];
constexpr double kCollapseSeconds = 2;
constexpr double kBoxStanding = 1.5;  // s to weigh the box before walking

Terrain courseOf(int ground) {
  constexpr int kRepeats = 5;
  constexpr double kRise = 0.17, kTread = 0.29, kSlope = 0.21, kFlatBetween = 1.6;
  Terrain course;
  double at = 2.2;
  for (int i = 0; ground != kFlat && i < kRepeats; ++i) {
    course.then(ground == kStairs ? Terrain::stairs(at, kRise, kTread, 5, 1.2)
                                  : Terrain::ramp(at, kSlope, 2.6, 1.2));
    at = course.end() + kFlatBetween;
  }
  return course;
}

// On stairs and ramps the robot has to stay on a path 3 m wide, so it steers itself back to the
// middle.
VelocityCommand steer(const VelocityCommand& wanted, const RobotState& state) {
  if (live.terrain.level())
    return wanted;
  const double yaw = std::atan2(2 * (state.q[3] * state.q[6] + state.q[4] * state.q[5]),
                                1 - 2 * (state.q[5] * state.q[5] + state.q[6] * state.q[6]));
  const double sideways = state.q[1] - live.map_offset.y();
  return {wanted.forward, 0, std::clamp(-1.2 * yaw - 0.5 * sideways, -0.3, 0.3)};
}

void writeTelemetry(const RobotState& truth) {
  const mjData* data = live.plant->data();
  for (int body = 0; body < model->nbody; ++body) {
    const int at = world_body[body];
    for (int i = 0; i < 3; ++i)
      body_poses[7 * body + i] = float(data->xpos[3 * at + i]);
    for (int i = 0; i < 4; ++i)
      body_poses[7 * body + 3 + i] = float(data->xquat[4 * at + i]);
  }
  const PlannerOutput& plan = live.controller->plan();
  const RobotModel& robot = live.controller->robot();
  // The page draws the plan in the true world, so the estimate's drift is taken out here.
  const Vector2d drift = (truth.q.head<3>() - robot.data()->qpos[0] * Vector3d::UnitX() -
                          robot.data()->qpos[1] * Vector3d::UnitY())
                             .head<2>();
  float* out = telemetry;
  const auto put = [&](double value) { *out++ = float(value); };
  put(live.plant->time());
  put(live.fell_at >= 0);
  constexpr double kInTheAir = 40;  // N, below which a foot counts as swinging
  const int airborne = truth.foot_load[0] < kInTheAir ? 0 : truth.foot_load[1] < kInTheAir ? 1 : -1;
  put(live.learned ? airborne : plan.swinging ? plan.swing : -1);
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
  put(live.learned ? live.learned->stepsTaken() : live.controller->planner().stepsTaken());
  put(live.learned ? 0 : live.controller->solution().iterations);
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
  put(plan.foothold.position.z() + truth.q[2] - robot.data()->qpos[2]);
  put(live.terrain.height(truth.q[0]));
  put(live.weighed);
  put(box_geom[0] >= 0);
  for (int axis = 0; axis < 3; ++axis)
    put(box_geom[0] < 0 ? 0
                        : 0.5 * (data->geom_xpos[3 * box_geom[0] + axis] +
                                 data->geom_xpos[3 * box_geom[1] + axis]));
  for (int i = 0; i < 4; ++i)
    put(box_geom[0] < 0 ? 0 : data->xquat[4 * world->geom_bodyid[box_geom[0]] + i]);
}
}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int live_load(const char* path) {
  char error[500];
  model = mj_loadXML(path, nullptr, error, sizeof error);
  if (!model)
    return std::fprintf(stderr, "%s\n", error);
  0;
  robot_file = path;
  body_poses.resize(7 * model->nbody);
  return model->nbody;
}

EMSCRIPTEN_KEEPALIVE int live_load_policy(const char* path) {
  try {
    policy = Policy::load(path);
    return 1;
  } catch (const std::exception& error) {
    return std::fprintf(stderr, "%s\n", error.what()), 0;
  }
}

EMSCRIPTEN_KEEPALIVE const float* live_strips() {
  return strips.data();
}
EMSCRIPTEN_KEEPALIVE int live_strip_count() {
  return int(strips.size() / 4);
}

EMSCRIPTEN_KEEPALIVE void live_reset(double payload, double floor_friction, int seed, int ground,
                                     double box, int learned) {
  live = {};
  live.terrain = courseOf(ground);
  strips.clear();
  for (const auto& strip : live.terrain.strips())
    for (const double value : {strip.from, strip.to, strip.height, strip.slope})
      strips.push_back(float(value));
  char error[500];
  if (world)
    mj_deleteModel(world);
  world = loadWorld(robot_file.c_str(), live.terrain, {box}, error, sizeof error);
  if (!world) {
    std::fprintf(stderr, "%s\n", error);
    return;
  }
  world_body.resize(model->nbody);
  for (int body = 0; body < model->nbody; ++body) {
    const char* name = mj_id2name(model, mjOBJ_BODY, body);
    world_body[body] = name ? mj_name2id(world, mjOBJ_BODY, name) : 0;
  }
  box_geom[0] = mj_name2id(world, mjOBJ_GEOM, "box_left");
  box_geom[1] = mj_name2id(world, mjOBJ_GEOM, "box_right");
  PlantOptions options;
  options.terrain = live.terrain;
  options.payload = payload;
  options.floor_friction = floor_friction;
  options.seed = unsigned(seed);
  live.plant = std::make_unique<Plant>(world, options);
  live.controller = std::make_unique<WalkingController>(model, GaitParameters{});
  live.estimator = std::make_unique<StateEstimator>(model);
  live.monitor = std::make_unique<FaultMonitor>(live.controller->robot());
  live.controller->setTerrain(live.terrain);
  live.map = MapTracker(0.01, unsigned(seed));
  live.holds_box = box > 0;
  if (live.holds_box) {
    live.controller->holdBox();
    live.monitor->ignoreArms(live.controller->robot());
  }
  if (learned)
    live.learned = std::make_unique<LearnedWalker>(live.controller->robot(), policy.reference);
  live.plant->place(live.learned     ? live.learned->startingPose()
                    : live.holds_box ? WalkingController::carryingPose(live.controller->robot())
                                     : WalkingController::standingPose(live.controller->robot()));
  live.estimator->initialize(live.plant->truth().q);
  live.torque.setZero(model->nu);
}

EMSCRIPTEN_KEEPALIVE void live_command(double forward, double sideways, double turn, int walking) {
  live.command = {forward, sideways, turn};
  live.walking = walking;
}

EMSCRIPTEN_KEEPALIVE void live_push(double x, double y, double seconds) {
  live.push = {x, y, 0};
  live.push_until = live.plant->time() + seconds;
}

EMSCRIPTEN_KEEPALIVE void live_weaken(int joint, double strength) {
  live.plant->weakenMotor(joint, strength);
}
EMSCRIPTEN_KEEPALIVE void live_respond(int respond) {
  live.respond = respond;
}
EMSCRIPTEN_KEEPALIVE const char* live_joint_name(int joint) {
  return mj_id2name(model, mjOBJ_ACTUATOR, joint);
}
EMSCRIPTEN_KEEPALIVE const char* live_body_name(int body) {
  return mj_id2name(model, mjOBJ_BODY, body);
}
EMSCRIPTEN_KEEPALIVE const float* live_poses() {
  return body_poses.data();
}
EMSCRIPTEN_KEEPALIVE const float* live_telemetry() {
  return telemetry;
}

EMSCRIPTEN_KEEPALIVE void live_step(int ticks) {
  constexpr double kAcceleration = 0.35;  // m/s^2 at which the commanded speed changes
  const auto approach = [](double& value, double target, double rate) {
    value += std::clamp(target - value, -rate * kControlPeriod, rate * kControlPeriod);
  };
  for (int tick = 0; tick < ticks; ++tick) {
    const double t = live.plant->time();
    if (live.fell_at >= 0 || live.plant->fallen()) {
      // The motors let go, so the robot folds up on the floor.
      if (live.fell_at < 0)
        live.fell_at = t;
      if (t - live.fell_at > kCollapseSeconds)
        break;
      live.torque *= 0.99;
      live.plant->push(Vector3d::Zero());
      for (int i = 0; i < 2; ++i)
        live.plant->step(live.torque);
      continue;
    }
    if (t >= live.push_until)
      live.push.setZero();
    live.plant->push(live.push);
    const SensorReading reading = live.plant->sense();
    const RobotState& state = live.estimator->update(kControlPeriod, reading);
    const bool weighing = live.holds_box && t < kBoxStanding;
    if (!live.terrain.level())
      live.controller->setMapOffset(
          live.map_offset =
              live.map.update(kControlPeriod, state.q.head<3>() - live.plant->truth().q.head<3>()));
    if (live.scale.update(kControlPeriod, weighing, live.controller->robot(), state))
      live.controller->setCarriedMass(live.weighed = live.scale.reading());
    approach(live.speed_scale, live.respond ? supervisedSpeedScale(live.monitor->faults()) : 1, 1);
    approach(live.applied.forward, live.speed_scale * live.command.forward, kAcceleration);
    approach(live.applied.sideways, live.speed_scale * live.command.sideways, kAcceleration);
    approach(live.applied.turn, live.speed_scale * live.command.turn, 0.6);
    const VelocityCommand command = steer(live.applied, state);
    live.controller->setWalking(live.walking && t > 0.5 && !weighing);
    live.controller->setCommand(command);
    const VectorXd previous_torque = live.torque;
    if (live.learned) {
      live.learned->setCommand(command);
      live.torque = live.learned->update(kControlPeriod, state, policy);
      for (int i = 0; i < 2; ++i)
        live.plant->step(live.torque);
      continue;
    }
    live.torque = live.controller->update(kControlPeriod, state);
    if (!weighing)
      live.monitor->update(kControlPeriod, t, live.controller->robot(), state.v, previous_torque,
                           reading);
    if (live.respond)
      for (const auto& fault : live.monitor->faults())
        live.controller->setMotorStrength(fault.joint, fault.strength);
    for (int i = 0; i < 2; ++i)
      live.plant->step(live.torque);
  }
  writeTelemetry(live.plant->truth());
}
}
