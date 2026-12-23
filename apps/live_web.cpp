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
  bool learned = false;
  LoadScale scale;
  MapTracker map{0.01, 1};
  Terrain terrain;
  double weighed = 0;
  VectorXd torque;
  VelocityCommand command, applied;
  Vector3d push = Vector3d::Zero();
  double push_until = 0, speed_scale = 1;
  double fell_at = -1;     // s, negative while upright
  double stood_up_at = 0;  // s
  VectorXd lying, standing;
  int falls = 0;
  int earlier_steps = 0;  // before the last fall
  unsigned seed = 1;
  bool respond = true, walking = true, holds_box = false;
  Vector3d map_offset = Vector3d::Zero();
};

mjModel* model = nullptr;  // the robot as published, which is all the controller knows
mjModel* world = nullptr;  // what is simulated: the robot, the ground and the box
std::string robot_file;
std::vector<int> world_body;  // where each of the robot's bodies sits in the world's list
int box_geom[2] = {-1, -1};
std::vector<float> strips;
Live live;
std::vector<float> body_poses;
float telemetry[64];
constexpr double kCollapseSeconds = 1.0, kLiftSeconds = 1.2;
constexpr const char* kNetworkFile = "/whole_body.bin";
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

// Starts the robot's own software from nothing, as when its power comes on.
void switchOn() {
  live.controller = std::make_unique<WalkingController>(model, GaitParameters{});
  live.estimator = std::make_unique<StateEstimator>(model);
  live.monitor = std::make_unique<FaultMonitor>(live.controller->robot());
  live.controller->setTerrain(live.terrain);
  live.map = MapTracker(0.01, live.seed);
  live.scale = {};
  live.applied = {};
  live.speed_scale = 1;
  live.torque.setZero(model->nu);
  if (live.holds_box) {
    live.controller->holdBox();
    live.monitor->ignoreArms(live.controller->robot());
  }
  if (live.learned) {
    auto network = std::make_unique<WholeBodyNetwork>(live.controller->robot());
    network->load(kNetworkFile);
    live.controller->useNetwork(std::move(network));
  }
}

// Standing up again near the place where it fell, on level ground and in the middle of the path.
VectorXd standingAgain(const VectorXd& lying) {
  constexpr double kRoom = 0.4;  // m of level ground to each side
  VectorXd q = live.standing;
  q.head<2>() = lying.head<2>();
  if (live.terrain.level()) {
    const Eigen::Quaterniond base(lying[3], lying[4], lying[5], lying[6]);
    const Eigen::Quaterniond turned(
        Eigen::AngleAxisd(yawOf(base.toRotationMatrix()), Vector3d::UnitZ()));
    q.segment<4>(3) << turned.w(), turned.x(), turned.y(), turned.z();
  } else {
    q[0] = live.terrain.nearestFlatSpot(lying[0], kRoom, true);
    q[1] = 0;
    q[2] += live.terrain.height(q[0]);
  }
  return q;
}

// After a fall the motors let go, then the robot is set back on its feet.
void recover(double since_fall) {
  if (since_fall < kCollapseSeconds) {
    live.torque *= 0.99;
    live.plant->push(Vector3d::Zero());
    for (int i = 0; i < 2; ++i)
      live.plant->step(live.torque);
    live.lying = live.plant->truth().q;
    return;
  }
  const double share = std::min(1.0, (since_fall - kCollapseSeconds) / kLiftSeconds);
  const double eased = share * share * (3 - 2 * share);
  const VectorXd target = standingAgain(live.lying);
  VectorXd q = live.lying + eased * (target - live.lying);
  const auto turnOf = [](const VectorXd& pose) {
    return Eigen::Quaterniond(pose[3], pose[4], pose[5], pose[6]);
  };
  const Eigen::Quaterniond turn = turnOf(live.lying).slerp(eased, turnOf(target));
  q.segment<4>(3) << turn.w(), turn.x(), turn.y(), turn.z();
  for (int i = 0; i < 2; ++i)
    live.plant->carry(q);
  if (share < 1)
    return;
  live.earlier_steps += live.controller->planner().stepsTaken();
  switchOn();
  live.estimator->initialize(q);
  live.fell_at = -1;
  live.stood_up_at = live.plant->time();
  live.push_until = 0;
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
  put(live.earlier_steps + live.controller->planner().stepsTaken());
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
  put(live.falls);
}
}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int live_load(const char* path) {
  char error[500];
  model = mj_loadXML(path, nullptr, error, sizeof error);
  if (!model) {
    std::fprintf(stderr, "%s\n", error);
    return 0;
  }
  robot_file = path;
  body_poses.resize(7 * model->nbody);
  return model->nbody;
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
  live.holds_box = box > 0;
  live.learned = learned;
  live.seed = unsigned(seed);
  switchOn();
  const RobotModel& robot = live.controller->robot();
  live.plant->place(live.holds_box ? WalkingController::carryingPose(robot)
                                   : WalkingController::standingPose(robot));
  live.standing = live.plant->truth().q;
  live.estimator->initialize(live.standing);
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
    if (live.fell_at < 0 && live.plant->fallen()) {
      live.fell_at = t;
      ++live.falls;
    }
    if (live.fell_at >= 0) {
      recover(t - live.fell_at);
      continue;
    }
    const double awake = t - live.stood_up_at;
    if (t >= live.push_until)
      live.push.setZero();
    live.plant->push(live.push);
    const SensorReading reading = live.plant->sense();
    const RobotState& state = live.estimator->update(kControlPeriod, reading);
    const bool weighing = live.holds_box && awake < kBoxStanding;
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
    const VelocityCommand command =
        live.terrain.level() ? live.applied : keepToMiddle(live.applied, state, live.map_offset);
    live.controller->setWalking(live.walking && awake > 0.5 && !weighing);
    live.controller->setCommand(command);
    const VectorXd previous_torque = live.torque;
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
