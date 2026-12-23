// Checks each part against something it did not compute itself.
#include <cstdio>
#include <cstdlib>

#include "humanoid/scenario.hpp"

using namespace humanoid;

namespace {
int failures = 0;

void check(bool passed, const char* what, double value) {
  std::printf("%s  %s (%.4g)\n", passed ? "pass" : "FAIL", what, value);
  failures += !passed;
}

mjModel* loadModel() {
  char error[500];
  mjModel* model = mj_loadXML("model/apollo.xml", nullptr, error, sizeof error);
  if (!model) {
    std::fprintf(stderr, "%s\n", error);
    std::exit(1);
  }
  return model;
}

VectorXd randomConfiguration(const RobotModel& robot, VectorXd* v, unsigned seed) {
  std::srand(seed);
  VectorXd q = WalkingController::standingPose(robot);
  q.tail(robot.nu()) += 0.15 * VectorXd::Random(robot.nu());
  q.segment<4>(3) = (Eigen::Vector4d() << 1, 0.1, -0.08, 0.2).finished().normalized();
  *v = 0.5 * VectorXd::Random(robot.nv());
  return q;
}

VectorXd integrate(const mjModel* model, VectorXd q, const VectorXd& v, double dt) {
  mj_integratePos(model, q.data(), v.data(), dt);
  return q;
}

void soleJacobiansMatchFiniteDifferences(const mjModel* model) {
  RobotModel robot(model);
  VectorXd v;
  const VectorXd q = randomConfiguration(robot, &v, 3);
  constexpr double step = 1e-6;
  robot.update(integrate(model, q, v, -step), v);
  const SoleState before = robot.sole(kLeft);
  const Vector3d com_before = robot.com();
  robot.update(integrate(model, q, v, step), v);
  const SoleState after = robot.sole(kLeft);
  const Vector3d com_after = robot.com();
  robot.update(q, v);
  const SoleState& sole = robot.sole(kLeft);
  check(((after.position - before.position) / (2 * step) - sole.velocity).norm() < 1e-6,
        "sole velocity equals its position's rate",
        ((after.position - before.position) / (2 * step) - sole.velocity).norm());
  check(((com_after - com_before) / (2 * step) - robot.comVelocity()).norm() < 1e-6,
        "center of mass velocity equals its position's rate",
        ((com_after - com_before) / (2 * step) - robot.comVelocity()).norm());
  const Vector3d bias = (after.velocity - before.velocity) / (2 * step);
  check((bias - sole.bias.head<3>()).norm() < 1e-4,
        "sole bias acceleration matches finite differences", (bias - sole.bias.head<3>()).norm());
}

// The solver's torques, put into MuJoCo with its contact forces, must reproduce the solver's
// accelerations.
void solutionObeysTheEquationsOfMotion(const mjModel* model) {
  RobotModel robot(model);
  VectorXd v;
  const VectorXd q = randomConfiguration(robot, &v, 5);
  robot.update(q, v);
  WholeBodyQp qp(robot);
  WholeBodyTask task;
  task.com_acceleration = {0.4, -0.3, 0.2};
  task.joint_acceleration = VectorXd::Zero(robot.nu());
  task.torque_limit = robot.torqueLimit();
  const WholeBodySolution& solution = qp.solve(robot, v.tail(robot.nu()), q.tail(robot.nu()), task);
  VectorXd force = robot.bias() * -1;
  force.tail(robot.nu()) += solution.torque;
  for (Side side : {kLeft, kRight}) {
    force += robot.sole(side).jacobian.transpose() * solution.sole_wrench[side];
  }
  const VectorXd acceleration = robot.massMatrix().ldlt().solve(force);
  const double error = (acceleration - solution.acceleration).norm() / acceleration.norm();
  check(solution.ok && error < 1e-6, "solver's torques and forces give the solver's accelerations",
        error);
  double worst_friction = 0;
  for (Side side : {kLeft, kRight}) {
    const Vector3d local =
        robot.sole(side).rotation.transpose() * solution.sole_wrench[side].head<3>();
    worst_friction = std::max(worst_friction, local.head<2>().norm() / local.z());
  }
  check(worst_friction <= 0.6 + 1e-6, "contact forces stay inside the friction cone",
        worst_friction);
}

void weakMotorsAreNeverOverdriven(const mjModel* model) {
  WalkingController controller(model, {});
  const int knee = controller.robot().joint("l_knee_fe");
  controller.setMotorStrength(knee, 0.4);
  Scenario s;
  double worst = 0;
  s.duration = 6;
  s.command.forward = 0.6;
  s.motor_faults = {{"l_knee_fe", 0, 0.4}};
  runScenario(model, s, [&](const Snapshot& now) {
    if (now.time > 3) {
      worst = std::max(worst, std::abs(now.controller.solution().torque[knee]) /
                                  model->actuator_ctrlrange[2 * knee + 1]);
    }
  });
  check(worst <= 0.45, "solver plans within a weak knee's remaining torque", worst);
}

void projectionLandsOnTheFoot() {
  const std::vector<FootPose> foot = {{{1, 2, 0}, 0.3}};
  const Vector2d inside = projectOntoFeet({1.01, 2.01}, foot, 0);
  const Vector2d outside = projectOntoFeet({3, 2}, foot, 0);
  const Vector2d local = Eigen::Rotation2Dd(-0.3) * (outside - Vector2d(1, 2));
  check((inside - Vector2d(1.01, 2.01)).norm() < 1e-12, "a point on the sole is left alone",
        (inside - Vector2d(1.01, 2.01)).norm());
  check(std::abs(local.x() - 0.1) < 1e-9 && std::abs(local.y()) <= 0.0425 + 1e-9,
        "a point off the sole moves to its edge", local.x());
}

void walksOnItsOwnSensors(const mjModel* model) {
  Scenario s;
  s.duration = 12;
  s.command.forward = 0.6;
  const Outcome o = runScenario(model, s);
  check(!o.fell && std::abs(o.mean_speed - 0.6) < 0.1, "walks at the commanded 0.6 m/s",
        o.mean_speed);
  check(o.velocity_error < 0.05, "estimates its velocity within 0.05 m/s rms", o.velocity_error);
  check(o.failed_solves == 0, "solver never fails", o.failed_solves);
  check(o.faults.empty(), "raises no false alarm on a healthy robot", double(o.faults.size()));
}

void findsAndSizesAWeakKnee(const mjModel* model) {
  Scenario s;
  s.duration = 12;
  s.command.forward = 0.6;
  s.motor_faults = {{"r_knee_fe", 5, 0.4}};
  const Outcome o = runScenario(model, s);
  const bool found =
      o.faults.size() == 1 && o.faults[0].joint == mj_name2id(model, mjOBJ_ACTUATOR, "r_knee_fe");
  check(found && !o.fell, "names the weak knee and keeps walking", double(o.faults.size()));
  check(found && std::abs(o.faults[0].strength - 0.4) < 0.08, "sizes the lost strength",
        found ? o.faults[0].strength : -1);
}

void sameSeedSameWalk(const mjModel* model) {
  Scenario s;
  s.duration = 5;
  s.pushes = {{3, 0.1, {0, 200, 0}}};
  const double first = runScenario(model, s).distance;
  const double second = runScenario(model, s).distance;
  check(first == second, "the same seed gives the same walk", first - second);
}

void footholdsKeepOffStairEdges() {
  const Terrain stairs = Terrain::stairs(1, 0.17, 0.29, 5, 1.2);
  constexpr double kReach = 0.11;
  double worst = 0;
  for (double x = 0; x < stairs.end() + 1; x += 0.013) {
    const double spot = stairs.nearestFlatSpot(x, kReach);
    worst = std::max({worst, std::abs(stairs.height(spot - kReach + 1e-6) - stairs.height(spot)),
                      std::abs(stairs.height(spot + kReach - 1e-6) - stairs.height(spot))});
  }
  check(worst == 0, "every chosen foothold rests on one stair", worst);
}

// Rays cast onto the compiled world must land where the controller's map says the ground is.
void mapMatchesTheWorld() {
  char error[500];
  Terrain course = Terrain::stairs(1, 0.17, 0.29, 5, 1.2);
  course.then(Terrain::ramp(course.end() + 1, 0.2, 2, 1));
  mjModel* world = loadWorld("model/apollo.xml", course, {}, error, sizeof error);
  mjData* data = mj_makeData(world);
  mj_forward(world, data);
  double worst = 0;
  for (double x = 0.813; x < course.end() + 0.5; x += 0.107) {
    const double from[3] = {x, 0.9, 5};
    const double down[3] = {0, 0, -1};
    const mjtByte groups[mjNGROUP] = {1, 1, 0, 0, 0, 0};  // the floor and the strips, not the robot
    int geom = -1;
    const double distance = mj_ray(world, data, from, down, groups, 1, -1, &geom);
    worst = std::max(worst, std::abs(5 - distance - course.height(x)));
  }
  check(worst < 1e-6, "the map of the ground matches the simulated ground", worst);
  mj_deleteData(data);
  mj_deleteModel(world);
}

void climbsWithAWeighedBox(const mjModel* model) {
  char error[500];
  Scenario s;
  s.command.forward = 0.5;
  s.walk_from = 1.5;
  s.duration = 15;
  s.holds_box = true;
  s.plant.terrain = Terrain::stairs(1.2, 0.17, 0.29, 5, 1.2);
  mjModel* world = loadWorld("model/apollo.xml", s.plant.terrain, {10}, error, sizeof error);
  s.world = world;
  const Outcome o = runScenario(model, s);
  check(!o.fell && o.furthest > s.plant.terrain.end(), "carries a 10 kg box over a 17 cm staircase",
        o.furthest);
  check(std::abs(o.weighed - 10) < 0.5, "weighs the box through its feet within half a kilogram",
        o.weighed);
  mj_deleteModel(world);
}

void networkGradientMatchesFiniteDifferences() {
  std::mt19937 random(2);
  Network network({5, 8, 6, 3}, 1, random);
  const MatrixXf input = MatrixXf::Random(5, 4);
  const MatrixXf pull = MatrixXf::Random(3, 4);
  Network::Trace trace;
  network.evaluate(input, trace);
  auto gradient = network.zeros();
  network.backpropagate(trace, pull, gradient);
  float worst = 0;
  constexpr float h = 2e-3f;
  for (size_t layer = 0; layer < gradient.size(); ++layer) {
    for (int i = 0; i < gradient[layer].weight.size(); i += 3) {
      float& weight = network.layers()[layer].weight.data()[i];
      const float saved = weight;
      weight = saved + h;
      const float up = network.evaluate(input).cwiseProduct(pull).sum();
      weight = saved - h;
      const float down = network.evaluate(input).cwiseProduct(pull).sum();
      weight = saved;
      worst = std::max(worst, std::abs((up - down) / (2 * h) - gradient[layer].weight.data()[i]));
    }
  }
  check(worst < 5e-3f, "the network's gradient matches finite differences", worst);
}

void learnedPolicyWalksOnTheSamePlant(const mjModel* model) {
  const Policy policy = Policy::load("policy/walk.bin");
  Scenario s;
  s.policy = &policy;
  s.command.forward = 0.5;
  s.duration = 12;
  s.pushes = {{6, 0.1, {0, 150, 0}}};
  const Outcome o = runScenario(model, s);
  check(!o.fell && std::abs(o.mean_speed - 0.5) < 0.1,
        "the learned policy walks at 0.5 m/s through a shove", o.mean_speed);
}

void taughtNetworkClimbsStairs(const mjModel* model) {
  const Terrain terrain = Terrain::stairs(2.2, 0.17, 0.29, 5, 1.2);
  char error[500];
  mjModel* world = loadWorld("model/apollo.xml", terrain, {0}, error, sizeof error);
  Scenario s;
  s.world = world;
  s.plant.terrain = terrain;
  s.network = "policy/whole_body.bin";
  s.keeps_to_middle = true;
  s.command.forward = 0.5;
  s.duration = 18;
  const Outcome o = runScenario(model, s);
  check(!o.fell && o.furthest > terrain.end(), "the taught network climbs over a staircase",
        o.furthest);
  mj_deleteModel(world);
}
}  // namespace

int main() {
  mjModel* model = loadModel();
  soleJacobiansMatchFiniteDifferences(model);
  solutionObeysTheEquationsOfMotion(model);
  projectionLandsOnTheFoot();
  weakMotorsAreNeverOverdriven(model);
  walksOnItsOwnSensors(model);
  findsAndSizesAWeakKnee(model);
  sameSeedSameWalk(model);
  footholdsKeepOffStairEdges();
  mapMatchesTheWorld();
  climbsWithAWeighedBox(model);
  networkGradientMatchesFiniteDifferences();
  learnedPolicyWalksOnTheSamePlant(model);
  taughtNetworkClimbsStairs(model);
  mj_deleteModel(model);
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}
