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
  if (!model) std::fprintf(stderr, "%s\n", error), std::exit(1);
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
  constexpr double h = 1e-6;
  robot.update(integrate(model, q, v, -h), v);
  const SoleState before = robot.sole(kLeft);
  const Vector3d com_before = robot.com();
  robot.update(integrate(model, q, v, h), v);
  const SoleState after = robot.sole(kLeft);
  const Vector3d com_after = robot.com();
  robot.update(q, v);
  const SoleState& sole = robot.sole(kLeft);
  check(((after.position - before.position) / (2 * h) - sole.velocity).norm() < 1e-6, "sole velocity equals its position's rate",
        ((after.position - before.position) / (2 * h) - sole.velocity).norm());
  check(((com_after - com_before) / (2 * h) - robot.comVelocity()).norm() < 1e-6, "center of mass velocity equals its position's rate",
        ((com_after - com_before) / (2 * h) - robot.comVelocity()).norm());
  const Vector3d bias = (after.velocity - before.velocity) / (2 * h);
  check((bias - sole.bias.head<3>()).norm() < 1e-4, "sole bias acceleration matches finite differences",
        (bias - sole.bias.head<3>()).norm());
}

// The solver's torques, put into MuJoCo with its contact forces, must reproduce the solver's accelerations.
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
  for (Side side : {kLeft, kRight}) force += robot.sole(side).jacobian.transpose() * solution.sole_wrench[side];
  const VectorXd acceleration = robot.massMatrix().ldlt().solve(force);
  const double error = (acceleration - solution.acceleration).norm() / acceleration.norm();
  check(solution.ok && error < 1e-6, "solver's torques and forces give the solver's accelerations", error);
  double worst_friction = 0;
  for (Side side : {kLeft, kRight}) {
    const Vector3d local = robot.sole(side).rotation.transpose() * solution.sole_wrench[side].head<3>();
    worst_friction = std::max(worst_friction, local.head<2>().norm() / local.z());
  }
  check(worst_friction <= 0.6 + 1e-6, "contact forces stay inside the friction cone", worst_friction);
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
    if (now.time > 3) worst = std::max(worst, std::abs(now.controller.solution().torque[knee]) / model->actuator_ctrlrange[2 * knee + 1]);
  });
  check(worst <= 0.45, "solver plans within a weak knee's remaining torque", worst);
}

void projectionLandsOnTheFoot() {
  const std::vector<FootPose> foot = {{{1, 2, 0}, 0.3}};
  const Vector2d inside = projectOntoFeet({1.01, 2.01}, foot, 0);
  const Vector2d outside = projectOntoFeet({3, 2}, foot, 0);
  const Vector2d local = Eigen::Rotation2Dd(-0.3) * (outside - Vector2d(1, 2));
  check((inside - Vector2d(1.01, 2.01)).norm() < 1e-12, "a point on the sole is left alone", (inside - Vector2d(1.01, 2.01)).norm());
  check(std::abs(local.x() - 0.1) < 1e-9 && std::abs(local.y()) <= 0.0425 + 1e-9, "a point off the sole moves to its edge", local.x());
}

void walksOnItsOwnSensors(const mjModel* model) {
  Scenario s;
  s.duration = 12;
  s.command.forward = 0.6;
  const Outcome o = runScenario(model, s);
  check(!o.fell && std::abs(o.mean_speed - 0.6) < 0.1, "walks at the commanded 0.6 m/s", o.mean_speed);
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
  const bool found = o.faults.size() == 1 && o.faults[0].joint == mj_name2id(model, mjOBJ_ACTUATOR, "r_knee_fe");
  check(found && !o.fell, "names the weak knee and keeps walking", double(o.faults.size()));
  check(found && std::abs(o.faults[0].strength - 0.4) < 0.08, "sizes the lost strength", found ? o.faults[0].strength : -1);
}

void sameSeedSameWalk(const mjModel* model) {
  Scenario s;
  s.duration = 5;
  s.pushes = {{3, 0.1, {0, 200, 0}}};
  const double first = runScenario(model, s).distance, second = runScenario(model, s).distance;
  check(first == second, "the same seed gives the same walk", first - second);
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
  mj_deleteModel(model);
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}
