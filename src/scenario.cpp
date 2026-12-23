#include "humanoid/scenario.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <vector>

namespace humanoid {

double supervisedSpeedScale(const std::vector<ActuatorFault>& faults) {
  double scale = 1;
  for (const auto& fault : faults) {
    scale = std::min(scale, std::clamp(fault.strength, 0.3, 1.0));
  }
  return scale;
}

VelocityCommand keepToMiddle(const VelocityCommand& wanted, const RobotState& state,
                             const Vector3d& map_offset) {
  constexpr double kMaxTurn = 0.3;  // rad/s
  const double yaw =
      yawOf(Eigen::Quaterniond(state.q[3], state.q[4], state.q[5], state.q[6]).toRotationMatrix());
  const double sideways = state.q[1] - map_offset.y();
  return {wanted.forward, 0, std::clamp(-1.2 * yaw - 0.5 * sideways, -kMaxTurn, kMaxTurn)};
}

const Vector3d& MapTracker::update(double dt, const Vector3d& drift) {
  constexpr double kFixPeriod = 0.1;
  constexpr double kBlend = 0.3;
  since_fix_ += dt;
  if (since_fix_ >= kFixPeriod) {
    since_fix_ = 0;
    std::normal_distribution<double> normal(0, error_);
    const Vector3d fix = drift + Vector3d(normal(random_), normal(random_), normal(random_));
    offset_ += kBlend * (fix - offset_);
  }
  return offset_;
}

bool LoadScale::update(double dt, bool standing, const RobotModel& robot, const RobotState& state) {
  constexpr double kResponse = 0.5;
  constexpr double kReportPeriod = 0.02;  // s
  if (!standing) {
    return false;
  }
  const double seen =
      (state.foot_load[0] + state.foot_load[1]) / 9.81 - (robot.mass() - robot.carriedMass());
  reading_ += dt / kResponse * (std::max(seen, 0.0) - reading_);
  since_report_ += dt;
  if (since_report_ < kReportPeriod) {
    return false;
  }
  since_report_ = 0;
  return true;
}

Outcome runScenario(const mjModel* model, const Scenario& scenario,
                    const std::function<void(const Snapshot&)>& observer) {
  constexpr double kRamp = 1.5;  // s to reach the commanded speed
  constexpr double kSettled = 3.5;
  using Clock = std::chrono::steady_clock;

  Plant plant(scenario.world ? scenario.world : model, scenario.plant);
  WalkingController controller(model, scenario.gait);
  controller.qp().weights = scenario.weights;
  controller.qp().applyPostureWeights(controller.robot());
  StateEstimator estimator(model);
  FaultMonitor monitor(controller.robot());
  controller.setTerrain(scenario.plant.terrain);
  if (scenario.network) {
    auto network = std::make_unique<WholeBodyNetwork>(controller.robot());
    network->load(scenario.network);
    controller.useNetwork(std::move(network));
  }
  if (scenario.holds_box) {
    controller.holdBox();
    monitor.ignoreArms(controller.robot());
  }
  std::unique_ptr<LearnedWalker> learned;
  if (scenario.policy) {
    learned = std::make_unique<LearnedWalker>(controller.robot(), scenario.policy->reference);
  }
  if (learned) {
    plant.place(learned->startingPose());
  } else {
    plant.place(scenario.holds_box ? WalkingController::carryingPose(controller.robot())
                                   : WalkingController::standingPose(controller.robot()));
  }
  estimator.initialize(plant.truth().q);

  Outcome outcome;
  VectorXd torque = VectorXd::Zero(model->nu);
  Vector3d start = Vector3d::Zero();
  double settled_at = -1;
  double speed_scale = 1;
  double velocity_square = 0;
  double tilt_square = 0;
  int ticks = 0;
  MapTracker map(scenario.map_error, scenario.plant.seed);
  Vector3d map_offset = Vector3d::Zero();
  LoadScale scale;
  bool against_riser = false;
  std::vector<double> tick_times;
  const int substeps = static_cast<int>(std::lround(kControlPeriod / plant.timestep()));

  for (; plant.time() < scenario.duration && !plant.fallen(); ++ticks) {
    const double t = plant.time();
    for (const auto& fault : scenario.motor_faults) {
      if (t >= fault.start) {
        plant.weakenMotor(controller.robot().joint(fault.joint), fault.strength);
      }
    }
    Vector3d force = Vector3d::Zero();
    for (const auto& push : scenario.pushes) {
      if (t >= push.start && t < push.start + push.duration) {
        force += push.force;
      }
    }
    plant.push(force);

    const RobotState truth = plant.truth();
    const SensorReading reading = plant.sense();

    const auto begin = Clock::now();
    const RobotState& state =
        scenario.use_estimator ? estimator.update(kControlPeriod, reading) : truth;
    const auto estimated = Clock::now();
    if (!scenario.plant.terrain.level() && scenario.use_estimator) {
      map_offset = map.update(kControlPeriod, state.q.head<3>() - truth.q.head<3>());
      controller.setMapOffset(map_offset);
    }
    if (scenario.holds_box && scenario.weighs_box &&
        scale.update(kControlPeriod, t < scenario.walk_from, controller.robot(), state)) {
      controller.setCarriedMass(outcome.weighed = scale.reading());
    }
    const double target_scale =
        scenario.respond_to_faults ? supervisedSpeedScale(monitor.faults()) : 1;
    speed_scale += std::clamp(target_scale - speed_scale, -kControlPeriod, kControlPeriod);
    const double ramp = speed_scale * std::clamp((t - scenario.walk_from) / kRamp, 0.0, 1.0);
    controller.setWalking(t >= scenario.walk_from && t < scenario.walk_until);
    VelocityCommand command = {ramp * scenario.command.forward, ramp * scenario.command.sideways,
                               ramp * scenario.command.turn};
    if (scenario.keeps_to_middle) {
      command = keepToMiddle(command, state, map_offset);
    }
    controller.setCommand(command);
    const VectorXd previous_torque = torque;
    if (learned) {
      learned->setCommand(command);
      torque = learned->update(kControlPeriod, state, *scenario.policy);
    } else {
      torque = controller.update(kControlPeriod, state);
    }
    const auto controlled = Clock::now();
    // A load being weighed looks like a fault in every joint under it.
    if (!learned && (!scenario.holds_box || t >= scenario.walk_from)) {
      monitor.update(kControlPeriod, t, controller.robot(), state.v, previous_torque, reading);
    }
    if (scenario.respond_to_faults) {
      for (const auto& fault : monitor.faults()) {
        controller.setMotorStrength(fault.joint, fault.strength);
      }
    }
    const auto finished = Clock::now();
    const auto milliseconds = [](auto from, auto to) {
      return std::chrono::duration<double, std::milli>(to - from).count();
    };
    const double took = milliseconds(begin, finished);

    tick_times.push_back(took);
    outcome.estimator_time += milliseconds(begin, estimated);
    outcome.controller_time += milliseconds(estimated, controlled);
    outcome.monitor_time += milliseconds(controlled, finished);
    outcome.mean_tick += took;
    outcome.worst_tick = std::max(outcome.worst_tick, took);
    outcome.peak_torque_share =
        std::max(outcome.peak_torque_share,
                 torque.cwiseAbs().cwiseQuotient(controller.robot().torqueLimit()).maxCoeff());
    velocity_square += (state.v.head<3>() - truth.v.head<3>()).squaredNorm();
    const auto up = [](const RobotState& s) {
      return Vector3d(Eigen::Quaterniond(s.q[3], s.q[4], s.q[5], s.q[6]).conjugate() *
                      Vector3d::UnitZ());
    };
    tilt_square += (up(state) - up(truth)).squaredNorm();
    if (settled_at < 0 && t >= kSettled) {
      settled_at = t;
      start = truth.q.head<3>();
    }
    const bool riser = plant.hitsRiser();
    outcome.stumbles += riser && !against_riser;
    against_riser = riser;
    outcome.furthest = std::max(outcome.furthest, truth.q[0]);
    if (observer) {
      observer({t, plant, controller, state, monitor});
    }
    for (int i = 0; i < substeps; ++i) {
      plant.step(torque);
    }
  }

  const RobotState truth = plant.truth();
  outcome.fell = plant.fallen();
  outcome.fell_at = outcome.fell ? plant.time() : 0;
  outcome.distance = truth.q.head<2>().norm();
  if (settled_at >= 0 && plant.time() > settled_at) {
    outcome.mean_speed = (truth.q.head<3>() - start).head<2>().norm() / (plant.time() - settled_at);
  }
  outcome.velocity_error = std::sqrt(velocity_square / ticks);
  outcome.tilt_error = std::sqrt(tilt_square / ticks);
  for (double* total : {&outcome.mean_tick, &outcome.estimator_time, &outcome.controller_time,
                        &outcome.monitor_time}) {
    *total /= ticks;
  }
  std::sort(tick_times.begin(), tick_times.end());
  outcome.slow_tick = tick_times[size_t(0.999 * (tick_times.size() - 1))];
  outcome.steps = learned ? learned->stepsTaken() : controller.planner().stepsTaken();
  outcome.failed_solves = controller.failedSolves();
  outcome.faults = monitor.faults();
  return outcome;
}

}  // namespace humanoid
