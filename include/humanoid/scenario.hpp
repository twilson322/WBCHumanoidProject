#pragma once
#include <functional>
#include <string>

#include "humanoid/fault_monitor.hpp"
#include "humanoid/plant.hpp"

namespace humanoid {

struct Push { double start = 0, duration = 0.1; Vector3d force = Vector3d::Zero(); };
struct MotorFault { std::string joint; double start = 0, strength = 1; };

struct Scenario {
  double duration = 10;
  VelocityCommand command;
  double walk_from = 0.5, walk_until = 1e9;
  std::vector<Push> pushes;
  std::vector<MotorFault> motor_faults;
  PlantOptions plant;
  GaitParameters gait;
  WholeBodyWeights weights;
  bool use_estimator = true;    // false hands the controller the simulator's exact state
  bool respond_to_faults = true;
};

struct Outcome {
  bool fell = false;
  double fell_at = 0;
  double distance = 0, mean_speed = 0;  // m, m/s after the start-up ramp
  double velocity_error = 0;            // m/s rms, estimated against true center-of-mass velocity
  double tilt_error = 0;                // rad rms
  double drift = 0;                     // m, position estimate error at the end
  double mean_tick = 0, worst_tick = 0;  // ms of computation per control tick
  double slow_tick = 0;                  // ms, 99.9th percentile
  double estimator_time = 0, controller_time = 0, monitor_time = 0;  // ms, mean share of each tick
  int steps = 0, failed_solves = 0;
  double peak_torque_share = 0;         // of any motor's limit
  std::vector<ActuatorFault> faults;
};

struct Snapshot {
  double time;
  const Plant& plant;
  const WalkingController& controller;
  const RobotState& estimate;
  const FaultMonitor& monitor;
};

constexpr double kControlPeriod = 0.001;

// Slows down once a motor is known to be weak, since a slower gait asks less of every joint.
double supervisedSpeedScale(const std::vector<ActuatorFault>& faults);

Outcome runScenario(const mjModel* model, const Scenario& scenario,
                    const std::function<void(const Snapshot&)>& observer = nullptr);

}  // namespace humanoid
