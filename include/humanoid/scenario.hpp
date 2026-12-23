#pragma once
#include <functional>
#include <random>
#include <string>

#include "humanoid/fault_monitor.hpp"
#include "humanoid/learned_walker.hpp"
#include "humanoid/plant.hpp"

namespace humanoid {

struct Push {
  double start = 0, duration = 0.1;
  Vector3d force = Vector3d::Zero();
};
struct MotorFault {
  std::string joint;
  double start = 0, strength = 1;
};

struct Scenario {
  double duration = 10;
  VelocityCommand command;
  double walk_from = 0.5, walk_until = 1e9;
  std::vector<Push> pushes;
  std::vector<MotorFault> motor_faults;
  PlantOptions plant;  // its terrain is also the map the controller plans on
  const mjModel* world =
      nullptr;  // what the plant simulates, when it holds more than the robot alone
  bool holds_box = false;
  bool keeps_to_middle = false;  // steers along the middle of stairs and ramps
  bool weighs_box = true;        // false leaves the robot unaware of what it carries
  double map_error = 0.01;       // m, standard deviation of each fix on where the stairs are

  GaitParameters gait;
  WholeBodyWeights weights;
  bool use_estimator = true;  // false hands the controller the simulator's exact state
  bool respond_to_faults = true;
  const Policy* policy =
      nullptr;  // walks with this learned policy instead of the model-based controller
  const char* network = nullptr;  // file of the network that replaces the optimizer
};

struct Outcome {
  bool fell = false;
  double fell_at = 0;
  double distance = 0, mean_speed = 0;   // m, m/s after the start-up ramp
  double velocity_error = 0;             // m/s rms, estimated against true center-of-mass velocity
  double tilt_error = 0;                 // rad rms
  double drift = 0;                      // m, position estimate error at the end
  double mean_tick = 0, worst_tick = 0;  // ms of computation per control tick
  double slow_tick = 0;                  // ms, 99.9th percentile
  double estimator_time = 0, controller_time = 0, monitor_time = 0;  // ms, mean share of each tick
  int steps = 0, failed_solves = 0;
  double peak_torque_share = 0;  // of any motor's limit
  std::vector<ActuatorFault> faults;
  double weighed = 0;   // kg, the robot's own reading of its load
  double furthest = 0;  // m along x
  int stumbles = 0;     // times a swinging sole hit the front of a stair
};

struct Snapshot {
  double time;
  const Plant& plant;
  const WalkingController& controller;
  const RobotState& estimate;
  const FaultMonitor& monitor;
};

constexpr double kControlPeriod = 0.001;

// Stairs and ramps are 3 m wide, so the robot turns itself back toward the middle.
VelocityCommand keepToMiddle(const VelocityCommand& wanted, const RobotState& state,
                             const Vector3d& map_offset);

// Stands in for a camera: ten times a second it reads where the map sits in the robot's drifting
// position estimate, with a random error, and smooths those readings.
class MapTracker {
 public:
  MapTracker(double error, unsigned seed) : error_(error), random_(seed + 77) {}
  const Vector3d& update(double dt, const Vector3d& drift);

 private:
  double error_, since_fix_ = 0;
  std::mt19937 random_;
  Vector3d offset_ = Vector3d::Zero();
};

// Weighs what the robot holds from the load on its feet while it stands, and keeps that reading
// once it walks.
class LoadScale {
 public:
  // True whenever there is a new reading to hand to the controller.
  bool update(double dt, bool standing, const RobotModel& robot, const RobotState& state);
  double reading() const { return reading_; }

 private:
  double reading_ = 0, since_report_ = 0;
};

// Slows down once a motor is known to be weak, since a slower gait asks less of every joint.
double supervisedSpeedScale(const std::vector<ActuatorFault>& faults);

Outcome runScenario(const mjModel* model, const Scenario& scenario,
                    const std::function<void(const Snapshot&)>& observer = nullptr);

}  // namespace humanoid
