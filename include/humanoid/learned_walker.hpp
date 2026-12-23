#pragma once
#include <memory>
#include <string>

#include "humanoid/controller.hpp"
#include "humanoid/network.hpp"

namespace humanoid {

// One walking cycle at several speeds, recorded from the model-based controller. The learned policy
// starts from it.
struct GaitReference {
  static constexpr int kBins = 64;
  struct Pose {
    VectorXd joints, joint_rates,
        targets;        // targets already hold the torque the teacher used, as a position offset
    double height = 0;  // m, pelvis
    std::array<double, 2> load = {0, 0};  // N on each foot
  };
  double period = 1.14;                   // s for two steps
  std::vector<double> speeds;             // m/s
  std::vector<std::vector<Pose>> cycles;  // [speed][bin]

  Pose at(double speed, double phase) const;
  static GaitReference record(const mjModel* model);
};

struct Policy {
  GaitReference reference;
  Network network;
  VectorXf mean, deviation;  // of each observation in training

  void save(const std::string& file) const;
  static Policy load(const std::string& file);
};

// Runs a policy 50 times a second. It corrects the reference gait's joint targets, and joint loops
// track them.
class LearnedWalker {
 public:
  static constexpr double kPolicyPeriod = 0.02;
  static constexpr int kDriven = 15;            // legs and waist. The arms follow the reference.
  static constexpr int kActions = kDriven + 1;  // the last one speeds the gait up or slows it down
  static constexpr int kObservations = 3 + 3 + 3 + 3 + 2 + 3 * kDriven + 1;

  LearnedWalker(const RobotModel& robot, const GaitReference& reference);

  void reset(double phase, const VelocityCommand& command);
  void setCommand(const VelocityCommand& command) {
    command_ = command;
    wanted_turn_ = command.turn;
  }
  VectorXf observe(const RobotState& state) const;
  void act(const VectorXf& action);
  // Calls the policy whenever its period has passed.
  VectorXd update(double dt, const RobotState& state, const Policy& policy);
  VectorXd torque(const VectorXd& joints, const VectorXd& joint_rates) const;

  VectorXd startingPose() const;
  double phase() const { return phase_; }
  int stepsTaken() const { return int(2 * cycles_); }
  const GaitReference::Pose& referencePose() const { return pose_; }
  const std::vector<int>& driven() const { return driven_; }
  static VectorXd stiffness(const RobotModel& robot);
  static VectorXd damping(const RobotModel& robot);

 private:
  const GaitReference* reference_;
  std::vector<int> driven_;
  VectorXd kp_, kd_, limit_, targets_;
  GaitReference::Pose pose_;
  VectorXf action_;
  VelocityCommand command_;
  double phase_ = 0, since_policy_ = 0, cycles_ = 0, wanted_turn_ = 0, heading_ = 0;
  bool heading_known_ = false;
};

}  // namespace humanoid
