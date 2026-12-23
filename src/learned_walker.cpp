#include "humanoid/learned_walker.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "humanoid/scenario.hpp"

namespace humanoid {
namespace {
constexpr double kActionScale = 0.25;  // rad per unit of action
constexpr double kPhaseScale = 0.25;   // share of the gait's rate per unit of action
constexpr double kMaxPhaseChange = 0.6;
constexpr float kMaxAction = 6;
constexpr double kMaxTurn = 0.25;  // rad/s, as in training

GaitReference::Pose blend(const GaitReference::Pose& a, const GaitReference::Pose& b,
                          double share) {
  GaitReference::Pose out;
  out.joints = a.joints + share * (b.joints - a.joints);
  out.joint_rates = a.joint_rates + share * (b.joint_rates - a.joint_rates);
  out.targets = a.targets + share * (b.targets - a.targets);
  out.height = a.height + share * (b.height - a.height);
  for (int side = 0; side < 2; ++side) {
    out.load[side] = a.load[side] + share * (b.load[side] - a.load[side]);
  }
  return out;
}

bool contains(const std::string& name, const char* part) {
  return name.find(part) != std::string::npos;
}

// Applies one number to each joint by the part of the body it moves.
VectorXd perJoint(const RobotModel& robot, double hip_knee, double ankle, double waist, double arm,
                  double hand) {
  VectorXd out(robot.nu());
  for (int i = 0; i < robot.nu(); ++i) {
    const std::string name = mj_id2name(robot.mj(), mjOBJ_ACTUATOR, i);
    out[i] = contains(name, "hip") || contains(name, "knee")     ? hip_knee
             : contains(name, "ankle")                           ? ankle
             : contains(name, "torso")                           ? waist
             : contains(name, "wrist") || contains(name, "neck") ? hand
                                                                 : arm;
  }
  return out;
}
}  // namespace

GaitReference::Pose GaitReference::at(double speed, double phase) const {
  const double bin = (phase - std::floor(phase)) * kBins;
  const int first = int(bin) % kBins;
  const int second = (first + 1) % kBins;
  const auto inCycle = [&](int i) {
    return blend(cycles[i][first], cycles[i][second], bin - std::floor(bin));
  };
  const auto above = std::upper_bound(speeds.begin(), speeds.end(), speed);
  if (above == speeds.begin()) {
    return inCycle(0);
  }
  if (above == speeds.end()) {
    return inCycle(int(speeds.size()) - 1);
  }
  const int high = int(above - speeds.begin());
  return blend(inCycle(high - 1), inCycle(high),
               (speed - speeds[high - 1]) / (speeds[high] - speeds[high - 1]));
}

namespace {
using Pose = GaitReference::Pose;

// Averages the steps the model-based controller takes at one speed into a single cycle.
class CycleRecorder {
 public:
  CycleRecorder(const RobotModel& robot)
      : joint_count_(robot.nu()),
        stiffness_(LearnedWalker::stiffness(robot)),
        damping_(LearnedWalker::damping(robot)),
        sum_(GaitReference::kBins) {
    for (Pose& pose : sum_) {
      pose.joints = pose.joint_rates = pose.targets = VectorXd::Zero(joint_count_);
    }
  }

  void watch(const Snapshot& now) {
    constexpr double kSettled = 6;  // s
    if (leftFootLands(now.controller) && now.time > kSettled) {
      if (!samples_.empty()) {
        addCycle();
      }
      samples_.clear();
    } else if (samples_.empty()) {
      return;
    }
    samples_.push_back(poseOf(now.plant));
  }

  int cycles() const { return cycles_; }
  double seconds() const { return seconds_; }

  std::vector<Pose> average() const {
    std::vector<Pose> mean = sum_;
    for (Pose& pose : mean) {
      pose.joints /= cycles_;
      pose.joint_rates /= cycles_;
      pose.targets /= cycles_;
      pose.height /= cycles_;
      for (double& load : pose.load) {
        load /= cycles_;
      }
    }
    return mean;
  }

 private:
  bool leftFootLands(const WalkingController& controller) {
    const int steps = controller.planner().stepsTaken();
    const bool new_step = steps != last_steps_;
    last_steps_ = steps;
    return new_step && controller.plan().load_share[kLeft] > 0 &&
           controller.plan().in_contact[kLeft] && controller.planner().stanceSide() == kLeft;
  }

  Pose poseOf(const Plant& plant) const {
    const RobotState truth = plant.truth();
    Pose pose;
    pose.joints = truth.q.tail(joint_count_);
    pose.joint_rates = truth.v.tail(joint_count_);
    pose.targets =
        pose.joints +
        (plant.appliedTorque() + damping_.cwiseProduct(pose.joint_rates)).cwiseQuotient(stiffness_);
    pose.height = truth.q[2];
    pose.load = truth.foot_load;
    return pose;
  }

  void addCycle() {
    const size_t last = samples_.size() - 1;
    for (int bin = 0; bin < GaitReference::kBins; ++bin) {
      const double place = double(bin) / GaitReference::kBins * last;
      const size_t before = size_t(place);
      const Pose pose =
          blend(samples_[before], samples_[std::min(before + 1, last)], place - before);
      sum_[bin].joints += pose.joints;
      sum_[bin].joint_rates += pose.joint_rates;
      sum_[bin].targets += pose.targets;
      sum_[bin].height += pose.height;
      for (int side = 0; side < 2; ++side) {
        sum_[bin].load[side] += pose.load[side];
      }
    }
    seconds_ += samples_.size() * kControlPeriod;
    ++cycles_;
  }

  int joint_count_;
  VectorXd stiffness_, damping_;
  std::vector<Pose> samples_, sum_;
  int cycles_ = 0;
  int last_steps_ = -1;
  double seconds_ = 0;
};
}  // namespace

GaitReference GaitReference::record(const mjModel* model) {
  const RobotModel robot(model);
  GaitReference reference;
  double seconds = 0;
  int cycles = 0;
  for (const double speed : {0.0, 0.2, 0.4, 0.6, 0.8}) {
    Scenario scenario;
    scenario.command.forward = speed;
    scenario.duration = 16;
    scenario.use_estimator = false;
    scenario.plant.sensor_noise = 0;
    CycleRecorder recorder(robot);
    const Outcome outcome =
        runScenario(model, scenario, [&](const Snapshot& now) { recorder.watch(now); });
    if (outcome.fell || recorder.cycles() == 0) {
      throw std::runtime_error("the teacher fell while its gait was recorded");
    }
    seconds += recorder.seconds();
    cycles += recorder.cycles();
    reference.speeds.push_back(speed);
    reference.cycles.push_back(recorder.average());
  }
  reference.period = seconds / cycles;
  return reference;
}

void Policy::save(const std::string& file) const {
  std::ofstream out(file, std::ios::binary);
  const int joints = int(reference.cycles[0][0].joints.size());
  MatrixXf header(2 + reference.speeds.size(), 1);
  header(0) = float(reference.period);
  header(1) = float(joints);
  for (size_t i = 0; i < reference.speeds.size(); ++i) {
    header(2 + i) = float(reference.speeds[i]);
  }
  writeMatrix(out, header);
  for (const auto& cycle : reference.cycles) {
    MatrixXf table(3 * joints + 3, GaitReference::kBins);
    for (int bin = 0; bin < GaitReference::kBins; ++bin) {
      const auto& pose = cycle[bin];
      table.col(bin) << pose.joints.cast<float>(), pose.joint_rates.cast<float>(),
          pose.targets.cast<float>(), float(pose.height), float(pose.load[0]), float(pose.load[1]);
    }
    writeMatrix(out, table);
  }
  writeMatrix(out, mean);
  writeMatrix(out, deviation);
  network.write(out);
  if (!out) {
    throw std::runtime_error("could not write " + file);
  }
}

Policy Policy::load(const std::string& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    throw std::runtime_error("could not open " + file);
  }
  Policy policy;
  const MatrixXf header = readMatrix(in);
  policy.reference.period = header(0);
  const int joints = int(header(1));
  for (int i = 2; i < header.size(); ++i) {
    policy.reference.speeds.push_back(header(i));
    const Eigen::MatrixXd table = readMatrix(in).cast<double>();
    std::vector<GaitReference::Pose> cycle(GaitReference::kBins);
    for (int bin = 0; bin < GaitReference::kBins; ++bin) {
      cycle[bin] = {table.col(bin).head(joints),
                    table.col(bin).segment(joints, joints),
                    table.col(bin).segment(2 * joints, joints),
                    table(3 * joints, bin),
                    {table(3 * joints + 1, bin), table(3 * joints + 2, bin)}};
    }
    policy.reference.cycles.push_back(cycle);
  }
  policy.mean = readMatrix(in);
  policy.deviation = readMatrix(in);
  policy.network.read(in);
  return policy;
}

VectorXd LearnedWalker::stiffness(const RobotModel& robot) {
  return perJoint(robot, 400, 150, 300, 60, 20);
}
VectorXd LearnedWalker::damping(const RobotModel& robot) {
  return perJoint(robot, 12, 4, 10, 3, 0.4);
}

LearnedWalker::LearnedWalker(const RobotModel& robot, const GaitReference& reference)
    : reference_(&reference),
      kp_(stiffness(robot)),
      kd_(damping(robot)),
      limit_(robot.torqueLimit()) {
  for (int i = 0; i < robot.nu(); ++i) {
    const std::string name = mj_id2name(robot.mj(), mjOBJ_ACTUATOR, i);
    if (contains(name, "hip") || contains(name, "knee") || contains(name, "ankle") ||
        contains(name, "torso")) {
      driven_.push_back(i);
    }
  }
  if (int(driven_.size()) != kDriven) {
    throw std::runtime_error("the policy was made for a robot with other joints");
  }
  reset(0, {});
}

void LearnedWalker::reset(double phase, const VelocityCommand& command) {
  phase_ = phase;
  command_ = command;
  action_.setZero(kActions);
  pose_ = reference_->at(command.forward, phase);
  targets_ = pose_.targets;
  since_policy_ = kPolicyPeriod;
}

VectorXd LearnedWalker::startingPose() const {
  VectorXd q(7 + pose_.joints.size());
  q << 0, 0, pose_.height, 1, 0, 0, 0, pose_.joints;
  return q;
}

VectorXf LearnedWalker::observe(const RobotState& state) const {
  const Matrix3d base =
      Eigen::Quaterniond(state.q[3], state.q[4], state.q[5], state.q[6]).toRotationMatrix();
  VectorXf out(kObservations);
  int row = 0;
  const auto put = [&](double value) { out[row++] = float(value); };
  const Vector3d down = base.transpose() * -Vector3d::UnitZ();
  const Vector3d velocity = base.transpose() * state.v.head<3>();
  for (int axis = 0; axis < 3; ++axis) {
    put(down[axis]);
  }
  for (int axis = 0; axis < 3; ++axis) {
    put(velocity[axis]);
  }
  for (int axis = 0; axis < 3; ++axis) {
    put(0.25 * state.v[3 + axis]);
  }
  put(command_.forward);
  put(command_.sideways);
  put(command_.turn);
  put(std::sin(2 * M_PI * phase_));
  put(std::cos(2 * M_PI * phase_));
  for (const int joint : driven_) {
    put(state.q[7 + joint] - pose_.joints[joint]);
  }
  for (const int joint : driven_) {
    put(0.05 * state.v[6 + joint]);
  }
  for (int i = 0; i < kActions; ++i) {
    put(action_[i]);
  }
  return out;
}

void LearnedWalker::act(const VectorXf& action) {
  action_ = action.cwiseMax(-kMaxAction).cwiseMin(kMaxAction);
  const double change =
      std::clamp(kPhaseScale * double(action_[kDriven]), -kMaxPhaseChange, kMaxPhaseChange);
  const double advance = kPolicyPeriod / reference_->period * (1 + change);
  phase_ += advance;
  cycles_ += advance;
  phase_ -= std::floor(phase_);
  pose_ = reference_->at(command_.forward, phase_);
  targets_ = pose_.targets;
  for (int i = 0; i < kDriven; ++i) {
    targets_[driven_[i]] += kActionScale * action_[i];
  }
}

VectorXd LearnedWalker::torque(const VectorXd& joints, const VectorXd& joint_rates) const {
  const VectorXd wanted = kp_.cwiseProduct(targets_ - joints) - kd_.cwiseProduct(joint_rates);
  return wanted.cwiseMin(limit_).cwiseMax(-limit_);
}

VectorXd LearnedWalker::update(double dt, const RobotState& state, const Policy& policy) {
  // The policy follows a turning rate, so holding a heading is left to this small loop around it.
  const double yaw = std::atan2(2 * (state.q[3] * state.q[6] + state.q[4] * state.q[5]),
                                1 - 2 * (state.q[5] * state.q[5] + state.q[6] * state.q[6]));
  if (!heading_known_) {
    heading_ = yaw;
    heading_known_ = true;
  }
  heading_ += dt * wanted_turn_;
  command_.turn =
      std::clamp(wanted_turn_ + std::remainder(heading_ - yaw, 2 * M_PI), -kMaxTurn, kMaxTurn);
  since_policy_ += dt;
  if (since_policy_ >= kPolicyPeriod - 1e-9) {
    since_policy_ = 0;
    const VectorXf seen =
        (observe(state) - policy.mean).cwiseQuotient(policy.deviation).cwiseMax(-8).cwiseMin(8);
    act(policy.network.evaluate(seen));
  }
  return torque(state.q.tail(limit_.size()), state.v.tail(limit_.size()));
}

}  // namespace humanoid
