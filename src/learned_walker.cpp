#include "humanoid/learned_walker.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "humanoid/scenario.hpp"

namespace humanoid {
namespace {
constexpr double kActionScale = 0.25;     // rad per unit of action
constexpr double kPhaseScale = 0.25;      // share of the gait's rate per unit of action
constexpr double kMaxPhaseChange = 0.6;
constexpr float kMaxAction = 6;
constexpr double kMaxTurn = 0.25;         // rad/s, as in training

GaitReference::Pose blend(const GaitReference::Pose& a, const GaitReference::Pose& b, double share) {
  GaitReference::Pose out;
  out.joints = a.joints + share * (b.joints - a.joints);
  out.joint_rates = a.joint_rates + share * (b.joint_rates - a.joint_rates);
  out.targets = a.targets + share * (b.targets - a.targets);
  out.height = a.height + share * (b.height - a.height);
  for (int side = 0; side < 2; ++side) out.load[side] = a.load[side] + share * (b.load[side] - a.load[side]);
  return out;
}

bool contains(const std::string& name, const char* part) { return name.find(part) != std::string::npos; }

// Applies one number to each joint by the part of the body it moves.
VectorXd perJoint(const RobotModel& robot, double hip_knee, double ankle, double waist, double arm, double hand) {
  VectorXd out(robot.nu());
  for (int i = 0; i < robot.nu(); ++i) {
    const std::string name = mj_id2name(robot.mj(), mjOBJ_ACTUATOR, i);
    out[i] = contains(name, "hip") || contains(name, "knee") ? hip_knee
             : contains(name, "ankle")                       ? ankle
             : contains(name, "torso")                       ? waist
             : contains(name, "wrist") || contains(name, "neck") ? hand
                                                             : arm;
  }
  return out;
}
}  // namespace

GaitReference::Pose GaitReference::at(double speed, double phase) const {
  const double bin = (phase - std::floor(phase)) * kBins;
  const int first = int(bin) % kBins, second = (first + 1) % kBins;
  const auto inCycle = [&](int i) { return blend(cycles[i][first], cycles[i][second], bin - std::floor(bin)); };
  const auto above = std::upper_bound(speeds.begin(), speeds.end(), speed);
  if (above == speeds.begin()) return inCycle(0);
  if (above == speeds.end()) return inCycle(int(speeds.size()) - 1);
  const int high = int(above - speeds.begin());
  return blend(inCycle(high - 1), inCycle(high), (speed - speeds[high - 1]) / (speeds[high] - speeds[high - 1]));
}

GaitReference GaitReference::record(const mjModel* model) {
  constexpr double kFrom = 6, kSeconds = 16;
  GaitReference out;
  RobotModel robot(model);
  const VectorXd kp = LearnedWalker::stiffness(robot), kd = LearnedWalker::damping(robot);
  double cycle_time = 0;
  int cycle_count = 0;
  for (const double speed : {0.0, 0.2, 0.4, 0.6, 0.8}) {
    Scenario s;
    s.command.forward = speed;
    s.duration = kSeconds;
    s.use_estimator = false;
    s.plant.sensor_noise = 0;
    std::vector<Pose> samples, sum(kBins);
    for (Pose& pose : sum) pose.joints = pose.joint_rates = pose.targets = VectorXd::Zero(robot.nu());
    int cycles = 0, last_steps = -1;
    const Outcome outcome = runScenario(model, s, [&](const Snapshot& now) {
      const int steps = now.controller.planner().stepsTaken();
      // A cycle starts as the left foot lands.
      const bool starts = steps != last_steps && now.controller.plan().load_share[kLeft] > 0 && now.controller.plan().in_contact[kLeft] &&
                          now.controller.planner().stanceSide() == kLeft;
      last_steps = steps;
      if (starts && now.time > kFrom) {
        if (!samples.empty()) {
          for (int bin = 0; bin < kBins; ++bin) {
            const double at = double(bin) / kBins * (samples.size() - 1);
            const Pose pose = blend(samples[size_t(at)], samples[std::min(size_t(at) + 1, samples.size() - 1)], at - std::floor(at));
            sum[bin].joints += pose.joints;
            sum[bin].joint_rates += pose.joint_rates;
            sum[bin].targets += pose.targets;
            sum[bin].height += pose.height;
            for (int side = 0; side < 2; ++side) sum[bin].load[side] += pose.load[side];
          }
          cycle_time += samples.size() * kControlPeriod;
          ++cycle_count;
          ++cycles;
        }
        samples.clear();
      } else if (samples.empty()) {
        return;
      }
      const RobotState truth = now.plant.truth();
      Pose pose;
      pose.joints = truth.q.tail(robot.nu());
      pose.joint_rates = truth.v.tail(robot.nu());
      pose.targets = pose.joints + (now.plant.appliedTorque() + kd.cwiseProduct(pose.joint_rates)).cwiseQuotient(kp);
      pose.height = truth.q[2];
      pose.load = truth.foot_load;
      samples.push_back(pose);
    });
    if (outcome.fell || cycles == 0) throw std::runtime_error("the teacher fell while its gait was recorded");
    for (Pose& pose : sum) {
      pose.joints /= cycles, pose.joint_rates /= cycles, pose.targets /= cycles, pose.height /= cycles;
      for (double& load : pose.load) load /= cycles;
    }
    out.speeds.push_back(speed);
    out.cycles.push_back(sum);
  }
  out.period = cycle_time / cycle_count;
  return out;
}

void Policy::save(const std::string& file) const {
  std::ofstream out(file, std::ios::binary);
  const int joints = int(reference.cycles[0][0].joints.size());
  MatrixXf header(2 + reference.speeds.size(), 1);
  header(0) = float(reference.period);
  header(1) = float(joints);
  for (size_t i = 0; i < reference.speeds.size(); ++i) header(2 + i) = float(reference.speeds[i]);
  writeMatrix(out, header);
  for (const auto& cycle : reference.cycles) {
    MatrixXf table(3 * joints + 3, GaitReference::kBins);
    for (int bin = 0; bin < GaitReference::kBins; ++bin) {
      const auto& pose = cycle[bin];
      table.col(bin) << pose.joints.cast<float>(), pose.joint_rates.cast<float>(), pose.targets.cast<float>(),
          float(pose.height), float(pose.load[0]), float(pose.load[1]);
    }
    writeMatrix(out, table);
  }
  writeMatrix(out, mean);
  writeMatrix(out, deviation);
  network.write(out);
  if (!out) throw std::runtime_error("could not write " + file);
}

Policy Policy::load(const std::string& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("could not open " + file);
  Policy policy;
  const MatrixXf header = readMatrix(in);
  policy.reference.period = header(0);
  const int joints = int(header(1));
  for (int i = 2; i < header.size(); ++i) {
    policy.reference.speeds.push_back(header(i));
    const Eigen::MatrixXd table = readMatrix(in).cast<double>();
    std::vector<GaitReference::Pose> cycle(GaitReference::kBins);
    for (int bin = 0; bin < GaitReference::kBins; ++bin)
      cycle[bin] = {table.col(bin).head(joints), table.col(bin).segment(joints, joints), table.col(bin).segment(2 * joints, joints),
                    table(3 * joints, bin), {table(3 * joints + 1, bin), table(3 * joints + 2, bin)}};
    policy.reference.cycles.push_back(cycle);
  }
  policy.mean = readMatrix(in);
  policy.deviation = readMatrix(in);
  policy.network.read(in);
  return policy;
}

VectorXd LearnedWalker::stiffness(const RobotModel& robot) { return perJoint(robot, 400, 150, 300, 60, 20); }
VectorXd LearnedWalker::damping(const RobotModel& robot) { return perJoint(robot, 12, 4, 10, 3, 0.4); }

LearnedWalker::LearnedWalker(const RobotModel& robot, const GaitReference& reference)
    : reference_(&reference), kp_(stiffness(robot)), kd_(damping(robot)), limit_(robot.torqueLimit()) {
  for (int i = 0; i < robot.nu(); ++i) {
    const std::string name = mj_id2name(robot.mj(), mjOBJ_ACTUATOR, i);
    if (contains(name, "hip") || contains(name, "knee") || contains(name, "ankle") || contains(name, "torso")) driven_.push_back(i);
  }
  if (int(driven_.size()) != kDriven) throw std::runtime_error("the policy was made for a robot with other joints");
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
  const Matrix3d base = Eigen::Quaterniond(state.q[3], state.q[4], state.q[5], state.q[6]).toRotationMatrix();
  VectorXf out(kObservations);
  int row = 0;
  const auto put = [&](double value) { out[row++] = float(value); };
  const Vector3d down = base.transpose() * -Vector3d::UnitZ(), velocity = base.transpose() * state.v.head<3>();
  for (int axis = 0; axis < 3; ++axis) put(down[axis]);
  for (int axis = 0; axis < 3; ++axis) put(velocity[axis]);
  for (int axis = 0; axis < 3; ++axis) put(0.25 * state.v[3 + axis]);
  put(command_.forward), put(command_.sideways), put(command_.turn);
  put(std::sin(2 * M_PI * phase_)), put(std::cos(2 * M_PI * phase_));
  for (const int joint : driven_) put(state.q[7 + joint] - pose_.joints[joint]);
  for (const int joint : driven_) put(0.05 * state.v[6 + joint]);
  for (int i = 0; i < kActions; ++i) put(action_[i]);
  return out;
}

void LearnedWalker::act(const VectorXf& action) {
  action_ = action.cwiseMax(-kMaxAction).cwiseMin(kMaxAction);
  const double change = std::clamp(kPhaseScale * double(action_[kDriven]), -kMaxPhaseChange, kMaxPhaseChange);
  const double advance = kPolicyPeriod / reference_->period * (1 + change);
  phase_ += advance;
  cycles_ += advance;
  phase_ -= std::floor(phase_);
  pose_ = reference_->at(command_.forward, phase_);
  targets_ = pose_.targets;
  for (int i = 0; i < kDriven; ++i) targets_[driven_[i]] += kActionScale * action_[i];
}

VectorXd LearnedWalker::torque(const VectorXd& joints, const VectorXd& joint_rates) const {
  const VectorXd wanted = kp_.cwiseProduct(targets_ - joints) - kd_.cwiseProduct(joint_rates);
  return wanted.cwiseMin(limit_).cwiseMax(-limit_);
}

VectorXd LearnedWalker::update(double dt, const RobotState& state, const Policy& policy) {
  // The policy follows a turning rate, so holding a heading is left to this small loop around it.
  const double yaw = std::atan2(2 * (state.q[3] * state.q[6] + state.q[4] * state.q[5]), 1 - 2 * (state.q[5] * state.q[5] + state.q[6] * state.q[6]));
  if (!heading_known_) heading_ = yaw, heading_known_ = true;
  heading_ += dt * wanted_turn_;
  command_.turn = std::clamp(wanted_turn_ + std::remainder(heading_ - yaw, 2 * M_PI), -kMaxTurn, kMaxTurn);
  since_policy_ += dt;
  if (since_policy_ >= kPolicyPeriod - 1e-9) {
    since_policy_ = 0;
    const VectorXf seen = (observe(state) - policy.mean).cwiseQuotient(policy.deviation).cwiseMax(-8).cwiseMin(8);
    act(policy.network.evaluate(seen));
  }
  return torque(state.q.tail(limit_.size()), state.v.tail(limit_.size()));
}

}  // namespace humanoid
