#pragma once
#include <array>
#include <string>

#include "humanoid/network.hpp"
#include "humanoid/whole_body_qp.hpp"

namespace humanoid {

// Answers the same question as WholeBodyQp, but from memory. It was trained on answers of the
// optimizer, on flat ground, stairs and ramps.
//
// The robot is symmetric, so a step on the right foot is mirrored into one on the left foot first.
// That halves what has to be learned.
class WholeBodyNetwork {
 public:
  // Networks for one foot on the ground, and for two.
  enum Support { kSingle, kDouble, kSupports };
  struct Part {
    Network network;
    VectorXf input_mean, input_scale, output_mean, output_scale;
  };

  explicit WholeBodyNetwork(const RobotModel& robot);

  const WholeBodySolution& solve(const RobotModel& robot, const WholeBodyTask& task);

  static Support supportOf(const WholeBodyTask& task);
  VectorXf question(const RobotModel& robot, const WholeBodyTask& task) const;
  VectorXf answer(const WholeBodySolution& solution, const WholeBodyTask& task) const;
  int questionSize() const;
  int answerSize() const { return 2 * joints_; }

  std::array<Part, kSupports>& parts() { return parts_; }
  void save(const std::string& file) const;
  void load(const std::string& file);

 private:
  static bool mirrored(const WholeBodyTask& task);
  VectorXd mirror(const VectorXd& per_joint) const;

  int joints_;
  VectorXd torque_limit_;
  std::vector<int> twin_;  // the same joint on the other side of the body
  VectorXd sign_;          // -1 for joints that turn the other way in a mirror
  std::array<Part, kSupports> parts_;
  WholeBodySolution solution_;
};

}  // namespace humanoid
