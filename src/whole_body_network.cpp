#include "humanoid/whole_body_network.hpp"

#include <fstream>
#include <stdexcept>

namespace humanoid {
namespace {
constexpr int kPelvis = 1;
constexpr float kFarthest = 6;  // standard deviations an input may lie from what training saw

const Vector3d kFlipVector(1, -1, 1);
const Vector3d kFlipRotation(-1, 1, -1);

Matrix3d headingOf(const Matrix3d& rotation) {
  const double yaw = std::atan2(rotation(1, 0), rotation(0, 0));
  return Eigen::AngleAxisd(yaw, Vector3d::UnitZ()).toRotationMatrix();
}
}  // namespace

WholeBodyNetwork::WholeBodyNetwork(const RobotModel& robot)
    : joints_(robot.nu()), torque_limit_(robot.torqueLimit()), twin_(joints_), sign_(joints_) {
  const mjModel* model = robot.mj();
  for (int i = 0; i < joints_; ++i) {
    std::string name = mj_id2name(model, mjOBJ_ACTUATOR, i);
    if (name.rfind("l_", 0) == 0) {
      name[0] = 'r';
    } else if (name.rfind("r_", 0) == 0) {
      name[0] = 'l';
    }
    twin_[i] = robot.joint(name);
    const bool pitch = std::abs(model->jnt_axis[3 * (i + 1) + 1]) > 0.9;
    sign_[i] = pitch ? 1 : -1;
  }
  solution_.ok = true;
  solution_.acceleration.setZero(robot.nv());
  solution_.torque.setZero(joints_);
}

WholeBodyNetwork::Support WholeBodyNetwork::supportOf(const WholeBodyTask& task) {
  return task.in_contact[kLeft] && task.in_contact[kRight] ? kDouble : kSingle;
}

bool WholeBodyNetwork::mirrored(const WholeBodyTask& task) {
  return supportOf(task) == kSingle ? task.in_contact[kRight]
                                    : task.load_share[kRight] > task.load_share[kLeft];
}

VectorXd WholeBodyNetwork::mirror(const VectorXd& per_joint) const {
  VectorXd out(joints_);
  for (int i = 0; i < joints_; ++i) {
    out[i] = sign_[i] * per_joint[twin_[i]];
  }
  return out;
}

int WholeBodyNetwork::questionSize() const {
  return 5 * 3 + 6 + 2 + 4 * joints_;
}

VectorXf WholeBodyNetwork::question(const RobotModel& robot, const WholeBodyTask& task) const {
  const bool flip = mirrored(task);
  const Matrix3d pelvis = robot.bodyRotation(kPelvis);
  const Matrix3d to_heading = headingOf(pelvis).transpose();
  VectorXf out(questionSize());
  int row = 0;
  const auto putVector = [&](const Vector3d& world, const Vector3d& flipped, double scale) {
    const Vector3d local = scale * (to_heading * world);
    out.segment<3>(row) = (flip ? local.cwiseProduct(flipped).eval() : local).cast<float>();
    row += 3;
  };
  const auto putJoints = [&](const VectorXd& values, double scale) {
    out.segment(row, joints_) = (scale * (flip ? mirror(values) : values)).cast<float>();
    row += joints_;
  };
  putVector(pelvis.col(2), kFlipVector, 1);
  putVector(robot.bodyAngularVelocity(kPelvis), kFlipRotation, 1);
  putVector(robot.comVelocity(), kFlipVector, 1);
  putVector(task.com_acceleration, kFlipVector, 0.1);
  putVector(task.pelvis_angular_acceleration, kFlipRotation, 0.05);
  const bool swinging = supportOf(task) == kSingle;
  const Eigen::Matrix<double, 6, 1> swing =
      swinging ? task.swing_acceleration : Eigen::Matrix<double, 6, 1>::Zero();
  putVector(swing.head<3>(), kFlipVector, 0.02);
  putVector(swing.tail<3>(), kFlipRotation, 0.01);
  out[row++] = float(task.load_share[flip ? kRight : kLeft]);
  out[row++] = float(task.load_share[flip ? kLeft : kRight]);
  const mjData* data = robot.data();
  putJoints(Eigen::Map<const VectorXd>(data->qpos + 7, joints_), 1);
  putJoints(Eigen::Map<const VectorXd>(data->qvel + 6, joints_), 0.2);
  putJoints(task.joint_acceleration, 0.05);
  const VectorXd strength = task.torque_limit.cwiseQuotient(torque_limit_);
  out.segment(row, joints_) =
      (flip ? sign_.cwiseProduct(mirror(strength)).eval() : strength).cast<float>();
  return out;
}

VectorXf WholeBodyNetwork::answer(const WholeBodySolution& solution,
                                  const WholeBodyTask& task) const {
  const VectorXd acceleration = solution.acceleration.tail(joints_);
  VectorXf out(answerSize());
  if (mirrored(task)) {
    out << mirror(solution.torque).cast<float>(), mirror(acceleration).cast<float>();
  } else {
    out << solution.torque.cast<float>(), acceleration.cast<float>();
  }
  return out;
}

const WholeBodySolution& WholeBodyNetwork::solve(const RobotModel& robot,
                                                 const WholeBodyTask& task) {
  const Part& part = parts_[supportOf(task)];
  const VectorXf seen = (question(robot, task) - part.input_mean)
                            .cwiseQuotient(part.input_scale)
                            .cwiseMax(-kFarthest)
                            .cwiseMin(kFarthest);
  const VectorXd found =
      (part.network.evaluate(seen).cwiseProduct(part.output_scale) + part.output_mean)
          .cast<double>();
  const bool flip = mirrored(task);
  const VectorXd torque = found.head(joints_);
  const VectorXd acceleration = found.tail(joints_);
  solution_.torque =
      (flip ? mirror(torque) : torque).cwiseMin(task.torque_limit).cwiseMax(-task.torque_limit);
  solution_.acceleration.tail(joints_) = flip ? mirror(acceleration) : acceleration;
  return solution_;
}

void WholeBodyNetwork::save(const std::string& file) const {
  std::ofstream out(file, std::ios::binary);
  for (const Part& part : parts_) {
    for (const VectorXf* row :
         {&part.input_mean, &part.input_scale, &part.output_mean, &part.output_scale}) {
      writeMatrix(out, *row);
    }
    part.network.write(out);
  }
  if (!out) {
    throw std::runtime_error("could not write " + file);
  }
}

void WholeBodyNetwork::load(const std::string& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    throw std::runtime_error("could not open " + file);
  }
  for (Part& part : parts_) {
    for (VectorXf* row :
         {&part.input_mean, &part.input_scale, &part.output_mean, &part.output_scale}) {
      *row = readMatrix(in);
    }
    if (part.input_mean.size() != questionSize() || part.output_mean.size() != answerSize()) {
      throw std::runtime_error("the network was made for another robot");
    }
    part.network.read(in);
  }
}

}  // namespace humanoid
