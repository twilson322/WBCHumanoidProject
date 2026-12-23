#include "humanoid/robot_model.hpp"

#include <stdexcept>

namespace humanoid {
namespace {
using MapMatrix3 = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>;
using MapVector3 = Eigen::Map<const Vector3d>;
constexpr double kSoleHalfThickness = 0.009;

int require(const mjModel* model, mjtObj type, const std::string& name) {
  const int id = mj_name2id(model, type, name.c_str());
  if (id < 0) {
    throw std::runtime_error("model has no element named " + name);
  }
  return id;
}
}  // namespace

RobotModel::RobotModel(const mjModel* nominal) : model_(mj_copyModel(nullptr, nominal)) {
  model_->opt.disableflags |=
      mjDSBL_CONTACT | mjDSBL_CONSTRAINT | mjDSBL_PASSIVE | mjDSBL_ACTUATION;
  data_.reset(mj_makeData(model_.get()));
  const int n = model_->nv;
  if (model_->nu != n - 6) {
    throw std::runtime_error("every joint except the floating base needs one motor");
  }
  mass_matrix_.resize(n, n);
  jacp_.resize(3, n);
  jacr_.resize(3, n);
  pelvis_jacobian_.resize(3, n);
  bias_.resize(n);
  torque_limit_.resize(n - 6);
  lower_.resize(n - 6);
  upper_.resize(n - 6);
  for (int i = 0; i < model_->nu; ++i) {
    const int joint = model_->actuator_trnid[2 * i];
    if (model_->jnt_dofadr[joint] != i + 6) {
      throw std::runtime_error("motors must be listed in joint order");
    }
    torque_limit_[i] = model_->actuator_ctrlrange[2 * i + 1];
    lower_[i] = model_->jnt_range[2 * joint];
    upper_[i] = model_->jnt_range[2 * joint + 1];
  }
  pelvis_ = require(model_.get(), mjOBJ_BODY, "base_link");
  mass_ = model_->body_subtreemass[pelvis_];
  const char* prefix[2] = {"l", "r"};
  for (int side = 0; side < 2; ++side) {
    sole_geom_[side] =
        require(model_.get(), mjOBJ_GEOM, std::string("collision_") + prefix[side] + "_sole");
    foot_body_[side] = require(model_.get(), mjOBJ_BODY, std::string(prefix[side]) + "_foot_link");
    soles_[side].jacobian.resize(6, n);
    hand_body_[side] =
        require(model_.get(), mjOBJ_BODY, std::string(prefix[side]) + "_wrist_pitch_link");
    hand_mass_[side] = model_->body_mass[hand_body_[side]];
    hand_center_[side] = MapVector3(model_->body_ipos + 3 * hand_body_[side]);
    load_center_[side] = MapVector3(
        model_->geom_pos + 3 * require(model_.get(), mjOBJ_GEOM,
                                       std::string("collision_") + prefix[side] + "_hand_plate"));
  }
}

void RobotModel::carry(double mass) {
  mass_ += mass - carried_;
  carried_ = mass;
  for (int side = 0; side < 2; ++side) {
    const double total = hand_mass_[side] + mass / 2;
    model_->body_mass[hand_body_[side]] = total;
    Eigen::Map<Vector3d>(model_->body_ipos + 3 * hand_body_[side]) =
        (hand_mass_[side] * hand_center_[side] + mass / 2 * load_center_[side]) / total;
  }
  mj_setConst(model_.get(), data_.get());
}

void RobotModel::update(const VectorXd& q, const VectorXd& v) {
  mjModel* model = model_.get();
  mjData* data = data_.get();
  mju_copy(data->qpos, q.data(), model->nq);
  mju_copy(data->qvel, v.data(), model->nv);
  mj_fwdPosition(model, data);
  mj_fwdVelocity(model, data);
  mj_fullM(model, mass_matrix_.data(), data->qM);
  bias_ = Eigen::Map<const VectorXd>(data->qfrc_bias, model->nv);

  com_ = MapVector3(data->subtree_com + 3 * pelvis_);
  // With a free joint the first three momentum rows are the robot's total linear momentum.
  com_velocity_ = mass_matrix_.topRows<3>() * v / mass_;

  mj_jacBody(model, data, jacp_.data(), pelvis_jacobian_.data(), pelvis_);
  for (int side = 0; side < 2; ++side) {
    SoleState& sole = soles_[side];
    const int geom = sole_geom_[side];
    sole.rotation = MapMatrix3(data->geom_xmat + 9 * geom);
    sole.position =
        MapVector3(data->geom_xpos + 3 * geom) - kSoleHalfThickness * sole.rotation.col(2);
    mj_jac(model, data, jacp_.data(), jacr_.data(), sole.position.data(), foot_body_[side]);
    sole.jacobian.topRows<3>() = jacp_;
    sole.jacobian.bottomRows<3>() = jacr_;
    sole.velocity = jacp_ * v;
    sole.angular_velocity = jacr_ * v;
    mj_jacDot(model, data, jacp_.data(), jacr_.data(), sole.position.data(), foot_body_[side]);
    sole.bias.head<3>() = jacp_ * v;
    sole.bias.tail<3>() = jacr_ * v;
  }
}

Matrix3d RobotModel::bodyRotation(int body) const {
  return MapMatrix3(data_->xmat + 9 * body);
}

Vector3d RobotModel::bodyAngularVelocity(int body) const {
  return MapVector3(data_->cvel + 6 * body);
}

int RobotModel::joint(const std::string& name) const {
  return model_->jnt_dofadr[require(model_.get(), mjOBJ_JOINT, name)] - 6;
}

}  // namespace humanoid
