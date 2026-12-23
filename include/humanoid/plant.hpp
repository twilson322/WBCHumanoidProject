#pragma once
#include <memory>
#include <random>

#include "humanoid/state_estimator.hpp"
#include "humanoid/terrain.hpp"

namespace humanoid {

struct PlantOptions {
  double motor_lag = 0.002;  // s, first-order torque response
  double payload = 0;        // kg carried in front of the chest, unknown to the controller
  double floor_friction = 0.8;
  double sensor_noise = 1;  // scales every noise and bias below
  unsigned seed = 1;
  Terrain terrain;  // must match the strips compiled into the model
};

// The simulated robot: MuJoCo physics at 2 kHz with motor lag, joint friction, torque limits and
// weakened motors.
class Plant {
 public:
  Plant(const mjModel* nominal, const PlantOptions& options);

  void place(const VectorXd& q);
  // Keeps the robot in a pose for one step, as if someone carried it.
  void carry(const VectorXd& q);
  void step(const VectorXd& torque_command);
  void push(const Vector3d& force) { push_ = force; }
  void weakenMotor(int joint, double strength) { strength_[joint] = strength; }

  RobotState truth() const;
  SensorReading sense();
  double time() const { return data_->time; }
  double timestep() const { return model_->opt.timestep; }
  bool fallen() const;
  bool hitsRiser() const;  // a sole pressed against the front of a stair
  const mjModel* model() const { return model_.get(); }
  mjData* data() { return data_.get(); }
  const VectorXd& appliedTorque() const { return torque_; }

 private:
  struct ModelDeleter {
    void operator()(mjModel* m) const { mj_deleteModel(m); }
  };
  struct DataDeleter {
    void operator()(mjData* d) const { mj_deleteData(d); }
  };
  std::unique_ptr<mjModel, ModelDeleter> model_;
  std::unique_ptr<mjData, DataDeleter> data_;
  PlantOptions options_;
  VectorXd torque_, strength_;
  Vector3d push_ = Vector3d::Zero();
  int torso_ = 0;
  std::mt19937 random_;
  Vector3d gyro_bias_, accel_bias_;
};

}  // namespace humanoid
