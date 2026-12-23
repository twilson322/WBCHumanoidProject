#pragma once
#include <vector>

#include "humanoid/robot_model.hpp"
#include "humanoid/terrain.hpp"

namespace humanoid {

struct FootPose {
  Vector3d position = Vector3d::Zero();
  double yaw = 0;
};

// A stretch of time in which the zero moment point (ZMP) moves in a straight line.
struct ZmpSegment {
  Vector2d start, end;
  double duration;
};

struct GaitParameters {
  double double_support = 0.10;  // s
  double single_support = 0.47;  // s
  double step_width = 0.23;      // m between sole centers
  double com_height = 0.84;      // m above the stance sole
  double clearance = 0.055;      // m of swing foot lift
  double dcm_gain = 1.6;  // ZMP moved per meter of DCM error, beyond the 1 that cancels its growth
  double quickest_swing = 0.28;  // s, the shortest single support a push may force
  double swing_agility =
      0.36;  // s per root meter, the time a foot needs to cover a distance from rest
  double rhythm_weight = 0.3;       // cost of landing early, against moving the foothold
  double quickest_transfer = 0.05;  // s, the shortest double support a push may force
  double ankle_reserve_x = 0.03;    // m of ZMP travel left to the ankles before the foothold moves
  double ankle_reserve_y = 0.004;
  double pivot_gain = 0.4;  // share of each step's pivot error learned
  double forward_arrival =
      1.15;  // fraction of the swing at which travel ends. Above 1, the foot lands still moving,
  double sideways_arrival = 0.92;  // which saves the braking that slows the body
  double max_forward_step = 0.71;  // m
  double min_width = 0.153;        // m
  double max_width = 0.60;         // m
  double sink_from = 0.2;      // swing phase at which the body starts to sink toward a lower step
  double sink_share = 1.0;     // of the drop made before the foot lands
  double edge_margin = 0.015;  // m kept between the sole and the edge of a stair
  double uneven_single_support = 0.62;  // s on stairs, where the foot has farther to go
};

struct VelocityCommand {
  double forward = 0, sideways = 0, turn = 0;  // m/s, m/s, rad/s in the robot's heading
};

struct PlannerOutput {
  Vector2d com_acceleration = Vector2d::Zero();
  Vector2d zmp = Vector2d::Zero();
  Vector2d dcm = Vector2d::Zero();
  Vector2d dcm_reference = Vector2d::Zero();
  std::array<bool, 2> in_contact = {true, true};
  std::array<double, 2> load_share = {
      1, 1};  // fraction of the vertical force limit each foot may carry
  Side swing = kLeft;
  bool swinging = false;
  double swing_phase = 0;     // 0 at liftoff, 1 at the planned touchdown
  double swing_rate = 0;      // 1/s
  double swing_overtime = 0;  // s spent past the planned touchdown, searching for the floor
  FootPose foothold;
  double heading = 0;
  double ground = 0;  // m, height the body should ride above
  double ground_velocity = 0, ground_acceleration = 0;
  Matrix3d foothold_tilt = Matrix3d::Identity();
};

// Plans footsteps and the center of mass with the divergent component of motion (DCM), the part of
// the state that tips the robot over. Each tick it asks the ankles to pull the DCM back, and moves
// the next foothold when the ankles cannot.
class StepPlanner {
 public:
  explicit StepPlanner(const GaitParameters& gait) : gait_(gait) {}

  void reset(const FootPose& left, const FootPose& right);
  void setCommand(const VelocityCommand& command) { command_ = command; }
  void setWalking(bool walking) { walk_requested_ = walking; }
  GaitParameters& gait() { return gait_; }
  const GaitParameters& gait() const { return gait_; }
  void setTerrain(const Terrain& terrain) { terrain_ = terrain; }
  // Where the map of the ground sits in the robot's own drifting position estimate.
  void setMapOffset(const Vector3d& offset) { map_offset_ = offset; }
  const Terrain& terrain() const { return terrain_; }
  double groundHeight(double x) const {
    return terrain_.height(x - map_offset_.x()) + map_offset_.z();
  }
  double highestGround(double from, double to) const {
    return terrain_.highestBetween(from - map_offset_.x(), to - map_offset_.x()) + map_offset_.z();
  }

  // `sole_loaded` is the measured touchdown signal for each foot.
  PlannerOutput update(double dt, const Vector2d& com, const Vector2d& com_velocity,
                       double com_height, const std::array<FootPose, 2>& soles,
                       const std::array<bool, 2>& sole_loaded);

  bool standing() const { return phase_ == Phase::kStand; }
  int stepsTaken() const { return steps_; }
  double pivotOffset() const { return pivot_; }
  Side stanceSide() const { return stance_; }

 private:
  enum class Phase { kStand, kDoubleSupport, kSingleSupport };

  FootPose nominalNext(const FootPose& stance, Side stance_side) const;
  Vector2d dcmAtTouchdown(const FootPose& foothold) const;
  Vector2d dcmReference(const FootPose& foothold, Vector2d* zmp_now) const;
  void chooseLanding(const FootPose& nominal, const Vector2d& dcm, const Vector2d& swing_foot);
  Vector2d clampToReach(const Vector2d& foothold) const;
  FootPose settle(FootPose foothold) const;
  void trackGround(double dt, const std::array<FootPose, 2>& soles);
  void learnPivot(const Vector2d& com_velocity);
  void beginStep(Side stance_side, const std::array<FootPose, 2>& soles, const Vector2d& dcm);

  GaitParameters gait_;
  Terrain terrain_;
  Vector3d map_offset_ = Vector3d::Zero();
  double ground_ = 0, ground_velocity_ = 0, ground_acceleration_ = 0;
  double single_support_ = 0.47;
  VelocityCommand command_;
  Phase phase_ = Phase::kStand;
  bool walk_requested_ = false;
  int steps_ = 0, steps_since_stop_ = 0;
  double omega_ = 3.4, heading_ = 0;
  double transfer_time_ = 0, transfer_duration_ = 0.12;
  double swing_phase_ = 0, swing_left_ = 0, swing_overtime_ = 0;
  Side stance_ = kRight;
  double pivot_ = 0;                       // m, where the body pivots, ahead of the sole center
  Vector2d lever_sum_ = Vector2d::Zero();  // of center of mass minus commanded ZMP, over this step
  Vector2d entry_velocity_ = Vector2d::Zero();
  double step_time_ = 0;
  FootPose previous_, support_, target_;
};

Vector2d projectOntoFeet(const Vector2d& point, const std::vector<FootPose>& feet, double margin);

}  // namespace humanoid
