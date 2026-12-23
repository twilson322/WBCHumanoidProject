#include "humanoid/terrain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#include "humanoid/controller.hpp"

namespace humanoid {
namespace {
constexpr double kHalfWidth = 1.5;  // m to each side of the path
constexpr double kPlateau = 1e3;    // m of flat ground before and after

void pairWith(mjSpec* spec, const char* a, const char* b, int dimensions) {
  mjsPair* pair = mjs_addPair(spec, nullptr);
  mjs_setString(pair->geomname1, a);
  mjs_setString(pair->geomname2, b);
  pair->condim = dimensions;
  if (dimensions == 4) {
    pair->solref[0] = 0.008;
    const double friction[5] = {0.8, 0.8, 0.01, 0.0001, 0.0001};
    std::copy(friction, friction + 5, pair->friction);
  }
}

void addStrip(mjSpec* spec, const Terrain::Strip& strip, int index) {
  constexpr double kThickness = 0.5;
  const double angle = std::atan(strip.slope);
  const double run = strip.to - strip.from;
  const Vector3d along(std::cos(angle), 0, std::sin(angle));
  const Vector3d normal(-std::sin(angle), 0, std::cos(angle));
  const Vector3d top(strip.from + run / 2, 0, strip.heightAt(strip.from + run / 2));
  const Vector3d center = top - kThickness / 2 * normal;
  mjsGeom* geom = mjs_addGeom(mjs_findBody(spec, "world"), nullptr);
  char name[32];
  std::snprintf(name, sizeof name, "strip_%d", index);
  mjs_setString(geom->name, name);
  geom->type = mjGEOM_BOX;
  geom->contype = geom->conaffinity = 0;
  geom->group = 0;
  geom->size[0] = run / 2 / std::cos(angle);
  geom->size[1] = kHalfWidth;
  geom->size[2] = kThickness / 2;
  std::copy(center.data(), center.data() + 3, geom->pos);
  geom->quat[0] = std::cos(angle / 2);
  geom->quat[1] = 0;
  geom->quat[2] = -std::sin(angle / 2);
  geom->quat[3] = 0;
  for (const char* sole : {"collision_l_sole", "collision_r_sole"}) {
    pairWith(spec, sole, name, 4);
  }
}

// Half of the box is fixed to each hand and a stiff weld joins the halves, so both arms share the
// load.
void addBox(mjSpec* spec, const RobotModel& robot, const BoxLoad& box) {
  RobotModel posed(robot.mj());
  posed.update(WalkingController::carryingPose(posed), VectorXd::Zero(posed.nv()));
  const mjData* data = posed.data();
  const char* const hands[2] = {"l_wrist_pitch_link", "r_wrist_pitch_link"};
  std::array<Vector3d, 2> position;
  std::array<Matrix3d, 2> rotation;
  Vector3d center = Vector3d::Zero();
  for (int side = 0; side < 2; ++side) {
    const int body = mj_name2id(posed.mj(), mjOBJ_BODY, hands[side]);
    position[side] = Eigen::Map<const Vector3d>(data->xpos + 3 * body);
    rotation[side] = posed.bodyRotation(body);
    const int plate =
        mj_name2id(posed.mj(), mjOBJ_GEOM,
                   side == kLeft ? "collision_l_hand_plate" : "collision_r_hand_plate");
    center += 0.5 * Eigen::Map<const Vector3d>(data->geom_xpos + 3 * plate);
  }
  for (int side = 0; side < 2; ++side) {
    const Vector3d half = center + Vector3d(0, (side == kLeft ? 1 : -1) * kBoxWidth / 4, 0);
    const Vector3d local = rotation[side].transpose() * (half - position[side]);
    const Eigen::Quaterniond turn(Matrix3d(rotation[side].transpose()));
    mjsBody* body = mjs_addBody(mjs_findBody(spec, hands[side]), nullptr);
    mjsGeom* geom = mjs_addGeom(body, nullptr);
    const char* name = side == kLeft ? "box_left" : "box_right";
    mjs_setString(geom->name, name);
    geom->type = mjGEOM_BOX;
    geom->contype = geom->conaffinity = 0;
    geom->size[0] = kBoxDepth / 2;
    geom->size[1] = kBoxWidth / 4;
    geom->size[2] = kBoxHeight / 2;
    std::copy(local.data(), local.data() + 3, body->pos);
    const double quat[4] = {turn.w(), turn.x(), turn.y(), turn.z()};
    std::copy(quat, quat + 4, body->quat);
    geom->mass = box.mass / 2;
    for (const char* leg : {"collision_capsule_body_l_thigh", "collision_capsule_body_r_thigh"}) {
      pairWith(spec, name, leg, 1);
    }
    pairWith(spec, name, "collision_cylinder_torso", 1);
  }
  mjsEquality* grip = mjs_addEquality(spec, nullptr);
  grip->type = mjEQ_WELD;
  grip->objtype = mjOBJ_BODY;
  mjs_setString(grip->name1, hands[0]);
  mjs_setString(grip->name2, hands[1]);
  const Vector3d offset = rotation[0].transpose() * (position[1] - position[0]);
  const Eigen::Quaterniond turn(Matrix3d(rotation[0].transpose() * rotation[1]));
  std::fill(grip->data, grip->data + 3, 0.0);
  std::copy(offset.data(), offset.data() + 3, grip->data + 3);
  const double quat[4] = {turn.w(), turn.x(), turn.y(), turn.z()};
  std::copy(quat, quat + 4, grip->data + 6);
  grip->data[10] = 1;
  grip->solref[0] = 0.01;
}
}  // namespace

Terrain Terrain::stairs(double start, double rise, double tread, int count, double landing) {
  Terrain terrain;
  double x = start;
  const auto add = [&](double length, double height) {
    if (height != 0) {
      terrain.strips_.push_back({x, x + length, height, 0});
    }
    x += length;
  };
  for (int i = 1; i < count; ++i) {
    add(tread, i * rise);
  }
  add(landing, count * rise);
  for (int i = count - 1; i > 0; --i) {
    add(tread, i * rise);
  }
  return terrain;
}

Terrain Terrain::ramp(double start, double slope, double length, double landing) {
  Terrain terrain;
  const double top = slope * length;
  terrain.strips_ = {{start, start + length, 0, slope},
                     {start + length, start + length + landing, top, 0},
                     {start + length + landing, start + 2 * length + landing, top, -slope}};
  return terrain;
}

Terrain& Terrain::then(const Terrain& next) {
  strips_.insert(strips_.end(), next.strips_.begin(), next.strips_.end());
  return *this;
}

const Terrain::Strip* Terrain::at(double x) const {
  for (const Strip& strip : strips_) {
    if (x >= strip.from && x < strip.to) {
      return &strip;
    }
  }
  return nullptr;
}

double Terrain::height(double x) const {
  const Strip* strip = at(x);
  return strip ? strip->heightAt(x) : 0;
}

Matrix3d Terrain::tilt(double x) const {
  const Strip* strip = at(x);
  return Eigen::AngleAxisd(strip ? -std::atan(strip->slope) : 0, Vector3d::UnitY())
      .toRotationMatrix();
}

double Terrain::highestBetween(double a, double b) const {
  if (a > b) {
    std::swap(a, b);
  }
  double highest = std::max(height(a), height(b));
  for (const Strip& strip : strips_) {
    if (strip.to > a && strip.from < b) {
      highest = std::max({highest, strip.heightAt(std::max(a, strip.from)),
                          strip.heightAt(std::min(b, strip.to))});
    }
  }
  return highest;
}

double Terrain::nearestFlatSpot(double x, double half_length, bool level_only) const {
  if (strips_.empty()) {
    return x;
  }
  double best = x;
  double distance = std::numeric_limits<double>::infinity();
  const auto offer = [&](double from, double to) {
    if (to - from < 2 * half_length) {
      return;
    }
    const double spot = std::clamp(x, from + half_length, to - half_length);
    if (std::abs(spot - x) < distance) {
      distance = std::abs(spot - x);
      best = spot;
    }
  };
  double level_from = -kPlateau;
  for (const Strip& strip : strips_) {
    if (strip.from > level_from) {
      offer(level_from, strip.from);
    }
    if (!level_only || strip.slope == 0) {
      offer(strip.from, strip.to);
    }
    level_from = strip.to;
  }
  offer(level_from, level_from + kPlateau);
  return best;
}

mjModel* loadWorld(const char* robot_file, const Terrain& terrain, const BoxLoad& box, char* error,
                   int error_size) {
  mjSpec* spec = mj_parseXML(robot_file, nullptr, error, error_size);
  if (!spec) {
    return nullptr;
  }
  for (size_t i = 0; i < terrain.strips().size(); ++i) {
    addStrip(spec, terrain.strips()[i], int(i));
  }
  if (box.mass > 0) {
    mjModel* bare = mj_loadXML(robot_file, nullptr, error, error_size);
    if (!bare) {
      return mj_deleteSpec(spec), nullptr;
    }
    addBox(spec, RobotModel(bare), box);
    mj_deleteModel(bare);
  }
  mjModel* model = mj_compile(spec, nullptr);
  if (!model) {
    std::snprintf(error, error_size, "%s", mjs_getError(spec));
  }
  mj_deleteSpec(spec);
  return model;
}

}  // namespace humanoid
