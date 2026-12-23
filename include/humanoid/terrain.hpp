#pragma once
#include <vector>

#include "humanoid/robot_model.hpp"

namespace humanoid {

// The ground as a chain of flat or sloped strips along x. Outside them it is flat at height 0.
class Terrain {
 public:
  struct Strip {
    double from, to;       // m along x
    double height, slope;  // m at `from`, and rise per meter
    double heightAt(double x) const { return height + slope * (x - from); }
  };

  static Terrain stairs(double start, double rise, double tread, int count, double landing);
  static Terrain ramp(double start, double slope, double length, double landing);
  // Joins another terrain after this one, so a course can hold both.
  Terrain& then(const Terrain& next);

  double height(double x) const;
  Matrix3d tilt(double x) const;  // rotation that lays a level sole on the ground at x
  double highestBetween(double a, double b) const;
  // The nearest x at which a sole reaching `half_length` to each side rests on one strip, or only
  // on one without a slope.
  double nearestFlatSpot(double x, double half_length, bool level_only = false) const;

  const std::vector<Strip>& strips() const { return strips_; }
  bool level() const { return strips_.empty(); }
  double end() const { return strips_.empty() ? 0 : strips_.back().to; }

 private:
  const Strip* at(double x) const;
  std::vector<Strip> strips_;
};

struct BoxLoad {
  double mass = 0;
};

constexpr double kBoxDepth = 0.30, kBoxWidth = 0.32, kBoxHeight = 0.25;  // m

// The published robot standing on `terrain`, holding a box between its hands when its mass is above
// zero.
mjModel* loadWorld(const char* robot_file, const Terrain& terrain, const BoxLoad& box, char* error,
                   int error_size);

}  // namespace humanoid
