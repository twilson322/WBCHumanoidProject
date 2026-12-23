#include "humanoid/step_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace humanoid {
namespace {
constexpr double kGravity = 9.81;
constexpr int kPreviewSteps = 4;
constexpr double kSoleMargin = 0.012;

Vector2d rotate(double yaw, const Vector2d& v) {
  return Eigen::Rotation2Dd(yaw) * v;
}
double sideSign(Side side) {
  return side == kLeft ? 1.0 : -1.0;
}

// DCM at the start of a segment, given the DCM at its end.
Vector2d dcmBefore(const ZmpSegment& zmp, const Vector2d& dcm_end, double omega) {
  if (zmp.duration <= 1e-9) {
    return dcm_end;
  }
  const Vector2d lead = (zmp.end - zmp.start) / (zmp.duration * omega);
  return zmp.start + lead + std::exp(-omega * zmp.duration) * (dcm_end - zmp.end - lead);
}

double cross(const Vector2d& a, const Vector2d& b) {
  return a.x() * b.y() - a.y() * b.x();
}

std::vector<Vector2d> convexHull(std::vector<Vector2d> points) {
  std::sort(points.begin(), points.end(), [](const Vector2d& a, const Vector2d& b) {
    return a.x() != b.x() ? a.x() < b.x() : a.y() < b.y();
  });
  std::vector<Vector2d> hull(2 * points.size());
  size_t count = 0;
  for (const auto& p : points) {
    while (count >= 2 && cross(hull[count - 1] - hull[count - 2], p - hull[count - 2]) <= 0) {
      --count;
    }
    hull[count++] = p;
  }
  const size_t lower = count + 1;
  for (size_t i = points.size() - 1; i-- > 0;) {
    while (count >= lower &&
           cross(hull[count - 1] - hull[count - 2], points[i] - hull[count - 2]) <= 0) {
      --count;
    }
    hull[count++] = points[i];
  }
  hull.resize(count - 1);
  return hull;
}
}  // namespace

Vector2d projectOntoFeet(const Vector2d& point, const std::vector<FootPose>& feet, double margin) {
  std::vector<Vector2d> corners;
  for (const auto& foot : feet) {
    for (double sx : {-1.0, 1.0}) {
      for (double sy : {-1.0, 1.0}) {
        corners.push_back(foot.position.head<2>() +
                          rotate(foot.yaw, {sx * (RobotModel::kSoleHalfLength - margin),
                                            sy * (RobotModel::kSoleHalfWidth - margin)}));
      }
    }
  }
  const auto hull = convexHull(corners);
  bool inside = true;
  double best = std::numeric_limits<double>::infinity();
  Vector2d nearest = point;
  for (size_t i = 0; i < hull.size(); ++i) {
    const Vector2d a = hull[i];
    const Vector2d edge = hull[(i + 1) % hull.size()] - a;
    if (cross(edge, point - a) < 0) {
      inside = false;
    }
    const Vector2d candidate =
        a + std::clamp((point - a).dot(edge) / edge.squaredNorm(), 0.0, 1.0) * edge;
    const double distance = (candidate - point).squaredNorm();
    if (distance < best) {
      best = distance;
      nearest = candidate;
    }
  }
  return inside ? point : nearest;
}

void StepPlanner::reset(const FootPose& left, const FootPose& right) {
  previous_ = left;
  support_ = right;
  stance_ = kRight;
  heading_ = 0.5 * (left.yaw + right.yaw);
  phase_ = Phase::kStand;
  steps_ = 0;
  ground_ = 0.5 * (left.position.z() + right.position.z());
  ground_velocity_ = 0;
}

// Moves a foothold off the edge of a stair and lays it on the ground there.
FootPose StepPlanner::settle(FootPose foothold) const {
  if (terrain_.level()) {
    return foothold;
  }
  const double reach = RobotModel::kSoleHalfLength * std::abs(std::cos(foothold.yaw)) +
                       RobotModel::kSoleHalfWidth * std::abs(std::sin(foothold.yaw)) +
                       gait_.edge_margin;
  foothold.position.x() =
      terrain_.nearestFlatSpot(foothold.position.x() - map_offset_.x(), reach) + map_offset_.x();
  foothold.position.z() = groundHeight(foothold.position.x());
  return foothold;
}

// The body rises onto a step while standing on it and sinks before stepping down, so the next foot
// can always reach.
void StepPlanner::trackGround(double dt, const std::array<FootPose, 2>& soles) {
  constexpr double kBandwidth = 10;  // rad/s
  double wanted = 0.5 * (soles[0].position.z() + soles[1].position.z());
  if (phase_ != Phase::kStand) {
    const double drop = std::max(support_.position.z() - target_.position.z(), 0.0);
    const double sunk = phase_ == Phase::kSingleSupport
                            ? std::clamp((swing_phase_ - gait_.sink_from) / 0.4, 0.0, 1.0)
                            : 0;
    wanted = support_.position.z() - gait_.sink_share * sunk * drop;
  }
  ground_acceleration_ =
      kBandwidth * kBandwidth * (wanted - ground_) - 2 * kBandwidth * ground_velocity_;
  ground_velocity_ += dt * ground_acceleration_;
  ground_ += dt * ground_velocity_;
}

FootPose StepPlanner::nominalNext(const FootPose& stance, Side stance_side) const {
  const double period = gait_.double_support + single_support_;
  const double swing_sign = sideSign(other(stance_side));
  FootPose next;
  next.yaw = stance.yaw + command_.turn * period;
  // Sideways walking alternates a wide step and a narrow one, so the drift is added on both.
  const Vector2d step(command_.forward * period,
                      swing_sign * gait_.step_width + command_.sideways * period);
  next.position.head<2>() = stance.position.head<2>() + rotate(0.5 * (stance.yaw + next.yaw), step);
  next.position.z() = stance.position.z();
  return settle(next);
}

// Where the DCM should be when the swing foot lands, found by integrating backward through the
// steps that follow.
Vector2d StepPlanner::dcmAtTouchdown(const FootPose& foothold) const {
  std::vector<ZmpSegment> segments;
  FootPose from = support_;
  FootPose to = foothold;
  Side side = other(stance_);
  for (int i = 0; i < kPreviewSteps; ++i) {
    segments.push_back({from.position.head<2>(), to.position.head<2>(), gait_.double_support});
    segments.push_back({to.position.head<2>(), to.position.head<2>(), single_support_});
    from = to;
    to = nominalNext(from, side);
    side = other(side);
  }
  Vector2d dcm = 0.5 * (from.position + to.position).head<2>();
  for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
    dcm = dcmBefore(*it, dcm, omega_);
  }
  return dcm;
}

Vector2d StepPlanner::dcmReference(const FootPose& foothold, Vector2d* zmp_now) const {
  const Vector2d support = support_.position.head<2>();
  Vector2d dcm = dcmAtTouchdown(foothold);
  if (phase_ == Phase::kSingleSupport) {
    *zmp_now = support;
    return dcmBefore({support, support, swing_left_}, dcm, omega_);
  }
  const Vector2d start = steps_since_stop_ == 0
                             ? Vector2d(0.5 * (previous_.position + support_.position).head<2>())
                             : Vector2d(previous_.position.head<2>());
  const double share = std::min(transfer_time_ / transfer_duration_, 1.0);
  *zmp_now = start + share * (support - start);
  dcm = dcmBefore({support, support, single_support_}, dcm, omega_);
  return dcmBefore({*zmp_now, support, transfer_duration_ - transfer_time_}, dcm, omega_);
}

Vector2d StepPlanner::clampToReach(const Vector2d& foothold) const {
  Vector2d step = rotate(-support_.yaw, foothold - support_.position.head<2>());
  const double sign = sideSign(other(stance_));
  step.x() = std::clamp(step.x(), -0.8 * gait_.max_forward_step, gait_.max_forward_step);
  step.y() = sign * std::clamp(sign * step.y(), gait_.min_width, gait_.max_width);
  return support_.position.head<2>() + rotate(support_.yaw, step);
}

// Picks where and when the swing foot lands. An error in the DCM grows as e^(w t) until touchdown,
// so for each landing time this predicts the foothold that would absorb it, less what the ankles
// can remove meanwhile. The best landing is within reach, close to the nominal foothold and close
// to the nominal rhythm, in that order.
void StepPlanner::chooseLanding(const FootPose& nominal, const Vector2d& dcm,
                                const Vector2d& swing_foot) {
  constexpr int kCandidates = 15;
  constexpr double kMissWeight = 100;
  constexpr double kShiftWeight = 1;
  const Vector2d pivot = rotate(heading_, {pivot_, 0});
  const Vector2d support = support_.position.head<2>() + pivot;
  const Vector2d wanted = dcmAtTouchdown(nominal) + pivot;
  const double relaxed = (1 - swing_phase_) * single_support_;
  const double quickest = (1 - swing_phase_) * gait_.quickest_swing;
  double best = std::numeric_limits<double>::infinity();
  target_ = nominal;
  for (int i = 0; i < kCandidates; ++i) {
    const double left = relaxed + (quickest - relaxed) * i / (kCandidates - 1);
    const double growth = std::exp(omega_ * left);
    Vector2d shift = rotate(-support_.yaw, support + growth * (dcm - support) - wanted);
    const Vector2d ankles = (growth - 1) * Vector2d(gait_.ankle_reserve_x, gait_.ankle_reserve_y);
    shift -= shift.cwiseMax(-ankles).cwiseMin(ankles);
    const Vector2d ideal = nominal.position.head<2>() + rotate(support_.yaw, shift);
    FootPose landing = nominal;
    landing.position.head<2>() = clampToReach(ideal);
    landing = settle(landing);
    const Vector2d reachable = landing.position.head<2>();
    const double needed =
        std::min(gait_.swing_agility * std::sqrt((reachable - swing_foot).norm()), relaxed);
    if (left < needed && i > 0) {
      continue;
    }
    const double cost = kMissWeight * (ideal - reachable).squaredNorm() +
                        kShiftWeight * (reachable - nominal.position.head<2>()).squaredNorm() +
                        gait_.rhythm_weight * (relaxed - left) * (relaxed - left);
    if (cost < best) {
      best = cost;
      target_ = landing;
      swing_left_ = left;
    }
  }
}

// The planned pendulum pivots about the ZMP. The robot's swinging legs, an unexpected load or a
// slope move that pivot, and planning about the wrong one costs speed on every step. Over one step,
// the velocity gained tells where the pivot was: dv = w^2 (com - pivot) dt.
void StepPlanner::learnPivot(const Vector2d& com_velocity) {
  constexpr double kMaxPivot = 0.09;
  constexpr double kDisturbed = 0.12;  // m
  if (steps_since_stop_ > 1) {
    const Vector2d gained = (com_velocity - entry_velocity_) / (omega_ * omega_);
    const double seen = rotate(-heading_, (lever_sum_ - gained) / step_time_).x();
    // Larger readings are pushes, which the footholds answer instead.
    if (std::abs(seen - pivot_) < kDisturbed) {
      pivot_ = std::clamp(pivot_ + gait_.pivot_gain * (seen - pivot_), -kMaxPivot, kMaxPivot);
    }
  }
  entry_velocity_ = com_velocity;
  lever_sum_.setZero();
  step_time_ = 0;
}

void StepPlanner::beginStep(Side stance_side, const std::array<FootPose, 2>& soles,
                            const Vector2d& dcm) {
  stance_ = stance_side;
  support_ = soles[stance_side];
  previous_ = soles[other(stance_side)];
  target_ = nominalNext(support_, stance_side);
  phase_ = Phase::kDoubleSupport;
  const bool uneven = std::abs(target_.position.z() - support_.position.z()) > 0.03 ||
                      std::abs(previous_.position.z() - support_.position.z()) > 0.03;
  single_support_ = uneven ? gait_.uneven_single_support : gait_.single_support;
  transfer_time_ = 0;
  transfer_duration_ = gait_.double_support;
  if (steps_since_stop_ > 0) {
    // After a push, shift weight sooner: about 5 cm of error calls for the quickest transfer.
    Vector2d unused;
    const double urgency = std::clamp(
        (dcm - dcmReference(target_, &unused) - rotate(heading_, {pivot_, 0})).norm() / 0.05 - 0.6,
        0.0, 1.0);
    transfer_duration_ += urgency * (gait_.quickest_transfer - gait_.double_support);
  }
}

PlannerOutput StepPlanner::update(double dt, const Vector2d& com, const Vector2d& com_velocity,
                                  double com_height, const std::array<FootPose, 2>& soles,
                                  const std::array<bool, 2>& sole_loaded) {
  omega_ = std::sqrt(kGravity / std::max(com_height, 0.5));
  PlannerOutput out;
  out.dcm = com + com_velocity / omega_;
  const double period = gait_.double_support + single_support_;
  if (terrain_.level()) {
    map_offset_.z() = support_.position.z();
  }

  if (phase_ == Phase::kStand && walk_requested_) {
    steps_since_stop_ = 0;
    pivot_ = 0;
    lever_sum_.setZero();
    step_time_ = 0;
    beginStep(kRight, soles, out.dcm);
  } else if (phase_ == Phase::kDoubleSupport) {
    transfer_time_ += dt;
    if (transfer_time_ >= transfer_duration_) {
      phase_ = Phase::kSingleSupport;
      swing_phase_ = swing_overtime_ = 0;
      swing_left_ = single_support_;
    }
  } else if (phase_ == Phase::kSingleSupport) {
    if (swing_phase_ < 1) {
      swing_phase_ = swing_left_ > dt ? swing_phase_ + dt * (1 - swing_phase_) / swing_left_ : 1;
    } else {
      swing_overtime_ += dt;
    }
    const Side landing = other(stance_);
    const double height = soles[landing].position.z() - groundHeight(soles[landing].position.x());
    const bool landed =
        swing_phase_ > 0.5 && sole_loaded[landing] &&
        (height < 0.5 * gait_.clearance || (!terrain_.level() && swing_overtime_ > 0.02));
    if (landed || swing_overtime_ > 0.3) {
      ++steps_;
      ++steps_since_stop_;
      learnPivot(com_velocity);
      heading_ = soles[landing].yaw + 0.5 * command_.turn * period;
      const bool settled = (com_velocity.norm() < 0.35);
      if (!walk_requested_ && settled) {
        phase_ = Phase::kStand;
      } else {
        beginStep(landing, soles, out.dcm);
      }
    }
  }

  const Side swing = other(stance_);
  Vector2d zmp_reference;
  std::vector<FootPose> supports = {soles[0], soles[1]};
  if (phase_ == Phase::kStand) {
    zmp_reference = 0.5 * (soles[0].position + soles[1].position).head<2>();
    out.dcm_reference = zmp_reference;
    heading_ = 0.5 * (soles[0].yaw + soles[1].yaw);
  } else {
    const FootPose nominal = nominalNext(support_, stance_);
    target_ = nominal;
    if (phase_ == Phase::kSingleSupport) {
      chooseLanding(nominal, out.dcm, soles[swing].position.head<2>());
      supports = {soles[stance_]};
      out.in_contact[swing] = false;
      out.swinging = true;
      out.swing = swing;
      out.swing_phase = swing_phase_;
      out.swing_rate = swing_phase_ < 1 ? (1 - swing_phase_) / std::max(swing_left_, dt) : 0;
      out.swing_overtime = swing_overtime_;
      out.foothold = target_;
    } else {
      out.load_share[swing] = 1 - std::min(transfer_time_ / transfer_duration_, 1.0);
    }
    out.dcm_reference = dcmReference(target_, &zmp_reference) + rotate(heading_, {pivot_, 0});
  }

  const Vector2d zmp_wanted = zmp_reference + (1 + gait_.dcm_gain) * (out.dcm - out.dcm_reference);
  out.zmp = projectOntoFeet(zmp_wanted, supports, kSoleMargin);
  out.com_acceleration = omega_ * omega_ * (com - out.zmp);
  lever_sum_ += dt * (com - out.zmp);
  step_time_ += dt;
  trackGround(dt, soles);
  out.ground = ground_;
  out.ground_velocity = ground_velocity_;
  out.ground_acceleration = ground_acceleration_;
  out.foothold_tilt = terrain_.tilt(target_.position.x() - map_offset_.x());
  out.heading = heading_;
  return out;
}

}  // namespace humanoid
