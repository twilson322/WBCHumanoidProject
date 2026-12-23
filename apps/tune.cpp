// Scores one set of controller settings: speed tracking, and the push each direction and moment in
// the step tolerates. Settings are given as key=value. tools/tune.py searches over them.
#include <atomic>
#include <cstdio>
#include <map>
#include <thread>

#include "humanoid/scenario.hpp"

using namespace humanoid;

namespace {
bool walks_only = false;
constexpr int kDirections = 8, kMoments = 3;
constexpr double kPushSeconds = 0.1;
constexpr double kSpeeds[] = {0.0, 0.4, 0.7, 1.0};

Scenario fromSettings(int count, char** settings) {
  Scenario scenario;
  GaitParameters& g = scenario.gait;
  WholeBodyWeights& w = scenario.weights;
  const std::map<std::string, double*> known = {{"double_support", &g.double_support},
                                                {"single_support", &g.single_support},
                                                {"step_width", &g.step_width},
                                                {"com_height", &g.com_height},
                                                {"clearance", &g.clearance},
                                                {"pivot_gain", &g.pivot_gain},
                                                {"forward_arrival", &g.forward_arrival},
                                                {"sideways_arrival", &g.sideways_arrival},
                                                {"dcm_gain", &g.dcm_gain},
                                                {"ankle_reserve_x", &g.ankle_reserve_x},
                                                {"ankle_reserve_y", &g.ankle_reserve_y},
                                                {"quickest_swing", &g.quickest_swing},
                                                {"quickest_transfer", &g.quickest_transfer},
                                                {"swing_agility", &g.swing_agility},
                                                {"rhythm_weight", &g.rhythm_weight},
                                                {"min_width", &g.min_width},
                                                {"max_width", &g.max_width},
                                                {"max_forward_step", &g.max_forward_step},
                                                {"w_com", &w.com},
                                                {"w_height", &w.com_height},
                                                {"w_pelvis", &w.pelvis},
                                                {"w_yaw", &w.pelvis_yaw},
                                                {"w_swing_height", &w.swing_height},
                                                {"w_swing", &w.swing_linear},
                                                {"w_swing_angle", &w.swing_angular},
                                                {"w_waist", &w.waist},
                                                {"w_arms", &w.arms}};
  for (int i = 0; i < count; ++i) {
    const std::string setting = settings[i];
    if (setting == "walks_only") {
      walks_only = true;
      continue;
    }
    const size_t split = setting.find('=');
    const auto match = known.find(setting.substr(0, split));
    if (split == setting.npos || match == known.end()) {
      throw std::runtime_error("unknown setting " + setting);
    }
    *match->second = std::stod(setting.substr(split + 1));
  }
  return scenario;
}
}  // namespace

int main(int argc, char** argv) {
  char error[500];
  mjModel* model = mj_loadXML("model/apollo.xml", nullptr, error, sizeof error);
  if (!model) {
    return std::fprintf(stderr, "%s\n", error), 1;
  }
  const Scenario base = fromSettings(argc - 1, argv + 1);

  Outcome walks[std::size(kSpeeds)];
  double impulse[kDirections * kMoments] = {};
  std::atomic<int> next{0};
  const int jobs = int(std::size(kSpeeds)) + (walks_only ? 0 : kDirections * kMoments);
  const auto work = [&] {
    for (int job; (job = next++) < jobs;) {
      Scenario scenario = base;
      if (job < int(std::size(kSpeeds))) {
        scenario.duration = 9;
        scenario.command.forward = kSpeeds[job];
        walks[job] = runScenario(model, scenario);
        continue;
      }
      const int push = job - int(std::size(kSpeeds));
      const double angle = push % kDirections * M_PI / 4;
      scenario.command.forward = 0.4;
      const double start = 3 + push / kDirections * 0.41;
      scenario.duration = start + 3;
      double held = 0;
      double fell = 900;
      for (int split = 0; split < 5; ++split) {
        const double force = 0.5 * (held + fell);
        scenario.pushes = {
            {start, kPushSeconds, force * Vector3d(std::cos(angle), std::sin(angle), 0)}};
        (runScenario(model, scenario).fell ? fell : held) = force;
      }
      impulse[push] = held * kPushSeconds;
    }
  };
  std::thread helper(work);
  work();
  helper.join();

  std::printf("{\"walks\": [");
  for (size_t i = 0; i < std::size(kSpeeds); ++i) {
    std::printf("%s[%.1f, %.3f, %d]", i ? ", " : "", kSpeeds[i], walks[i].mean_speed,
                walks[i].fell);
  }
  std::printf("], \"impulse\": [");
  for (int i = 0; i < kDirections * kMoments; ++i) {
    std::printf("%s%.1f", i ? ", " : "", impulse[i]);
  }
  std::printf("]}\n");
  mj_deleteModel(model);
}
