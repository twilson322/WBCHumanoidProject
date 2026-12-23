// Runs one scenario and prints what happened. Example: walk --speed 0.6 --push-y 400 --weak
// l_knee_fe 0.5
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "humanoid/scenario.hpp"

using namespace humanoid;

namespace {
struct Run {
  Scenario scenario;
  BoxLoad box;
  Policy policy;
};

bool readOptions(int argc, char** argv, Run& run) {
  run.scenario.command.forward = 0.4;
  Push push;
  push.start = 4;
  for (int argument = 1; argument < argc; ++argument) {
    const auto is = [&](const char* flag) { return std::strcmp(argv[argument], flag) == 0; };
    const auto number = [&] { return argument + 1 < argc ? std::atof(argv[++argument]) : 0.0; };
    if (is("--speed")) {
      run.scenario.command.forward = number();
    } else if (is("--side")) {
      run.scenario.command.sideways = number();
    } else if (is("--turn")) {
      run.scenario.command.turn = number();
    } else if (is("--seconds")) {
      run.scenario.duration = number();
    } else if (is("--push-x")) {
      push.force.x() = number();
    } else if (is("--push-y")) {
      push.force.y() = number();
    } else if (is("--payload")) {
      run.scenario.plant.payload = number();
    } else if (is("--friction")) {
      run.scenario.plant.floor_friction = number();
    } else if (is("--seed")) {
      run.scenario.plant.seed = static_cast<unsigned>(number());
    } else if (is("--noise")) {
      run.scenario.plant.sensor_noise = number();
    } else if (is("--stairs") && argument + 2 < argc) {
      const double rise = number();
      run.scenario.plant.terrain = Terrain::stairs(1.2, rise, number(), 5, 1.2);
    } else if (is("--slope")) {
      run.scenario.plant.terrain = Terrain::ramp(1.2, std::tan(number() * M_PI / 180), 2.5, 1.2);
    } else if (is("--box")) {
      run.box.mass = number();
    } else if (is("--policy") && argument + 1 < argc) {
      run.policy = Policy::load(argv[++argument]);
      run.scenario.policy = &run.policy;
    } else if (is("--network") && argument + 1 < argc) {
      run.scenario.network = argv[++argument];
    } else if (is("--unweighed")) {
      run.scenario.weighs_box = false;
    } else if (is("--exact-state")) {
      run.scenario.use_estimator = false;
    } else if (is("--ignore-faults")) {
      run.scenario.respond_to_faults = false;
    } else if (is("--weak") && argument + 2 < argc) {
      const char* joint = argv[++argument];
      run.scenario.motor_faults.push_back({joint, 4, number()});
    } else {
      std::fprintf(stderr, "unknown option %s\n", argv[argument]);
      return false;
    }
  }
  run.scenario.pushes.push_back(push);
  run.scenario.holds_box = run.box.mass > 0;
  if (run.scenario.holds_box) {
    run.scenario.walk_from = 1.5;
  }
  return true;
}

void report(const mjModel* model, const Outcome& outcome) {
  std::printf("%s after %d steps, %.2f m/s%s\n", outcome.fell ? "Fell" : "Stayed up", outcome.steps,
              outcome.mean_speed,
              outcome.fell ? (" at " + std::to_string(outcome.fell_at) + " s").c_str() : "");
  std::printf(
      "velocity estimate error %.3f m/s, tilt error %.4f rad, control tick %.3f ms (worst %.3f), "
      "%d failed solves\n",
      outcome.velocity_error, outcome.tilt_error, outcome.mean_tick, outcome.worst_tick,
      outcome.failed_solves);
  std::printf("reached x = %.2f m, %d riser hits, load read as %.1f kg\n", outcome.furthest,
              outcome.stumbles, outcome.weighed);
  for (const auto& fault : outcome.faults) {
    std::printf("%s delivers %.0f%% of its torque, found at %.3f s\n",
                mj_id2name(model, mjOBJ_ACTUATOR, fault.joint), 100 * fault.strength,
                fault.detected_at);
  }
}
}  // namespace

int main(int argc, char** argv) {
  Run run;
  if (!readOptions(argc, argv, run)) {
    return 1;
  }
  char error[500];
  mjModel* model = mj_loadXML("model/apollo.xml", nullptr, error, sizeof error);
  mjModel* world =
      loadWorld("model/apollo.xml", run.scenario.plant.terrain, run.box, error, sizeof error);
  run.scenario.world = world;
  if (!model || !world) {
    std::fprintf(stderr, "%s\n", error);
    return 1;
  }
  const Outcome outcome = runScenario(model, run.scenario);
  report(model, outcome);
  mj_deleteModel(world);
  mj_deleteModel(model);
}
