// Runs one scenario and prints what happened. Example: walk --speed 0.6 --push-y 400 --weak l_knee_fe 0.5
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "humanoid/scenario.hpp"

using namespace humanoid;

int main(int argc, char** argv) {
  Scenario scenario;
  scenario.command.forward = 0.4;
  BoxLoad box;
  Policy policy;
  Push push;
  push.start = 4;
  for (int i = 1; i < argc; ++i) {
    const auto is = [&](const char* flag) { return std::strcmp(argv[i], flag) == 0; };
    const auto number = [&] { return i + 1 < argc ? std::atof(argv[++i]) : 0.0; };
    if (is("--speed")) scenario.command.forward = number();
    else if (is("--side")) scenario.command.sideways = number();
    else if (is("--turn")) scenario.command.turn = number();
    else if (is("--seconds")) scenario.duration = number();
    else if (is("--push-x")) push.force.x() = number();
    else if (is("--push-y")) push.force.y() = number();
    else if (is("--payload")) scenario.plant.payload = number();
    else if (is("--friction")) scenario.plant.floor_friction = number();
    else if (is("--seed")) scenario.plant.seed = static_cast<unsigned>(number());
    else if (is("--noise")) scenario.plant.sensor_noise = number();
    else if (is("--stairs") && i + 2 < argc) {
      const double rise = number();
      scenario.plant.terrain = Terrain::stairs(1.2, rise, number(), 5, 1.2);
    } else if (is("--slope")) scenario.plant.terrain = Terrain::ramp(1.2, std::tan(number() * M_PI / 180), 2.5, 1.2);
    else if (is("--box")) box.mass = number();
    else if (is("--policy") && i + 1 < argc) policy = Policy::load(argv[++i]), scenario.policy = &policy;
    else if (is("--unweighed")) scenario.weighs_box = false;
    else if (is("--exact-state")) scenario.use_estimator = false;
    else if (is("--ignore-faults")) scenario.respond_to_faults = false;
    else if (is("--weak") && i + 2 < argc) {
      const char* joint = argv[++i];
      scenario.motor_faults.push_back({joint, 4, number()});
    } else return std::fprintf(stderr, "unknown option %s\n", argv[i]), 1;
  }
  scenario.pushes.push_back(push);

  char error[500];
  scenario.holds_box = box.mass > 0;
  if (scenario.holds_box) scenario.walk_from = 1.5;
  mjModel* model = mj_loadXML("model/apollo.xml", nullptr, error, sizeof error);
  mjModel* world = loadWorld("model/apollo.xml", scenario.plant.terrain, box, error, sizeof error);
  scenario.world = world;
  if (!model || !world) return std::fprintf(stderr, "%s\n", error), 1;
  const Outcome o = runScenario(model, scenario);
  std::printf("%s after %d steps, %.2f m/s%s\n", o.fell ? "Fell" : "Stayed up", o.steps, o.mean_speed,
              o.fell ? (" at " + std::to_string(o.fell_at) + " s").c_str() : "");
  std::printf("velocity estimate error %.3f m/s, tilt error %.4f rad, control tick %.3f ms (worst %.3f), %d failed solves\n",
              o.velocity_error, o.tilt_error, o.mean_tick, o.worst_tick, o.failed_solves);
  std::printf("reached x = %.2f m, %d riser hits, load read as %.1f kg\n", o.furthest, o.stumbles, o.weighed);
  for (const auto& fault : o.faults)
    std::printf("%s delivers %.0f%% of its torque, found at %.3f s\n", mj_id2name(model, mjOBJ_ACTUATOR, fault.joint),
                100 * fault.strength, fault.detected_at);
  mj_deleteModel(world);
  mj_deleteModel(model);
}
