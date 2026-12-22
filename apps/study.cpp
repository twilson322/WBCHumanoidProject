// Runs one of the published studies and writes its raw results as JSON. See tools/export_web_data.py for the figures.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#include "humanoid/scenario.hpp"

using namespace humanoid;

namespace {
constexpr double kPushSeconds = 0.1;
const char* const kLegJoints[] = {"hip_ie", "hip_aa", "hip_fe", "knee_fe", "ankle_ie", "ankle_pd"};

template <typename Job>
void inParallel(int count, const Job& job) {
  std::atomic<int> next{0};
  const auto work = [&] { for (int i; (i = next++) < count;) job(i); };
  std::vector<std::thread> threads;
  for (unsigned i = 1; i < std::max(1u, std::thread::hardware_concurrency()); ++i) threads.emplace_back(work);
  work();
  for (auto& thread : threads) thread.join();
}

std::string join(const std::vector<std::string>& rows) {
  std::string out = "[\n";
  for (size_t i = 0; i < rows.size(); ++i) out += "  " + rows[i] + (i + 1 < rows.size() ? ",\n" : "\n");
  return out + "]\n";
}

std::string describe(const mjModel* model, const Outcome& o) {
  std::ostringstream out;
  out << "\"fell\": " << (o.fell ? "true" : "false") << ", \"fell_at\": " << o.fell_at << ", \"speed\": " << o.mean_speed
      << ", \"distance\": " << o.distance << ", \"steps\": " << o.steps << ", \"velocity_error\": " << o.velocity_error
      << ", \"tilt_error\": " << o.tilt_error << ", \"mean_tick_ms\": " << o.mean_tick << ", \"worst_tick_ms\": "
      << o.worst_tick << ", \"failed_solves\": " << o.failed_solves << ", \"faults\": [";
  for (size_t i = 0; i < o.faults.size(); ++i)
    out << (i ? ", " : "") << "{\"joint\": \"" << mj_id2name(model, mjOBJ_ACTUATOR, o.faults[i].joint)
        << "\", \"strength\": " << o.faults[i].strength << ", \"at\": " << o.faults[i].detected_at << "}";
  out << "]";
  return out.str();
}

// How fast it walks against how fast it is told to.
std::string speeds(const mjModel* model) {
  const double commands[] = {-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2};
  std::vector<std::string> rows(std::size(commands));
  inParallel(rows.size(), [&](int i) {
    Scenario s;
    s.duration = 15;
    s.command.forward = commands[i];
    std::ostringstream row;
    row << "{\"command\": " << commands[i] << ", " << describe(model, runScenario(model, s)) << "}";
    rows[i] = row.str();
  });
  return join(rows);
}

// The largest push survived in each direction, at several moments in the step.
std::string pushes(const mjModel* model) {
  constexpr int kDirections = 16, kMoments = 6;
  std::vector<std::string> rows(kDirections * kMoments);
  inParallel(rows.size(), [&](int i) {
    Scenario s;
    const double angle = i % kDirections * 2 * M_PI / kDirections;
    const double start = 4 + i / kDirections * 0.19;
    s.command.forward = 0.4;
    s.duration = start + 4;
    double held = 0, fell = 1200;
    while (fell - held > 15) {
      const double force = 0.5 * (held + fell);
      s.pushes = {{start, kPushSeconds, force * Vector3d(std::cos(angle), std::sin(angle), 0)}};
      (runScenario(model, s).fell ? fell : held) = force;
    }
    std::ostringstream row;
    row << "{\"angle\": " << angle << ", \"start\": " << start << ", \"impulse\": " << held * kPushSeconds << "}";
    rows[i] = row.str();
  });
  return join(rows);
}

// Each leg motor in turn drops to a share of its strength while walking, with and without the fault response.
std::string faults(const mjModel* model) {
  const double strengths[] = {0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0};
  constexpr int kSeeds = 4;
  const int count = std::size(kLegJoints) * std::size(strengths) * 2 * kSeeds;
  std::vector<std::string> rows(count);
  inParallel(count, [&](int i) {
    const int seed = i % kSeeds, respond = i / kSeeds % 2;
    const double strength = strengths[i / (2 * kSeeds) % std::size(strengths)];
    const std::string joint = std::string(seed % 2 ? "r_" : "l_") + kLegJoints[i / (2 * kSeeds * std::size(strengths))];
    Scenario s;
    s.duration = 14;
    s.command.forward = 0.6;
    s.plant.seed = 10 + seed;
    s.respond_to_faults = respond;
    s.motor_faults = {{joint, 5 + 0.17 * seed, strength}};
    std::ostringstream row;
    row << "{\"joint\": \"" << joint << "\", \"strength\": " << strength << ", \"start\": " << s.motor_faults[0].start
        << ", \"respond\": " << (respond ? "true" : "false") << ", " << describe(model, runScenario(model, s)) << "}";
    rows[i] = row.str();
  });
  return join(rows);
}

// Randomized walks: unknown payload, floor friction, sensor noise and bias, motor lag and two random pushes.
std::string randomized(const mjModel* model) {
  constexpr int kRuns = 200;
  std::vector<std::string> rows(kRuns);
  inParallel(kRuns, [&](int i) {
    std::mt19937 random(1000 + i);
    const auto between = [&](double low, double high) { return std::uniform_real_distribution<double>(low, high)(random); };
    Scenario s;
    s.duration = 20;
    s.command = {between(0, 0.7), between(-0.1, 0.1), between(-0.2, 0.2)};
    s.plant.payload = between(0, 10);
    s.plant.floor_friction = between(0.5, 1.0);
    s.plant.motor_lag = between(0.001, 0.004);
    s.plant.sensor_noise = between(0.5, 1.5);
    s.plant.seed = 1000 + i;
    double largest = 0;
    for (const double start : {between(5, 9), between(12, 15)}) {
      const double angle = between(0, 2 * M_PI), impulse = between(0, 25);
      largest = std::max(largest, impulse);
      s.pushes.push_back({start, kPushSeconds, impulse / kPushSeconds * Vector3d(std::cos(angle), std::sin(angle), 0)});
    }
    std::ostringstream row;
    row << "{\"run\": " << i << ", \"command\": " << s.command.forward << ", \"payload\": " << s.plant.payload
        << ", \"friction\": " << s.plant.floor_friction << ", \"impulse\": " << largest << ", "
        << describe(model, runScenario(model, s)) << "}";
    rows[i] = row.str();
  });
  return join(rows);
}

// One walk in which the left knee drops to 30% strength, sampled every 10 ms for the page's time plots.
std::string kneeTrace(const mjModel* model) {
  Scenario s;
  s.duration = 12;
  s.command.forward = 0.6;
  s.motor_faults = {{"l_knee_fe", 6, 0.3}};
  std::vector<std::string> rows;
  int tick = 0;
  const Outcome outcome = runScenario(model, s, [&](const Snapshot& now) {
    if (tick++ % 10) return;
    const int knee = now.controller.robot().joint("l_knee_fe");
    std::ostringstream row;
    row << "[" << now.time << ", " << now.monitor.strength(knee) << ", " << now.monitor.residual()[knee] << ", "
        << now.plant.appliedTorque()[knee] << ", " << now.controller.robot().comVelocity().head<2>().norm() << "]";
    rows.push_back(row.str());
  });
  return "{\"outcome\": {" + describe(model, outcome) +
         "},\n\"columns\": [\"time\", \"strength\", \"missing_torque\", \"commanded_torque\", \"speed\"],\n\"rows\": " +
         join(rows) + "}\n";
}
// How long each part of the control tick takes, on one core with nothing else running.
std::string timing(const mjModel* model) {
  Scenario s;
  s.duration = 20;
  s.command.forward = 0.6;
  std::vector<RobotState> states;
  int tick = 0;
  const Outcome o = runScenario(model, s, [&](const Snapshot& now) {
    if (tick++ % 10 == 0) states.push_back(now.estimate);
  });
  RobotModel robot(model);
  const auto begin = std::chrono::steady_clock::now();
  for (const RobotState& state : states) robot.update(state.q, state.v);
  const double dynamics =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / states.size();
  std::ostringstream out;
  out << "{\"mean\": " << o.mean_tick << ", \"slow\": " << o.slow_tick << ", \"worst\": " << o.worst_tick
      << ", \"estimator\": " << o.estimator_time << ", \"dynamics\": " << dynamics
      << ", \"planning_and_solving\": " << o.controller_time - dynamics << ", \"monitor\": " << o.monitor_time << "}\n";
  return out.str();
}
}  // namespace

int main(int argc, char** argv) {
  const std::pair<const char*, std::string (*)(const mjModel*)> studies[] = {
      {"speeds", speeds}, {"pushes", pushes}, {"faults", faults}, {"randomized", randomized}, {"knee_trace", kneeTrace}, {"timing", timing}};
  char error[500];
  mjModel* model = mj_loadXML("model/apollo.xml", nullptr, error, sizeof error);
  if (!model) return std::fprintf(stderr, "%s\n", error), 1;
  bool ran = false;
  for (const auto& [name, study] : studies) {
    if (argc > 1 && std::string(argv[1]) != name) continue;
    std::printf("%s\n", name);
    std::fflush(stdout);
    std::ofstream(std::string("results/") + name + ".json") << study(model);
    ran = true;
  }
  if (!ran) std::fprintf(stderr, "studies: speeds pushes faults randomized knee_trace timing\n");
  mj_deleteModel(model);
  return ran ? 0 : 1;
}
