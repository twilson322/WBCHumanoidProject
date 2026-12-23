// Runs one of the published studies and writes its raw results as JSON. See
// tools/export_web_data.py for the figures.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>

#include "humanoid/scenario.hpp"

using namespace humanoid;

namespace {
constexpr double kPushSeconds = 0.1;
const char* const kLegJoints[] = {"hip_ie", "hip_aa", "hip_fe", "knee_fe", "ankle_ie", "ankle_pd"};

// Set while a study runs with the learned policy instead of the model-based controller.
const Policy* walker = nullptr;

Scenario blank() {
  Scenario scenario;
  scenario.policy = walker;
  return scenario;
}

template <typename Job>
void inParallel(int count, const Job& job) {
  std::atomic<int> next{0};
  const auto work = [&] {
    for (int i; (i = next++) < count;) {
      job(i);
    }
  };
  std::vector<std::thread> threads;
  for (unsigned i = 1; i < std::max(1u, std::thread::hardware_concurrency()); ++i) {
    threads.emplace_back(work);
  }
  work();
  for (auto& thread : threads) {
    thread.join();
  }
}

std::string join(const std::vector<std::string>& rows) {
  std::string out = "[\n";
  for (size_t i = 0; i < rows.size(); ++i) {
    out += "  " + rows[i] + (i + 1 < rows.size() ? ",\n" : "\n");
  }
  return out + "]\n";
}

std::string describe(const mjModel* model, const Outcome& outcome) {
  std::ostringstream out;
  out << "\"fell\": " << (outcome.fell ? "true" : "false") << ", \"fell_at\": " << outcome.fell_at
      << ", \"speed\": " << outcome.mean_speed << ", \"distance\": " << outcome.distance
      << ", \"steps\": " << outcome.steps << ", \"velocity_error\": " << outcome.velocity_error
      << ", \"tilt_error\": " << outcome.tilt_error << ", \"mean_tick_ms\": " << outcome.mean_tick
      << ", \"worst_tick_ms\": " << outcome.worst_tick
      << ", \"failed_solves\": " << outcome.failed_solves << ", \"faults\": [";
  for (size_t i = 0; i < outcome.faults.size(); ++i) {
    out << (i ? ", " : "") << "{\"joint\": \""
        << mj_id2name(model, mjOBJ_ACTUATOR, outcome.faults[i].joint)
        << "\", \"strength\": " << outcome.faults[i].strength
        << ", \"at\": " << outcome.faults[i].detected_at << "}";
  }
  out << "]";
  return out.str();
}

// How fast it walks against how fast it is told to.
std::string speeds(const mjModel* model) {
  const double commands[] = {-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2};
  std::vector<std::string> rows(std::size(commands));
  inParallel(rows.size(), [&](int i) {
    Scenario scenario = blank();
    scenario.duration = 15;
    scenario.command.forward = commands[i];
    std::ostringstream row;
    row << "{\"command\": " << commands[i] << ", " << describe(model, runScenario(model, scenario))
        << "}";
    rows[i] = row.str();
  });
  return join(rows);
}

// The largest push survived in each direction, at several moments in the step.
std::string pushes(const mjModel* model) {
  constexpr int kDirections = 16;
  constexpr int kMoments = 6;
  std::vector<std::string> rows(kDirections * kMoments);
  inParallel(rows.size(), [&](int i) {
    Scenario scenario = blank();
    const double angle = i % kDirections * 2 * M_PI / kDirections;
    const double start = 4 + i / kDirections * 0.19;
    scenario.command.forward = 0.4;
    scenario.duration = start + 4;
    double held = 0;
    double fell = 1200;
    while (fell - held > 15) {
      const double force = 0.5 * (held + fell);
      scenario.pushes = {
          {start, kPushSeconds, force * Vector3d(std::cos(angle), std::sin(angle), 0)}};
      (runScenario(model, scenario).fell ? fell : held) = force;
    }
    std::ostringstream row;
    row << "{\"angle\": " << angle << ", \"start\": " << start
        << ", \"impulse\": " << held * kPushSeconds << "}";
    rows[i] = row.str();
  });
  return join(rows);
}

// Each leg motor in turn drops to a share of its strength while walking, with and without the fault
// response.
std::string faults(const mjModel* model) {
  const double strengths[] = {0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0};
  constexpr int kSeeds = 4;
  const int count = std::size(kLegJoints) * std::size(strengths) * 2 * kSeeds;
  std::vector<std::string> rows(count);
  inParallel(count, [&](int i) {
    const int seed = i % kSeeds;
    const int respond = i / kSeeds % 2;
    const double strength = strengths[i / (2 * kSeeds) % std::size(strengths)];
    const std::string joint =
        std::string(seed % 2 ? "r_" : "l_") + kLegJoints[i / (2 * kSeeds * std::size(strengths))];
    Scenario scenario = blank();
    scenario.duration = 14;
    scenario.command.forward = 0.6;
    scenario.plant.seed = 10 + seed;
    scenario.respond_to_faults = respond;
    scenario.motor_faults = {{joint, 5 + 0.17 * seed, strength}};
    std::ostringstream row;
    row << "{\"joint\": \"" << joint << "\", \"strength\": " << strength
        << ", \"start\": " << scenario.motor_faults[0].start
        << ", \"respond\": " << (respond ? "true" : "false") << ", "
        << describe(model, runScenario(model, scenario)) << "}";
    rows[i] = row.str();
  });
  return join(rows);
}

// Randomized walks: unknown payload, floor friction, sensor noise and bias, motor lag and two
// random pushes.
std::string randomized(const mjModel* model) {
  constexpr int kRuns = 200;
  std::vector<std::string> rows(kRuns);
  inParallel(kRuns, [&](int i) {
    std::mt19937 random(1000 + i);
    const auto between = [&](double low, double high) {
      return std::uniform_real_distribution<double>(low, high)(random);
    };
    Scenario scenario = blank();
    scenario.duration = 20;
    scenario.command = {between(0, 0.7), between(-0.1, 0.1), between(-0.2, 0.2)};
    scenario.plant.payload = between(0, 10);
    scenario.plant.floor_friction = between(0.5, 1.0);
    scenario.plant.motor_lag = between(0.001, 0.004);
    scenario.plant.sensor_noise = between(0.5, 1.5);
    scenario.plant.seed = 1000 + i;
    double largest = 0;
    for (const double start : {between(5, 9), between(12, 15)}) {
      const double angle = between(0, 2 * M_PI);
      const double impulse = between(0, 25);
      largest = std::max(largest, impulse);
      scenario.pushes.push_back(
          {start, kPushSeconds,
           impulse / kPushSeconds * Vector3d(std::cos(angle), std::sin(angle), 0)});
    }
    std::ostringstream row;
    row << "{\"run\": " << i << ", \"command\": " << scenario.command.forward
        << ", \"payload\": " << scenario.plant.payload
        << ", \"friction\": " << scenario.plant.floor_friction << ", \"impulse\": " << largest
        << ", " << describe(model, runScenario(model, scenario)) << "}";
    rows[i] = row.str();
  });
  return join(rows);
}

// One walk in which the left knee drops to 30% strength, sampled every 10 ms for the page's time
// plots.
std::string kneeTrace(const mjModel* model) {
  Scenario scenario;
  scenario.duration = 12;
  scenario.command.forward = 0.6;
  scenario.motor_faults = {{"l_knee_fe", 6, 0.3}};
  std::vector<std::string> rows;
  int tick = 0;
  const Outcome outcome = runScenario(model, scenario, [&](const Snapshot& now) {
    if (tick++ % 10) {
      return;
    }
    const int knee = now.controller.robot().joint("l_knee_fe");
    std::ostringstream row;
    row << "[" << now.time << ", " << now.monitor.strength(knee) << ", "
        << now.monitor.residual()[knee] << ", " << now.plant.appliedTorque()[knee] << ", "
        << now.controller.robot().comVelocity().head<2>().norm() << "]";
    rows.push_back(row.str());
  });
  return "{\"outcome\": {" + describe(model, outcome) +
         "},\n\"columns\": [\"time\", \"strength\", \"missing_torque\", \"commanded_torque\", "
         "\"speed\"],\n\"rows\": " +
         join(rows) + "}\n";
}

struct Course {
  std::string label;  // JSON fields that name this case
  Terrain terrain;
  double box = 0;
  double impulse = 0;  // Ns, given once at a random moment in a random direction
  bool weigh = true;
};

// Walks every course from several starting distances and with several sensor seeds.
std::string runCourses(const mjModel* model,
                       const std::vector<std::function<Course(double start)>>& courses, int runs) {
  constexpr double kSpeed = 0.5;
  constexpr double kFirstStart = 1.2;
  constexpr double kStartShift = 0.04;
  constexpr double kPastEnd = 0.8;
  std::vector<std::string> rows(courses.size() * runs);
  inParallel(rows.size(), [&](int i) {
    const int run = i % runs;
    const Course course = courses[i / runs](kFirstStart + kStartShift * (run % 12));
    Scenario scenario;
    scenario.command.forward = kSpeed;
    scenario.plant.seed = 1 + run;
    scenario.plant.terrain = course.terrain;
    scenario.holds_box = course.box > 0;
    scenario.weighs_box = course.weigh;
    if (scenario.holds_box) {
      scenario.walk_from = 1.5;
    }
    const double end = course.terrain.level() ? 5 : course.terrain.end();
    scenario.duration = scenario.walk_from + 2 + (end + kPastEnd) / kSpeed;
    if (course.impulse > 0) {
      std::mt19937 random(500 + run);
      const auto between = [&](double low, double high) {
        return std::uniform_real_distribution<double>(low, high)(random);
      };
      const double angle = between(0, 2 * M_PI);
      const double start = between(3.5, scenario.duration - 3);
      scenario.pushes = {
          {start, kPushSeconds,
           course.impulse / kPushSeconds * Vector3d(std::cos(angle), std::sin(angle), 0)}};
    }
    char error[500];
    mjModel* world =
        loadWorld("model/apollo.xml", course.terrain, {course.box}, error, sizeof error);
    if (!world) {
      std::fprintf(stderr, "%s\n", error);
      std::exit(1);
    }
    scenario.world = world;
    const Outcome outcome = runScenario(model, scenario);
    std::ostringstream row;
    row << "{" << course.label
        << ", \"finished\": " << (!outcome.fell && outcome.furthest > end ? "true" : "false")
        << ", \"riser_hits\": " << outcome.stumbles << ", \"weighed\": " << outcome.weighed
        << ", \"peak_torque_share\": " << outcome.peak_torque_share << ", "
        << describe(model, outcome) << "}";
    rows[i] = row.str();
    mj_deleteModel(world);
  });
  return join(rows);
}

template <typename... Fields>
std::string label(const Fields&... fields) {
  std::ostringstream out;
  (out << ... << fields);
  return out.str();
}

constexpr double kTread = 0.29, kStandardRise = 0.17,
                 kLanding = 1.2;  // m, a common indoor staircase
constexpr int kStairCount = 5, kRuns = 24;

Terrain staircase(double start, double rise) {
  return Terrain::stairs(start, rise, kTread, kStairCount, kLanding);
}

// Up five stairs, across a landing and down again, with empty hands and with a 10 kg box.
std::string stairs(const mjModel* model) {
  std::vector<std::function<Course(double)>> courses;
  for (const double box : {0.0, 10.0}) {
    for (const double rise : {0.05, 0.08, 0.11, 0.14, 0.17, 0.20, 0.23, 0.26}) {
      courses.push_back([=](double start) {
        return Course{label("\"rise\": ", rise, ", \"box\": ", box), staircase(start, rise), box};
      });
    }
  }
  return runCourses(model, courses, kRuns);
}

std::string slopes(const mjModel* model) {
  std::vector<std::function<Course(double)>> courses;
  for (const double degrees : {5.0, 10.0, 15.0, 20.0, 25.0, 30.0}) {
    courses.push_back([=](double start) {
      return Course{label("\"degrees\": ", degrees),
                    Terrain::ramp(start, std::tan(degrees * M_PI / 180), 2.5, kLanding)};
    });
  }
  return runCourses(model, courses, kRuns);
}

// Heavier and heavier boxes on the flat and on stairs, weighed first or not.
std::string boxes(const mjModel* model) {
  std::vector<std::function<Course(double)>> courses;
  for (const bool on_stairs : {false, true}) {
    for (const bool weigh : {true, false}) {
      for (const double box : {5.0, 10.0, 15.0, 20.0, 25.0, 30.0}) {
        courses.push_back([=](double start) {
          return Course{label("\"stairs\": ", on_stairs ? "true" : "false",
                              ", \"weigh\": ", weigh ? "true" : "false", ", \"box\": ", box),
                        on_stairs ? staircase(start, kStandardRise) : Terrain(), box, 0, weigh};
        });
      }
    }
  }
  return runCourses(model, courses, kRuns);
}

// One shove at a random moment on the staircase and on the flat.
std::string stairPushes(const mjModel* model) {
  std::vector<std::function<Course(double)>> courses;
  for (const bool on_stairs : {false, true}) {
    for (const double impulse : {5.0, 10.0, 15.0, 20.0, 25.0, 30.0}) {
      courses.push_back([=](double start) {
        return Course{
            label("\"stairs\": ", on_stairs ? "true" : "false", ", \"impulse\": ", impulse),
            on_stairs ? staircase(start, kStandardRise) : Terrain(), 0, impulse};
      });
    }
  }
  return runCourses(model, courses, 2 * kRuns);
}

// The courses of the project page, walked by the optimizer, by the network that learned from it and
// by the network that learned alone.
std::string courses(const mjModel* model) {
  constexpr int kWalks = 12;
  constexpr double kShove = 15, kBetweenShoves = 4.3;  // Ns, s
  const Policy alone = Policy::load("policy/walk.bin");
  const char* const grounds[] = {"flat", "stairs", "ramps"};
  const char* const walkers[] = {"optimizer", "taught", "alone"};
  std::vector<std::string> rows;
  for (const std::string ground : grounds) {
    Terrain terrain;
    double at = 2.2;
    for (int repeat = 0; ground != "flat" && repeat < 5; ++repeat) {
      terrain.then(ground == "stairs" ? Terrain::stairs(at, kStandardRise, kTread, 5, 1.2)
                                      : Terrain::ramp(at, 0.21, 2.6, 1.2));
      at = terrain.end() + 1.6;
    }
    char error[500];
    mjModel* world = loadWorld("model/apollo.xml", terrain, {0}, error, sizeof error);
    for (const std::string name : walkers) {
      for (const bool shoved : {false, true}) {
        std::atomic<int> falls{0};
        inParallel(kWalks, [&](int walk) {
          Scenario s;
          s.world = world;
          s.plant.terrain = terrain;
          s.plant.seed = walk + 1;
          s.command.forward = ground == "flat" ? 0.6 : 0.4;
          s.duration = 40;
          s.keeps_to_middle = ground != "flat";
          s.network = name == "taught" ? "policy/whole_body.bin" : nullptr;
          s.policy = name == "alone" ? &alone : nullptr;
          for (double start = 5 + 0.13 * walk; shoved && start < s.duration;
               start += kBetweenShoves) {
            const double angle = 2.4 * walk + start;
            const Vector3d way(std::cos(angle), std::sin(angle), 0);
            s.pushes.push_back({start, kPushSeconds, kShove / kPushSeconds * way});
          }
          falls += runScenario(model, s).fell;
        });
        rows.push_back("{\"ground\": \"" + ground + "\", \"walker\": \"" + name +
                       "\", \"shoved\": " + (shoved ? "true" : "false") + ", \"walks\": " +
                       std::to_string(kWalks) + ", \"falls\": " + std::to_string(falls) + "}");
      }
    }
    mj_deleteModel(world);
  }
  return join(rows);
}

// How long each part of the control tick takes, on one core with nothing else running.
std::string timing(const mjModel* model) {
  Scenario scenario = blank();
  scenario.duration = 20;
  scenario.command.forward = 0.6;
  std::vector<RobotState> states;
  int tick = 0;
  const Outcome outcome = runScenario(model, scenario, [&](const Snapshot& now) {
    if (tick++ % 10 == 0) {
      states.push_back(now.estimate);
    }
  });
  if (walker) {
    return "{\"controller\": " + std::to_string(outcome.controller_time) + "}\n";
  }
  RobotModel robot(model);
  const auto begin = std::chrono::steady_clock::now();
  for (const RobotState& state : states) {
    robot.update(state.q, state.v);
  }
  const double dynamics =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() /
      states.size();
  std::ostringstream out;
  out << "{\"mean\": " << outcome.mean_tick << ", \"slow\": " << outcome.slow_tick
      << ", \"worst\": " << outcome.worst_tick << ", \"estimator\": " << outcome.estimator_time
      << ", \"dynamics\": " << dynamics
      << ", \"planning_and_solving\": " << outcome.controller_time - dynamics
      << ", \"monitor\": " << outcome.monitor_time << "}\n";
  return out.str();
}
}  // namespace

int main(int argc, char** argv) {
  const std::pair<const char*, std::string (*)(const mjModel*)> studies[] = {
      {"speeds", speeds},        {"pushes", pushes},
      {"faults", faults},        {"randomized", randomized},
      {"knee_trace", kneeTrace}, {"timing", timing},
      {"stairs", stairs},        {"slopes", slopes},
      {"boxes", boxes},          {"stair_pushes", stairPushes},
      {"courses", courses}};
  char error[500];
  mjModel* model = mj_loadXML("model/apollo.xml", nullptr, error, sizeof error);
  if (!model) {
    return std::fprintf(stderr, "%s\n", error), 1;
  }
  bool ran = false;
  const auto run = [&](const std::string& name, std::string (*study)(const mjModel*)) {
    if (argc > 1 && argv[1] != name) {
      return;
    }
    std::printf("%s\n", name.c_str());
    std::fflush(stdout);
    std::ofstream("results/" + name + ".json") << study(model);
    ran = true;
  };
  for (const auto& [name, study] : studies) {
    run(name, study);
  }
  // The same shoves, faults and random walks again, with the learned policy.
  const Policy policy = Policy::load("policy/walk.bin");
  walker = &policy;
  for (const auto& [name, study] : {studies[0], studies[1], studies[2], studies[3], studies[5]}) {
    run(std::string("learned_") + name, study);
  }
  if (!ran) {
    std::fprintf(stderr,
                 "studies: speeds pushes faults randomized knee_trace timing stairs slopes boxes "
                 "stair_pushes courses, and the first four and timing with learned_ in front\n");
  }
  mj_deleteModel(model);
  return ran ? 0 : 1;
}
