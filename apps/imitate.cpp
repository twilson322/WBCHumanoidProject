// Trains the network that replaces the whole-body optimizer. Usage: imitate <hours> [--continue]
//
// The first walks are done by the optimizer. From then on the network walks, and the optimizer only
// says what it would have done at each moment. That way the network also learns from the states its
// own mistakes lead to (DAgger, Ross and others, 2011).
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>

#include "humanoid/adam.hpp"
#include "humanoid/scenario.hpp"

using namespace humanoid;

namespace {
constexpr const char* kRobot = "model/apollo.xml";
constexpr const char* kNetworkFile = "policy/whole_body.bin";
constexpr int kWalksPerRound = 96;
constexpr int kTicksBetweenSamples = 7;
constexpr int kMostSamples = 1200000;  // for each network
constexpr int kBatch = 1024;
constexpr double kShownPerSample = 6;  // how often each new sample is trained on

int workers() {
  return std::max(1u, std::thread::hardware_concurrency());
}

void inParallel(int count, const std::function<void(int)>& job) {
  std::atomic<int> next{0};
  std::vector<std::thread> threads;
  for (int worker = 0; worker < workers(); ++worker) {
    threads.emplace_back([&] {
      for (int index; (index = next++) < count;) {
        job(index);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

// Questions and the optimizer's answers. New ones push out old ones at random once it is full.
struct Memory {
  MatrixXf questions, answers;
  int size = 0;
  Memory(int question_size, int answer_size)
      : questions(question_size, kMostSamples), answers(answer_size, kMostSamples) {}
  void add(const VectorXf& question, const VectorXf& answer, std::mt19937& random) {
    const int place =
        size < kMostSamples ? size++ : std::uniform_int_distribution<int>(0, size - 1)(random);
    questions.col(place) = question;
    answers.col(place) = answer;
  }
};

struct Walk {
  Scenario scenario;
  Terrain terrain;
};

Walk drawWalk(std::mt19937& random) {
  const auto between = [&](double low, double high) {
    return std::uniform_real_distribution<double>(low, high)(random);
  };
  Walk walk;
  Scenario& scenario = walk.scenario;
  const double kind = between(0, 1);
  double at = between(1.2, 2.4);
  while (kind > 0.25 && at < 9) {
    const bool stairs = kind < 0.68;
    walk.terrain.then(stairs ? Terrain::stairs(at, between(0.08, 0.18), between(0.28, 0.34),
                                               int(between(3, 5.99)), between(1.0, 1.6))
                             : Terrain::ramp(at, between(0.04, 0.23), between(1.6, 3.2),
                                             between(1.0, 1.6)));
    at = walk.terrain.end() + between(1.2, 2.0);
  }
  const bool level = walk.terrain.level();
  scenario.keeps_to_middle = !level;
  scenario.command.forward = level ? between(-0.1, 0.8) : between(0.2, 0.6);
  if (level && between(0, 1) < 0.6) {
    scenario.command.sideways = between(-0.15, 0.15);
    scenario.command.turn = between(-0.3, 0.3);
  }
  scenario.duration = between(8, level ? 14 : 24);
  scenario.walk_until = between(0, 1) < 0.2 ? scenario.duration - 3 : 1e9;
  scenario.plant.terrain = walk.terrain;
  scenario.plant.seed = random();
  scenario.plant.floor_friction = between(0.6, 1);
  scenario.plant.payload = between(0, 1) < 0.6 ? 0 : between(0, 10);
  if (between(0, 1) < 0.65) {
    for (double start = between(2, 4); start < scenario.duration; start += between(2, 6)) {
      const double angle = between(0, 2 * M_PI);
      const double force = between(30, level ? 320 : 220);
      scenario.pushes.push_back(
          {start, 0.1, force * Vector3d(std::cos(angle), std::sin(angle), 0)});
    }
  }
  if (between(0, 1) < 0.2) {
    constexpr const char* kLegJoints[] = {"hip_ie",  "hip_aa",   "hip_fe",
                                          "knee_fe", "ankle_ie", "ankle_pd"};
    const std::string side = between(0, 1) < 0.5 ? "l_" : "r_";
    scenario.motor_faults.push_back(
        {side + kLegJoints[int(between(0, 5.99))], between(2, 8), between(0.3, 0.9)});
  }
  return walk;
}

class Trainer {
 public:
  Trainer(const mjModel* robot, bool goes_on)
      : robot_(robot),
        shape_(RobotModel(robot)),
        memories_{Memory(shape_.questionSize(), shape_.answerSize()),
                  Memory(shape_.questionSize(), shape_.answerSize())} {
    if (goes_on) {
      shape_.load(kNetworkFile);
      trained_ = true;
      for (auto& part : shape_.parts()) {
        optimizers_.emplace_back(part.network);
      }
    }
  }

  void run(double hours) {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    const auto spent = [&] {
      return std::chrono::duration<double>(Clock::now() - begin).count() / 3600 / hours;
    };
    for (int round = 0; spent() < 1; ++round) {
      const int falls = collect();
      const double share = spent();
      const float rate = float(2e-5 + 0.5 * (1e-3 - 2e-5) * (1 + std::cos(M_PI * share)));
      const std::array<float, 2> error = {learn(WholeBodyNetwork::kSingle, rate),
                                          learn(WholeBodyNetwork::kDouble, rate)};
      shape_.save(kNetworkFile);
      std::printf(
          "%3.0f%% round %d: %s fell in %d of %d walks, error left %.4f on one foot, %.4f on two, "
          "%d samples\n",
          100 * share, round, trained_ ? "network" : "optimizer", falls, kWalksPerRound, error[0],
          error[1], memories_[0].size + memories_[1].size);
      std::fflush(stdout);
      trained_ = true;
    }
  }

 private:
  int collect() {
    std::vector<Walk> walks;
    for (int index = 0; index < kWalksPerRound; ++index) {
      walks.push_back(drawWalk(random_));
    }
    std::atomic<int> falls{0};
    inParallel(kWalksPerRound, [&](int index) { falls += walkOnce(walks[index]); });
    added_ = {0, 0};
    for (const Found& found : found_) {
      memories_[found.support].add(found.question, found.answer, random_);
      ++added_[found.support];
    }
    found_.clear();
    return falls;
  }

  bool walkOnce(Walk& walk) {
    char error[500];
    mjModel* world = loadWorld(kRobot, walk.terrain, {0}, error, sizeof error);
    walk.scenario.world = world;
    walk.scenario.network = trained_ ? kNetworkFile : nullptr;
    WholeBodyQp optimizer{RobotModel(robot_)};
    std::vector<Found> found;
    int tick = 0;
    const Outcome outcome = runScenario(robot_, walk.scenario, [&](const Snapshot& now) {
      if (tick++ % kTicksBetweenSamples) {
        return;
      }
      const WholeBodyTask& task = now.controller.task();
      const WholeBodySolution& solution =
          optimizer.solve(now.controller.robot(), now.estimate.v.tail(robot_->nu),
                          now.estimate.q.tail(robot_->nu), task);
      if (solution.ok) {
        found.push_back({WholeBodyNetwork::supportOf(task),
                         shape_.question(now.controller.robot(), task),
                         shape_.answer(solution, task)});
      }
    });
    mj_deleteModel(world);
    if (outcome.fell) {
      // By the last third of a second the fall cannot be stopped, so nothing is learned from it.
      const size_t lost = 350 / kTicksBetweenSamples;
      found.resize(found.size() > lost ? found.size() - lost : 0);
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    for (Found& one : found) {
      found_.push_back(std::move(one));
    }
    return outcome.fell;
  }

  // Scales inputs and outputs to unit size, once, from the optimizer's own walks.
  void prepare(int support) {
    const Memory& memory = memories_[support];
    WholeBodyNetwork::Part& part = shape_.parts()[support];
    const auto fit = [&](const MatrixXf& all, VectorXf& mean, VectorXf& scale, float smallest) {
      const auto seen = all.leftCols(memory.size);
      mean = seen.rowwise().mean();
      scale = (seen.colwise() - mean).rowwise().norm() / std::sqrt(float(memory.size));
      scale = scale.cwiseMax(smallest);
    };
    fit(memory.questions, part.input_mean, part.input_scale, 0.02f);
    fit(memory.answers, part.output_mean, part.output_scale, 0.5f);
    part.network =
        Network({shape_.questionSize(), 256, 256, shape_.answerSize()}, 0.1f, random_);
    optimizers_.emplace_back(part.network);
  }

  float learn(int support, float rate) {
    if (int(optimizers_.size()) <= support) {
      prepare(support);
    }
    const Memory& memory = memories_[support];
    WholeBodyNetwork::Part& part = shape_.parts()[support];
    const int batches =
        std::max(200, int((trained_ ? 1 : 4) * kShownPerSample * added_[support] / kBatch));
    double left = 0;
    for (int batch = 0; batch < batches; ++batch) {
      std::vector<std::vector<Network::Layer>> gradients(workers(), part.network.zeros());
      std::vector<double> losses(workers());
      std::vector<unsigned> seeds(workers());
      for (unsigned& seed : seeds) {
        seed = random_();
      }
      const int each = kBatch / workers();
      inParallel(workers(), [&](int worker) {
        std::mt19937 random(seeds[worker]);
        MatrixXf questions(shape_.questionSize(), each), answers(shape_.answerSize(), each);
        for (int column = 0; column < each; ++column) {
          const int pick = std::uniform_int_distribution<int>(0, memory.size - 1)(random);
          questions.col(column) = memory.questions.col(pick);
          answers.col(column) = memory.answers.col(pick);
        }
        questions = ((questions.colwise() - part.input_mean).array().colwise() /
                     part.input_scale.array())
                        .max(-6)
                        .min(6)
                        .matrix();
        answers = ((answers.colwise() - part.output_mean).array().colwise() /
                   part.output_scale.array())
                      .matrix();
        Network::Trace trace;
        const MatrixXf miss = part.network.evaluate(questions, trace) - answers;
        losses[worker] = miss.squaredNorm() / miss.size();
        // Large misses pull no harder than a miss of one standard deviation.
        part.network.backpropagate(trace, miss.cwiseMax(-1).cwiseMin(1) / float(kBatch),
                                   gradients[worker]);
      });
      for (int worker = 1; worker < workers(); ++worker) {
        addTo(gradients[0], gradients[worker]);
      }
      optimizers_[support].apply(part.network, gradients[0], rate);
      left += std::accumulate(losses.begin(), losses.end(), 0.0) / workers() / batches;
    }
    return float(left);
  }

  struct Found {
    WholeBodyNetwork::Support support;
    VectorXf question, answer;
  };

  const mjModel* robot_;
  WholeBodyNetwork shape_;
  std::array<Memory, WholeBodyNetwork::kSupports> memories_;
  std::array<int, WholeBodyNetwork::kSupports> added_ = {0, 0};
  std::vector<Adam> optimizers_;
  std::vector<Found> found_;
  std::mutex mutex_;
  std::mt19937 random_{11};
  bool trained_ = false;
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || std::atof(argv[1]) <= 0) {
    std::fprintf(stderr, "imitate <hours> [--continue]\n");
    return 1;
  }
  char error[500];
  mjModel* robot = mj_loadXML(kRobot, nullptr, error, sizeof error);
  if (!robot) {
    std::fprintf(stderr, "%s\n", error);
    return 1;
  }
  Trainer(robot, argc > 2 && std::strcmp(argv[2], "--continue") == 0).run(std::atof(argv[1]));
  mj_deleteModel(robot);
}
