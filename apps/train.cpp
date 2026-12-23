// Trains the walking policy with proximal policy optimization (PPO) on every core, no graphics card
// needed. Usage: train <hours> [policy file to continue from]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <thread>

#include "humanoid/learned_walker.hpp"

using namespace humanoid;

namespace {
constexpr int kEnvironments = 160, kHorizon = 40, kEpochs = 4, kMinibatches = 4;
constexpr float kDiscount = 0.985f, kTrace = 0.95f, kClip = 0.2f, kTargetKl = 0.012f;
constexpr double kPhysicsStep = 0.004, kEpisodeSeconds = 16;
constexpr int kPrivileged =
    3 + 12 + 3;  // push, leg motor strengths, friction, load, height error: seen by the critic only

struct ModelDeleter {
  void operator()(mjModel* model) const { mj_deleteModel(model); }
};
struct DataDeleter {
  void operator()(mjData* data) const { mj_deleteData(data); }
};

// One robot that walks, gets shoved and loses motor strength, over and over.
class Course {
 public:
  Course(const mjModel* nominal, const GaitReference& reference, unsigned seed)
      : nominal_(nominal),
        model_(mj_copyModel(nullptr, nominal)),
        robot_(nominal),
        walker_(robot_, reference),
        random_(seed) {
    model_->opt.timestep = kPhysicsStep;
    model_->opt.iterations = 6;
    model_->opt.ls_iterations = 8;
    data_.reset(mj_makeData(model_.get()));
    torso_ = mj_name2id(nominal, mjOBJ_BODY, "torso_link");
    for (int side = 0; side < 2; ++side) {
      sole_[side] = mj_name2id(nominal, mjOBJ_GEOM, side ? "collision_r_sole" : "collision_l_sole");
    }
    reset();
  }

  VectorXf observe() {
    RobotState seen = state();
    const auto noise = [&](double size) { return size * normal_(random_); };
    for (int axis = 0; axis < 3; ++axis) {
      seen.v[axis] += noise(0.03);
      seen.v[3 + axis] += noise(0.02);
    }
    const Eigen::Quaterniond tilt =
        Eigen::Quaterniond(1, noise(0.004), noise(0.004), 0).normalized();
    const Eigen::Quaterniond base =
        tilt * Eigen::Quaterniond(seen.q[3], seen.q[4], seen.q[5], seen.q[6]);
    seen.q.segment<4>(3) << base.w(), base.x(), base.y(), base.z();
    for (int i = 6; i < seen.v.size(); ++i) {
      seen.v[i] += noise(0.02);
    }
    return walker_.observe(seen);
  }

  VectorXf privileged() const {
    VectorXf out(kPrivileged);
    out << push_.cast<float>() / 200, strength_.tail(12).cast<float>(), float(friction_),
        float(payload_ / 10), float(10 * (data_->qpos[2] - walker_.referencePose().height));
    return out;
  }

  // Applies the action for one policy period and returns its reward.
  float step(const VectorXf& action, bool* fell, bool* timed_out) {
    const VectorXf change = action - last_action_;
    last_action_ = action;
    walker_.act(action);
    const mjModel* model = model_.get();
    mjData* data = data_.get();
    double effort = 0;
    std::array<double, 2> load = {0, 0};
    const int substeps = int(std::lround(LearnedWalker::kPolicyPeriod / kPhysicsStep));
    for (int i = 0; i < substeps; ++i) {
      const double t = data->time;
      if (t >= fault_time_ && fault_joint_ >= 0) {
        strength_[fault_joint_] = fault_strength_;
      }
      push_ = t >= push_time_ && t < push_time_ + push_length_ ? push_force_ : Vector3d::Zero();
      if (t > push_time_ + push_length_) {
        schedulePush(t);
      }
      const VectorXd wanted = walker_.torque(Eigen::Map<VectorXd>(data->qpos + 7, model->nu),
                                             Eigen::Map<VectorXd>(data->qvel + 6, model->nu));
      torque_ += (1 - std::exp(-kPhysicsStep / lag_)) * (wanted - torque_);
      Eigen::Map<VectorXd>(data->ctrl, model->nu) = torque_.cwiseProduct(strength_);
      Eigen::Map<Vector3d>(data->xfrc_applied + 6 * torso_) = push_;
      mj_step(model, data);
      effort += torque_.cwiseQuotient(robot_.torqueLimit()).tail(12).squaredNorm() / substeps;
    }
    for (int i = 0; i < data->ncon; ++i) {
      for (int side = 0; side < 2; ++side) {
        if (data->contact[i].geom[0] == sole_[side] || data->contact[i].geom[1] == sole_[side]) {
          load[side] += 1;
        }
      }
    }

    const RobotState now = state();
    const Matrix3d base =
        Eigen::Quaterniond(now.q[3], now.q[4], now.q[5], now.q[6]).toRotationMatrix();
    const double yaw = yawOf(base);
    const Vector2d ahead(std::cos(yaw), std::sin(yaw));
    const Vector2d across(-ahead.y(), ahead.x());
    // The body sways within each step, so speed is judged after smoothing over about one step.
    smooth_velocity_ += 0.06 * (Vector3d(now.v.head<2>().dot(ahead), now.v.head<2>().dot(across),
                                         (base * now.v.segment<3>(3)).z()) -
                                smooth_velocity_);
    const auto& pose = walker_.referencePose();
    double joint_error = 0;
    for (const int joint : walker_.driven()) {
      joint_error += std::pow(now.q[7 + joint] - pose.joints[joint], 2);
    }
    const double upright = (base.transpose() * Vector3d::UnitZ()).head<2>().squaredNorm();
    double contact = 0;
    for (int side = 0; side < 2; ++side) {
      contact += (pose.load[side] > 60) == (load[side] > 0) ? 0.5 : 0;
    }
    const Vector2d speed_error(smooth_velocity_[0] - command_.forward,
                               smooth_velocity_[1] - command_.sideways);
    const double reward = 0.4 * std::exp(-20 * speed_error.squaredNorm()) +
                          0.15 * std::exp(-8 * std::pow(smooth_velocity_[2] - command_.turn, 2)) +
                          0.2 * std::exp(-2.5 * joint_error) + 0.1 * std::exp(-25 * upright) +
                          0.05 * std::exp(-60 * std::pow(now.q[2] - pose.height, 2)) +
                          0.1 * contact + 0.15 - 0.004 * change.squaredNorm() -
                          0.001 * action.squaredNorm() - 0.02 * effort;
    *fell = now.q[2] < 0.7 || base(2, 2) < 0.7 || !std::isfinite(now.q[2]);
    *timed_out = !*fell && data->time > kEpisodeSeconds;
    if (data->time > command_until_) {
      newCommand();
    }
    return float(std::max(0.0, reward));
  }

  void reset() {
    const auto between = [&](double low, double high) {
      return std::uniform_real_distribution<double>(low, high)(random_);
    };
    mjModel* model = model_.get();
    const mjModel* n = nominal_;
    friction_ = between(0.45, 1.0);
    payload_ = between(0, 1) < 0.5 ? 0 : between(0, 10);
    lag_ = between(0.001, 0.004);
    const double before = n->body_mass[torso_];
    const double after = before + payload_;
    model->body_mass[torso_] = after;
    Eigen::Map<const Vector3d> center(n->body_ipos + 3 * torso_);
    Eigen::Map<Vector3d>(model->body_ipos + 3 * torso_) =
        center + payload_ / after * (Vector3d(0.30, 0, 0.12) - center);
    for (int i = 0; i < model->npair; ++i) {
      if (model->pair_dim[i] == 4) {
        model->pair_friction[5 * i] = model->pair_friction[5 * i + 1] = friction_;
      }
    }
    strength_ = VectorXd::Constant(model->nu, 1);
    fault_joint_ = between(0, 1) < 0.5 ? model->nu - 12 + int(between(0, 11.999)) : -1;
    fault_strength_ = between(0.2, 0.9);
    fault_time_ = between(1, 8);
    newCommand();
    walker_.reset(between(0, 1), command_);
    last_action_.setZero(LearnedWalker::kActions);
    const auto& pose = walker_.referencePose();
    mjData* data = data_.get();
    mj_resetData(model, data);
    data->qpos[2] = pose.height + 0.005;
    data->qpos[3] = 1;
    data->qvel[0] = command_.forward;
    Eigen::Map<VectorXd>(data->qpos + 7, model->nu) = pose.joints;
    Eigen::Map<VectorXd>(data->qvel + 6, model->nu) = pose.joint_rates;
    torque_ = walker_.torque(pose.joints, pose.joint_rates);
    smooth_velocity_ << command_.forward, command_.sideways, command_.turn;
    data->time = between(0, 2);
    schedulePush(data->time);
    command_until_ = between(5, 12);
    mj_forward(model, data);
  }

  static double push_limit;  // Ns, raised as training goes on

 private:
  RobotState state() const {
    RobotState out;
    out.q = Eigen::Map<const VectorXd>(data_->qpos, model_->nq);
    out.v = Eigen::Map<const VectorXd>(data_->qvel, model_->nv);
    return out;
  }

  void newCommand() {
    const auto between = [&](double low, double high) {
      return std::uniform_real_distribution<double>(low, high)(random_);
    };
    command_ = {between(0, 0.8), between(-0.12, 0.12), between(-0.25, 0.25)};
    if (between(0, 1) < 0.4) {
      command_.sideways = command_.turn = 0;
    }
    command_until_ = data_ ? data_->time + between(4, 10) : 0;
    walker_.setCommand(command_);
  }

  void schedulePush(double now) {
    const auto between = [&](double low, double high) {
      return std::uniform_real_distribution<double>(low, high)(random_);
    };
    push_length_ = 0.1;
    push_time_ = now + between(1.5, 5);
    const double angle = between(0, 2 * M_PI);
    const double force = between(0, push_limit) / push_length_;
    push_force_ = force * Vector3d(std::cos(angle), std::sin(angle), 0);
  }

  const mjModel* nominal_;
  std::unique_ptr<mjModel, ModelDeleter> model_;
  std::unique_ptr<mjData, DataDeleter> data_;
  RobotModel robot_;
  LearnedWalker walker_;
  std::mt19937 random_;
  std::normal_distribution<double> normal_;
  VelocityCommand command_;
  VectorXd strength_, torque_;
  VectorXf last_action_;
  Vector3d push_ = Vector3d::Zero(), push_force_ = Vector3d::Zero(),
           smooth_velocity_ = Vector3d::Zero();
  double friction_ = 0.8, payload_ = 0, lag_ = 0.002, push_time_ = 0, push_length_ = 0.1,
         command_until_ = 0;
  double fault_time_ = 0, fault_strength_ = 1;
  int fault_joint_ = -1, torso_ = 0;
  std::array<int, 2> sole_;
};
double Course::push_limit = 6;

void inParallel(int count, const std::function<void(int)>& job) {
  const int workers = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> threads;
  const auto work = [&](int worker) {
    for (int i = worker; i < count; i += workers) {
      job(i);
    }
  };
  for (int worker = 1; worker < workers; ++worker) {
    threads.emplace_back(work, worker);
  }
  work(0);
  for (auto& thread : threads) {
    thread.join();
  }
}

struct Adam {
  std::vector<Network::Layer> first, second;
  explicit Adam(const Network& network) : first(network.zeros()), second(network.zeros()) {}
  void apply(Network& network, const std::vector<Network::Layer>& gradient, float rate, int step) {
    const float first_bias = 1 - std::pow(0.9f, float(step));
    const float second_bias = 1 - std::pow(0.999f, float(step));
    const auto move = [&](auto& value, auto& momentum, auto& power, const auto& slope) {
      momentum = 0.9f * momentum + 0.1f * slope;
      power = 0.999f * power + 0.001f * slope.cwiseAbs2();
      value.array() -=
          rate * (momentum.array() / first_bias) / ((power.array() / second_bias).sqrt() + 1e-5f);
    };
    for (size_t i = 0; i < gradient.size(); ++i) {
      move(network.layers()[i].weight, first[i].weight, second[i].weight, gradient[i].weight);
      move(network.layers()[i].bias, first[i].bias, second[i].bias, gradient[i].bias);
    }
  }
};

void add(std::vector<Network::Layer>& sum, const std::vector<Network::Layer>& part) {
  for (size_t i = 0; i < sum.size(); ++i) {
    sum[i].weight += part[i].weight;
    sum[i].bias += part[i].bias;
  }
}

void limitNorm(std::vector<Network::Layer>& gradient, float limit) {
  float square = 0;
  for (const auto& layer : gradient) {
    square += layer.weight.squaredNorm() + layer.bias.squaredNorm();
  }
  const float scale = std::min(1.0f, limit / (std::sqrt(square) + 1e-6f));
  for (auto& layer : gradient) {
    layer.weight *= scale;
    layer.bias *= scale;
  }
}

// Running mean and variance of the observations.
struct Normalizer {
  VectorXf mean, variance;
  double count = 1e-4;
  explicit Normalizer(int size) : mean(VectorXf::Zero(size)), variance(VectorXf::Ones(size)) {}
  void add(const MatrixXf& batch) {
    const VectorXf batch_mean = batch.rowwise().mean();
    const VectorXf batch_variance = (batch.colwise() - batch_mean).cwiseAbs2().rowwise().mean();
    const double added = batch.cols();
    const double total = count + added;
    const VectorXf shift = batch_mean - mean;
    variance = float(count / total) * variance + float(added / total) * batch_variance +
               float(count * added / (total * total)) * shift.cwiseAbs2();
    mean += float(added / total) * shift;
    count = std::min(total, 2e7);
  }
  VectorXf deviation() const { return (variance.array() + 1e-4f).sqrt(); }
  MatrixXf apply(const MatrixXf& observations) const {
    return ((observations.colwise() - mean).array().colwise() / deviation().array())
        .max(-8)
        .min(8)
        .matrix();
  }
};
// Everything one round of walking leaves behind, one column per robot and moment. A robot's moments
// lie next to each other.
struct Experience {
  static constexpr int kSamples = kEnvironments * kHorizon;
  MatrixXf observed{LearnedWalker::kObservations, kSamples};
  MatrixXf observed_by_critic{LearnedWalker::kObservations + kPrivileged, kSamples};
  MatrixXf actions{LearnedWalker::kActions, kSamples};
  MatrixXf mean_actions{LearnedWalker::kActions, kSamples};
  VectorXf rewards{kSamples}, values{kSamples}, next_values{kSamples}, log_odds{kSamples};
  std::vector<char> episode_ended = std::vector<char>(kSamples);
  VectorXf advantages{kSamples}, returns{kSamples};
};

class Trainer {
 public:
  Trainer(const mjModel* model, const char* policy_to_continue)
      : random_(5),
        policy_(startingPolicy(model, policy_to_continue)),
        critic_({LearnedWalker::kObservations + kPrivileged, 192, 128, 1}, 1, random_),
        actor_adam_(policy_.network),
        critic_adam_(critic_) {
    if (policy_to_continue) {
      actor_scale_.mean = policy_.mean;
      actor_scale_.variance = policy_.deviation.cwiseAbs2();
      actor_scale_.count = 1e7;
      Course::push_limit = 25;
    }
    log_deviation_.setConstant(std::log(policy_to_continue ? 0.3f : 0.5f));
    for (int i = 0; i < kEnvironments; ++i) {
      courses_.push_back(std::make_unique<Course>(model, policy_.reference, 100 + i));
    }
    std::printf("gait period %.3f s\n", policy_.reference.period);
  }

  void run(double hours) {
    for (int round = 1; elapsedHours() < hours; ++round) {
      collectExperience();
      estimateAdvantages();
      const double divergence = improve();
      adaptRate(divergence);
      actor_scale_.add(experience_.observed);
      critic_scale_.add(experience_.observed_by_critic);
      if (round % kReportEvery == 0) {
        report(round, divergence);
        save();
      }
    }
  }

 private:
  using Layers = std::vector<Network::Layer>;
  static constexpr int kReportEvery = 25;
  static constexpr int kBatch = Experience::kSamples / kMinibatches;

  // What one processor core adds to an update.
  struct Share {
    Layers actor, critic;
    VectorXf log_deviation = VectorXf::Zero(LearnedWalker::kActions);
    double divergence = 0;
  };

  Policy startingPolicy(const mjModel* model, const char* file) {
    if (file) {
      return Policy::load(file);
    }
    Policy policy;
    policy.reference = GaitReference::record(model);
    policy.network =
        Network({LearnedWalker::kObservations, 192, 128, LearnedWalker::kActions}, 0.01f, random_);
    return policy;
  }

  double elapsedHours() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin_).count() / 3600;
  }

  void collectExperience() {
    std::vector<unsigned> seeds(kEnvironments);
    for (unsigned& seed : seeds) {
      seed = random_();
    }
    std::vector<int> falls(kEnvironments);
    std::vector<int> episodes(kEnvironments);
    inParallel(kEnvironments,
               [&](int robot) { walk(robot, seeds[robot], &falls[robot], &episodes[robot]); });
    for (int robot = 0; robot < kEnvironments; ++robot) {
      falls_ += falls[robot];
      episodes_ += episodes[robot];
    }
    reward_sum_ += experience_.rewards.mean();
  }

  void walk(int robot, unsigned seed, int* falls, int* episodes) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal;
    Experience& now = experience_;
    Course& course = *courses_[robot];
    const VectorXf deviation = log_deviation_.array().exp();
    for (int moment = 0; moment < kHorizon; ++moment) {
      const int sample = robot * kHorizon + moment;
      const VectorXf observation = course.observe();
      now.observed.col(sample) = observation;
      now.observed_by_critic.col(sample) << observation, course.privileged();
      now.mean_actions.col(sample) = policy_.network.evaluate(actor_scale_.apply(observation));
      now.values[sample] = valueOf(now.observed_by_critic.col(sample));
      const VectorXf noise =
          VectorXf::NullaryExpr(LearnedWalker::kActions, [&] { return normal(random); });
      now.actions.col(sample) = now.mean_actions.col(sample) + deviation.cwiseProduct(noise);
      now.log_odds[sample] = -0.5f * noise.squaredNorm() - log_deviation_.sum();

      bool fell = false;
      bool timed_out = false;
      now.rewards[sample] = course.step(now.actions.col(sample), &fell, &timed_out);
      now.episode_ended[sample] = fell || timed_out;
      now.next_values[sample] = 0;
      const bool cut_short = timed_out || (moment + 1 == kHorizon && !fell);
      if (cut_short) {
        VectorXf next(now.observed_by_critic.rows());
        next << course.observe(), course.privileged();
        now.next_values[sample] = valueOf(next);
      }
      if (now.episode_ended[sample]) {
        *falls += fell;
        ++*episodes;
        course.reset();
      }
    }
  }

  float valueOf(const MatrixXf& observation) const {
    return critic_.evaluate(critic_scale_.apply(observation))(0);
  }

  // Generalized advantage estimation: how much better each action did than the critic expected.
  void estimateAdvantages() {
    Experience& now = experience_;
    for (int robot = 0; robot < kEnvironments; ++robot) {
      float running = 0;
      for (int moment = kHorizon - 1; moment >= 0; --moment) {
        const int sample = robot * kHorizon + moment;
        const bool last = moment + 1 == kHorizon || now.episode_ended[sample];
        const float next_value = last ? now.next_values[sample] : now.values[sample + 1];
        running = now.rewards[sample] + kDiscount * next_value - now.values[sample] +
                  (last ? 0 : kDiscount * kTrace * running);
        now.advantages[sample] = running;
      }
    }
    now.returns = now.advantages + now.values;
    const float mean = now.advantages.mean();
    const float spread = std::sqrt((now.advantages.array() - mean).square().mean()) + 1e-6f;
    now.advantages = (now.advantages.array() - mean) / spread;
  }

  // Updates both networks. Returns how far the policy moved on average, as a KL divergence.
  double improve() {
    actor_input_ = actor_scale_.apply(experience_.observed);
    critic_input_ = critic_scale_.apply(experience_.observed_by_critic);
    std::vector<int> order(Experience::kSamples);
    std::iota(order.begin(), order.end(), 0);
    double divergence = 0;
    for (int epoch = 0; epoch < kEpochs; ++epoch) {
      std::shuffle(order.begin(), order.end(), random_);
      for (int batch = 0; batch < kMinibatches; ++batch) {
        divergence += update(order, batch * kBatch);
      }
    }
    return divergence / (kEpochs * kMinibatches);
  }

  double update(const std::vector<int>& order, int first) {
    const int workers = std::max(1u, std::thread::hardware_concurrency());
    std::vector<Share> shares(workers, {policy_.network.zeros(), critic_.zeros()});
    inParallel(workers, [&](int worker) {
      const auto from = order.begin() + first + worker * kBatch / workers;
      const auto to = order.begin() + first + (worker + 1) * kBatch / workers;
      addActorGradient({from, to}, shares[worker]);
      addCriticGradient({from, to}, shares[worker]);
    });
    Share& total = shares[0];
    for (int worker = 1; worker < workers; ++worker) {
      add(total.actor, shares[worker].actor);
      add(total.critic, shares[worker].critic);
      total.log_deviation += shares[worker].log_deviation;
      total.divergence += shares[worker].divergence;
    }
    ++updates_;
    limitNorm(total.actor, 1);
    limitNorm(total.critic, 1);
    actor_adam_.apply(policy_.network, total.actor, rate_, updates_);
    critic_adam_.apply(critic_, total.critic, std::max(rate_, 3e-4f), updates_);
    updateDeviation(total.log_deviation);
    return total.divergence;
  }

  void addActorGradient(const std::vector<int>& samples, Share& share) const {
    const Experience& now = experience_;
    const VectorXf deviation = log_deviation_.array().exp();
    Network::Trace trace;
    const MatrixXf means = policy_.network.evaluate(actor_input_(Eigen::all, samples), trace);
    const MatrixXf error =
        (now.actions(Eigen::all, samples) - means).array().colwise() / deviation.array();
    const VectorXf log_odds =
        -0.5f * error.colwise().squaredNorm().transpose().array() - log_deviation_.sum();
    const VectorXf ratio = (log_odds - now.log_odds(samples)).array().min(5).exp();
    const VectorXf advantage = now.advantages(samples);

    // Derivative of the clipped objective with respect to the log probability of each action.
    VectorXf weight(samples.size());
    for (int i = 0; i < weight.size(); ++i) {
      const bool clipped =
          (advantage[i] > 0 && ratio[i] > 1 + kClip) || (advantage[i] < 0 && ratio[i] < 1 - kClip);
      weight[i] = clipped ? 0 : advantage[i] * ratio[i];
    }
    const MatrixXf slope =
        (error.array().colwise() / deviation.array()).rowwise() * weight.transpose().array();
    policy_.network.backpropagate(trace, -slope / float(kBatch), share.actor);
    const MatrixXf deviation_slope =
        (error.array().square() - 1).rowwise() * weight.transpose().array();
    share.log_deviation = -deviation_slope.rowwise().sum() / float(kBatch);

    const MatrixXf moved =
        (means - now.mean_actions(Eigen::all, samples)).array().colwise() / deviation.array();
    share.divergence = 0.5 * moved.squaredNorm() / kBatch;
  }

  void addCriticGradient(const std::vector<int>& samples, Share& share) const {
    Network::Trace trace;
    const MatrixXf value = critic_.evaluate(critic_input_(Eigen::all, samples), trace);
    const MatrixXf error = (value.transpose() - experience_.returns(samples)).transpose();
    critic_.backpropagate(trace, error / float(kBatch), share.critic);
  }

  void updateDeviation(const VectorXf& slope) {
    constexpr float kEntropyBonus = 0.002f;
    const VectorXf gradient = slope.array() - kEntropyBonus;
    deviation_momentum_ = 0.9f * deviation_momentum_ + 0.1f * gradient;
    deviation_power_ = 0.999f * deviation_power_ + 0.001f * gradient.cwiseAbs2();
    log_deviation_.array() -=
        rate_ * deviation_momentum_.array() / (deviation_power_.array().sqrt() + 1e-5f);
    log_deviation_ = log_deviation_.cwiseMax(std::log(0.08f)).cwiseMin(std::log(0.8f));
  }

  void adaptRate(double divergence) {
    if (divergence > 1.5 * kTargetKl) {
      rate_ = std::max(5e-5f, rate_ / 1.3f);
    } else if (divergence < kTargetKl / 1.5) {
      rate_ = std::min(2e-3f, rate_ * 1.2f);
    }
  }

  void report(int round, double divergence) {
    const double fall_share = falls_ / std::max(episodes_, 1.0);
    std::printf(
        "%.2f h  %.1f M steps  reward %.3f  episodes %.0f fell %.0f%%  shove %.0f Ns  kl %.4f  "
        "rate %.1e  noise %.2f\n",
        elapsedHours(), double(round) * Experience::kSamples / 1e6, reward_sum_ / kReportEvery,
        episodes_, 100 * fall_share, Course::push_limit, divergence, rate_,
        log_deviation_.array().exp().mean());
    std::fflush(stdout);
    // The shoves get harder once it copes with the present ones.
    if (fall_share < 0.35) {
      Course::push_limit = std::min(Course::push_limit + 1, 32.0);
    }
    episodes_ = falls_ = reward_sum_ = 0;
  }

  void save() {
    policy_.mean = actor_scale_.mean;
    policy_.deviation = actor_scale_.deviation();
    policy_.save("policy/walk.bin");
  }

  const std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
  std::mt19937 random_;
  Policy policy_;
  Network critic_;
  Normalizer actor_scale_{LearnedWalker::kObservations};
  Normalizer critic_scale_{LearnedWalker::kObservations + kPrivileged};
  Adam actor_adam_, critic_adam_;
  VectorXf log_deviation_{LearnedWalker::kActions};  // of the noise that explores new actions
  VectorXf deviation_momentum_ = VectorXf::Zero(LearnedWalker::kActions);
  VectorXf deviation_power_ = VectorXf::Zero(LearnedWalker::kActions);
  std::vector<std::unique_ptr<Course>> courses_;
  Experience experience_;
  MatrixXf actor_input_, critic_input_;
  float rate_ = 5e-4f;
  int updates_ = 0;
  double episodes_ = 0, falls_ = 0, reward_sum_ = 0;
};
}  // namespace

int main(int argc, char** argv) {
  const double hours = argc > 1 ? std::atof(argv[1]) : 1;
  const char* policy_to_continue = argc > 2 ? argv[2] : nullptr;
  char error[500];
  mjModel* model = mj_loadXML("model/apollo.xml", nullptr, error, sizeof error);
  if (!model) {
    std::fprintf(stderr, "%s\n", error);
    return 1;
  }
  Trainer(model, policy_to_continue).run(hours);
  mj_deleteModel(model);
}
