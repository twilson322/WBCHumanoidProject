// Trains the walking policy with proximal policy optimization (PPO) on every core, no graphics card needed.
// Usage: train <hours> [policy file to continue from]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>

#include "humanoid/learned_walker.hpp"

using namespace humanoid;

namespace {
constexpr int kEnvironments = 160, kHorizon = 40, kEpochs = 4, kMinibatches = 4;
constexpr float kDiscount = 0.985f, kTrace = 0.95f, kClip = 0.2f, kTargetKl = 0.012f;
constexpr double kPhysicsStep = 0.004, kEpisodeSeconds = 16;
constexpr int kPrivileged = 3 + 12 + 3;  // push, leg motor strengths, friction, load, height error: seen by the critic only

struct ModelDeleter { void operator()(mjModel* m) const { mj_deleteModel(m); } };
struct DataDeleter { void operator()(mjData* d) const { mj_deleteData(d); } };

// One robot that walks, gets shoved and loses motor strength, over and over.
class Course {
 public:
  Course(const mjModel* nominal, const GaitReference& reference, unsigned seed)
      : nominal_(nominal), model_(mj_copyModel(nullptr, nominal)), robot_(nominal), walker_(robot_, reference), random_(seed) {
    model_->opt.timestep = kPhysicsStep;
    model_->opt.iterations = 6;
    model_->opt.ls_iterations = 8;
    data_.reset(mj_makeData(model_.get()));
    torso_ = mj_name2id(nominal, mjOBJ_BODY, "torso_link");
    for (int side = 0; side < 2; ++side) sole_[side] = mj_name2id(nominal, mjOBJ_GEOM, side ? "collision_r_sole" : "collision_l_sole");
    reset();
  }

  VectorXf observe() {
    RobotState seen = state();
    const auto noise = [&](double size) { return size * normal_(random_); };
    for (int axis = 0; axis < 3; ++axis) seen.v[axis] += noise(0.03), seen.v[3 + axis] += noise(0.02);
    const Eigen::Quaterniond tilt = Eigen::Quaterniond(1, noise(0.004), noise(0.004), 0).normalized();
    const Eigen::Quaterniond base = tilt * Eigen::Quaterniond(seen.q[3], seen.q[4], seen.q[5], seen.q[6]);
    seen.q.segment<4>(3) << base.w(), base.x(), base.y(), base.z();
    for (int i = 6; i < seen.v.size(); ++i) seen.v[i] += noise(0.02);
    return walker_.observe(seen);
  }

  VectorXf privileged() const {
    VectorXf out(kPrivileged);
    out << push_.cast<float>() / 200, strength_.tail(12).cast<float>(), float(friction_), float(payload_ / 10),
        float(10 * (data_->qpos[2] - walker_.referencePose().height));
    return out;
  }

  // Applies the action for one policy period and returns its reward.
  float step(const VectorXf& action, bool* fell, bool* timed_out) {
    const VectorXf change = action - last_action_;
    last_action_ = action;
    walker_.act(action);
    const mjModel* m = model_.get();
    mjData* d = data_.get();
    double effort = 0;
    std::array<double, 2> load = {0, 0};
    const int substeps = int(std::lround(LearnedWalker::kPolicyPeriod / kPhysicsStep));
    for (int i = 0; i < substeps; ++i) {
      const double t = d->time;
      if (t >= fault_time_ && fault_joint_ >= 0) strength_[fault_joint_] = fault_strength_;
      push_ = t >= push_time_ && t < push_time_ + push_length_ ? push_force_ : Vector3d::Zero();
      if (t > push_time_ + push_length_) schedulePush(t);
      const VectorXd wanted = walker_.torque(Eigen::Map<VectorXd>(d->qpos + 7, m->nu), Eigen::Map<VectorXd>(d->qvel + 6, m->nu));
      torque_ += (1 - std::exp(-kPhysicsStep / lag_)) * (wanted - torque_);
      Eigen::Map<VectorXd>(d->ctrl, m->nu) = torque_.cwiseProduct(strength_);
      Eigen::Map<Vector3d>(d->xfrc_applied + 6 * torso_) = push_;
      mj_step(m, d);
      effort += torque_.cwiseQuotient(robot_.torqueLimit()).tail(12).squaredNorm() / substeps;
    }
    for (int i = 0; i < d->ncon; ++i)
      for (int side = 0; side < 2; ++side)
        if (d->contact[i].geom[0] == sole_[side] || d->contact[i].geom[1] == sole_[side]) load[side] += 1;

    const RobotState now = state();
    const Matrix3d base = Eigen::Quaterniond(now.q[3], now.q[4], now.q[5], now.q[6]).toRotationMatrix();
    const double yaw = yawOf(base);
    const Vector2d ahead(std::cos(yaw), std::sin(yaw)), across(-ahead.y(), ahead.x());
    // The body sways within each step, so speed is judged after smoothing over about one step.
    smooth_velocity_ += 0.06 * (Vector3d(now.v.head<2>().dot(ahead), now.v.head<2>().dot(across), (base * now.v.segment<3>(3)).z()) - smooth_velocity_);
    const auto& pose = walker_.referencePose();
    double joint_error = 0;
    for (const int joint : walker_.driven()) joint_error += std::pow(now.q[7 + joint] - pose.joints[joint], 2);
    const double upright = (base.transpose() * Vector3d::UnitZ()).head<2>().squaredNorm();
    double contact = 0;
    for (int side = 0; side < 2; ++side) contact += (pose.load[side] > 60) == (load[side] > 0) ? 0.5 : 0;
    const Vector2d speed_error(smooth_velocity_[0] - command_.forward, smooth_velocity_[1] - command_.sideways);
    const double reward = 0.4 * std::exp(-20 * speed_error.squaredNorm()) + 0.15 * std::exp(-8 * std::pow(smooth_velocity_[2] - command_.turn, 2)) +
                          0.2 * std::exp(-2.5 * joint_error) + 0.1 * std::exp(-25 * upright) + 0.05 * std::exp(-60 * std::pow(now.q[2] - pose.height, 2)) +
                          0.1 * contact + 0.15 - 0.004 * change.squaredNorm() - 0.001 * action.squaredNorm() - 0.02 * effort;
    *fell = now.q[2] < 0.7 || base(2, 2) < 0.7 || !std::isfinite(now.q[2]);
    *timed_out = !*fell && d->time > kEpisodeSeconds;
    if (d->time > command_until_) newCommand();
    return float(std::max(0.0, reward));
  }

  void reset() {
    const auto between = [&](double low, double high) { return std::uniform_real_distribution<double>(low, high)(random_); };
    mjModel* m = model_.get();
    const mjModel* n = nominal_;
    friction_ = between(0.45, 1.0);
    payload_ = between(0, 1) < 0.5 ? 0 : between(0, 10);
    lag_ = between(0.001, 0.004);
    const double before = n->body_mass[torso_], after = before + payload_;
    m->body_mass[torso_] = after;
    Eigen::Map<const Vector3d> center(n->body_ipos + 3 * torso_);
    Eigen::Map<Vector3d>(m->body_ipos + 3 * torso_) = center + payload_ / after * (Vector3d(0.30, 0, 0.12) - center);
    for (int i = 0; i < m->npair; ++i)
      if (m->pair_dim[i] == 4) m->pair_friction[5 * i] = m->pair_friction[5 * i + 1] = friction_;
    strength_ = VectorXd::Constant(m->nu, 1);
    fault_joint_ = between(0, 1) < 0.5 ? m->nu - 12 + int(between(0, 11.999)) : -1;
    fault_strength_ = between(0.2, 0.9);
    fault_time_ = between(1, 8);
    newCommand();
    walker_.reset(between(0, 1), command_);
    last_action_.setZero(LearnedWalker::kActions);
    const auto& pose = walker_.referencePose();
    mjData* d = data_.get();
    mj_resetData(m, d);
    d->qpos[2] = pose.height + 0.005;
    d->qpos[3] = 1;
    d->qvel[0] = command_.forward;
    Eigen::Map<VectorXd>(d->qpos + 7, m->nu) = pose.joints;
    Eigen::Map<VectorXd>(d->qvel + 6, m->nu) = pose.joint_rates;
    torque_ = walker_.torque(pose.joints, pose.joint_rates);
    smooth_velocity_ << command_.forward, command_.sideways, command_.turn;
    d->time = between(0, 2);
    schedulePush(d->time);
    command_until_ = between(5, 12);
    mj_forward(m, d);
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
    const auto between = [&](double low, double high) { return std::uniform_real_distribution<double>(low, high)(random_); };
    command_ = {between(0, 0.8), between(-0.12, 0.12), between(-0.25, 0.25)};
    if (between(0, 1) < 0.4) command_.sideways = command_.turn = 0;
    command_until_ = data_ ? data_->time + between(4, 10) : 0;
    walker_.setCommand(command_);
  }

  void schedulePush(double now) {
    const auto between = [&](double low, double high) { return std::uniform_real_distribution<double>(low, high)(random_); };
    push_length_ = 0.1;
    push_time_ = now + between(1.5, 5);
    const double angle = between(0, 2 * M_PI), force = between(0, push_limit) / push_length_;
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
  Vector3d push_ = Vector3d::Zero(), push_force_ = Vector3d::Zero(), smooth_velocity_ = Vector3d::Zero();
  double friction_ = 0.8, payload_ = 0, lag_ = 0.002, push_time_ = 0, push_length_ = 0.1, command_until_ = 0;
  double fault_time_ = 0, fault_strength_ = 1;
  int fault_joint_ = -1, torso_ = 0;
  std::array<int, 2> sole_;
};
double Course::push_limit = 6;

void inParallel(int count, const std::function<void(int)>& job) {
  const int workers = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> threads;
  const auto work = [&](int worker) { for (int i = worker; i < count; i += workers) job(i); };
  for (int worker = 1; worker < workers; ++worker) threads.emplace_back(work, worker);
  work(0);
  for (auto& thread : threads) thread.join();
}

struct Adam {
  std::vector<Network::Layer> first, second;
  explicit Adam(const Network& network) : first(network.zeros()), second(network.zeros()) {}
  void apply(Network& network, const std::vector<Network::Layer>& gradient, float rate, int step) {
    const float a = 1 - std::pow(0.9f, float(step)), b = 1 - std::pow(0.999f, float(step));
    const auto move = [&](auto& value, auto& m, auto& v, const auto& g) {
      m = 0.9f * m + 0.1f * g;
      v = 0.999f * v + 0.001f * g.cwiseAbs2();
      value.array() -= rate * (m.array() / a) / ((v.array() / b).sqrt() + 1e-5f);
    };
    for (size_t i = 0; i < gradient.size(); ++i) {
      move(network.layers()[i].weight, first[i].weight, second[i].weight, gradient[i].weight);
      move(network.layers()[i].bias, first[i].bias, second[i].bias, gradient[i].bias);
    }
  }
};

void add(std::vector<Network::Layer>& sum, const std::vector<Network::Layer>& part) {
  for (size_t i = 0; i < sum.size(); ++i) sum[i].weight += part[i].weight, sum[i].bias += part[i].bias;
}

void limitNorm(std::vector<Network::Layer>& gradient, float limit) {
  float square = 0;
  for (const auto& layer : gradient) square += layer.weight.squaredNorm() + layer.bias.squaredNorm();
  const float scale = std::min(1.0f, limit / (std::sqrt(square) + 1e-6f));
  for (auto& layer : gradient) layer.weight *= scale, layer.bias *= scale;
}

// Running mean and variance of the observations.
struct Normalizer {
  VectorXf mean, variance;
  double count = 1e-4;
  explicit Normalizer(int size) : mean(VectorXf::Zero(size)), variance(VectorXf::Ones(size)) {}
  void add(const MatrixXf& batch) {
    const VectorXf batch_mean = batch.rowwise().mean();
    const VectorXf batch_variance = (batch.colwise() - batch_mean).cwiseAbs2().rowwise().mean();
    const double n = batch.cols(), total = count + n;
    const VectorXf shift = batch_mean - mean;
    variance = float(count / total) * variance + float(n / total) * batch_variance + float(count * n / (total * total)) * shift.cwiseAbs2();
    mean += float(n / total) * shift;
    count = std::min(total, 2e7);
  }
  VectorXf deviation() const { return (variance.array() + 1e-4f).sqrt(); }
  MatrixXf apply(const MatrixXf& x) const {
    return ((x.colwise() - mean).array().colwise() / deviation().array()).max(-8).min(8).matrix();
  }
};
}  // namespace

int main(int argc, char** argv) {
  const double hours = argc > 1 ? std::atof(argv[1]) : 1;
  char error[500];
  mjModel* model = mj_loadXML("model/apollo.xml", nullptr, error, sizeof error);
  if (!model) return std::fprintf(stderr, "%s\n", error), 1;
  std::mt19937 random(5);
  Policy policy;
  Normalizer actor_scale(LearnedWalker::kObservations), critic_scale(LearnedWalker::kObservations + kPrivileged);
  if (argc > 2) {
    policy = Policy::load(argv[2]);
    actor_scale.mean = policy.mean;
    actor_scale.variance = policy.deviation.cwiseAbs2();
    actor_scale.count = 1e7;
    Course::push_limit = 25;
  } else {
    policy.reference = GaitReference::record(model);
    policy.network = Network({LearnedWalker::kObservations, 192, 128, LearnedWalker::kActions}, 0.01f, random);
  }
  std::printf("gait period %.3f s\n", policy.reference.period);
  Network& actor = policy.network;
  Network critic({LearnedWalker::kObservations + kPrivileged, 192, 128, 1}, 1, random);
  VectorXf log_deviation = VectorXf::Constant(LearnedWalker::kActions, std::log(argc > 2 ? 0.3f : 0.5f));
  VectorXf log_first = VectorXf::Zero(LearnedWalker::kActions), log_second = log_first;
  Adam actor_step(actor), critic_step(critic);

  std::vector<std::unique_ptr<Course>> courses;
  for (int i = 0; i < kEnvironments; ++i) courses.push_back(std::make_unique<Course>(model, policy.reference, 100 + i));

  const int samples = kEnvironments * kHorizon, workers = std::max(1u, std::thread::hardware_concurrency());
  MatrixXf seen(LearnedWalker::kObservations, samples), full(LearnedWalker::kObservations + kPrivileged, samples),
      actions(LearnedWalker::kActions, samples), means(LearnedWalker::kActions, samples);
  VectorXf rewards(samples), values(samples), next_values(samples), log_odds(samples);
  std::vector<char> ends(samples);
  float rate = 5e-4f;
  int updates = 0;
  const auto begin = std::chrono::steady_clock::now();
  const auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() / 3600; };

  double episodes = 0, falls = 0, reward_sum = 0;
  for (int iteration = 0; elapsed() < hours; ++iteration) {
    const VectorXf deviation = log_deviation.array().exp();
    std::vector<unsigned> seeds(kEnvironments);
    for (auto& seed : seeds) seed = random();
    std::vector<int> fall_count(kEnvironments), end_count(kEnvironments);
    inParallel(kEnvironments, [&](int e) {
      std::mt19937 local(seeds[e]);
      std::normal_distribution<float> normal;
      Course& course = *courses[e];
      for (int t = 0; t < kHorizon; ++t) {
        const int k = e * kHorizon + t;
        const VectorXf observation = course.observe();
        seen.col(k) = observation;
        full.col(k) << observation, course.privileged();
        means.col(k) = actor.evaluate(actor_scale.apply(observation));
        values[k] = critic.evaluate(critic_scale.apply(full.col(k)))(0);
        const VectorXf noise = VectorXf::NullaryExpr(LearnedWalker::kActions, [&] { return normal(local); });
        actions.col(k) = means.col(k) + deviation.cwiseProduct(noise);
        log_odds[k] = -0.5f * noise.squaredNorm() - log_deviation.sum();
        bool fell = false, timed_out = false;
        rewards[k] = course.step(actions.col(k), &fell, &timed_out);
        ends[k] = fell || timed_out;
        next_values[k] = 0;
        if (timed_out || (t + 1 == kHorizon && !fell)) {
          VectorXf after(full.rows());
          after << course.observe(), course.privileged();
          next_values[k] = critic.evaluate(critic_scale.apply(after))(0);
        }
        if (ends[k]) fall_count[e] += fell, ++end_count[e], course.reset();
      }
    });
    for (int e = 0; e < kEnvironments; ++e) falls += fall_count[e], episodes += end_count[e];
    reward_sum += rewards.mean();

    // Generalized advantage estimates.
    VectorXf advantages(samples), returns(samples);
    for (int e = 0; e < kEnvironments; ++e) {
      float running = 0;
      for (int t = kHorizon; t-- > 0;) {
        const int k = e * kHorizon + t;
        const bool last = t + 1 == kHorizon || ends[k];
        const float following = last ? next_values[k] : values[k + 1];
        running = rewards[k] + kDiscount * following - values[k] + (last ? 0 : kDiscount * kTrace * running);
        advantages[k] = running;
      }
    }
    returns = advantages + values;
    const float mean = advantages.mean(), spread = std::sqrt((advantages.array() - mean).square().mean()) + 1e-6f;
    advantages = (advantages.array() - mean) / spread;

    const MatrixXf actor_input = actor_scale.apply(seen), critic_input = critic_scale.apply(full);
    std::vector<int> order(samples);
    for (int i = 0; i < samples; ++i) order[i] = i;
    double kl_sum = 0;
    for (int epoch = 0; epoch < kEpochs; ++epoch) {
      std::shuffle(order.begin(), order.end(), random);
      const int size = samples / kMinibatches;
      for (int batch = 0; batch < kMinibatches; ++batch) {
        std::vector<std::vector<Network::Layer>> actor_parts(workers, actor.zeros()), critic_parts(workers, critic.zeros());
        std::vector<VectorXf> log_parts(workers, VectorXf::Zero(LearnedWalker::kActions));
        std::vector<double> kl_parts(workers);
        const VectorXf now = log_deviation.array().exp();
        inParallel(workers, [&](int worker) {
          const int from = batch * size + worker * size / workers, to = batch * size + (worker + 1) * size / workers;
          const std::vector<int> pick(order.begin() + from, order.begin() + to);
          const int n = int(pick.size());
          Network::Trace trace;
          const MatrixXf output = actor.evaluate(actor_input(Eigen::all, pick), trace);
          const MatrixXf error = (actions(Eigen::all, pick) - output).array().colwise() / now.array();
          const VectorXf odds = -0.5f * error.colwise().squaredNorm().transpose().array() - log_deviation.sum();
          const VectorXf ratio = (odds - log_odds(pick)).array().min(5).exp();
          const VectorXf advantage = advantages(pick);
          VectorXf weight(n);  // derivative of the clipped objective with respect to each log probability
          for (int i = 0; i < n; ++i) {
            const bool clipped = (advantage[i] > 0 && ratio[i] > 1 + kClip) || (advantage[i] < 0 && ratio[i] < 1 - kClip);
            weight[i] = clipped ? 0 : advantage[i] * ratio[i];
          }
          const MatrixXf slope = (error.array().colwise() / now.array()).rowwise() * weight.transpose().array();
          actor.backpropagate(trace, -slope / float(size), actor_parts[worker]);
          log_parts[worker] = -((error.array().square() - 1).rowwise() * weight.transpose().array()).rowwise().sum() / float(size);
          const MatrixXf old_error = (output - means(Eigen::all, pick)).array().colwise() / now.array();
          kl_parts[worker] = 0.5 * old_error.squaredNorm() / size;
          const MatrixXf value = critic.evaluate(critic_input(Eigen::all, pick), trace);
          critic.backpropagate(trace, (value.transpose() - returns(pick)).transpose() / float(size), critic_parts[worker]);
        });
        for (int worker = 1; worker < workers; ++worker) {
          add(actor_parts[0], actor_parts[worker]);
          add(critic_parts[0], critic_parts[worker]);
          log_parts[0] += log_parts[worker];
        }
        double kl = 0;
        for (const double part : kl_parts) kl += part;
        kl_sum += kl;
        ++updates;
        limitNorm(actor_parts[0], 1);
        limitNorm(critic_parts[0], 1);
        actor_step.apply(actor, actor_parts[0], rate, updates);
        critic_step.apply(critic, critic_parts[0], std::max(rate, 3e-4f), updates);
        constexpr float kEntropy = 0.002f;
        const VectorXf g = log_parts[0].array() - kEntropy;
        log_first = 0.9f * log_first + 0.1f * g;
        log_second = 0.999f * log_second + 0.001f * g.cwiseAbs2();
        log_deviation.array() -= rate * log_first.array() / (log_second.array().sqrt() + 1e-5f);
        log_deviation = log_deviation.cwiseMax(std::log(0.08f)).cwiseMin(std::log(0.8f));
      }
    }
    const double kl_mean = kl_sum / (kEpochs * kMinibatches);
    if (kl_mean > 1.5 * kTargetKl) rate = std::max(5e-5f, rate / 1.3f);
    else if (kl_mean < kTargetKl / 1.5) rate = std::min(2e-3f, rate * 1.2f);
    actor_scale.add(seen);
    critic_scale.add(full);

    constexpr int kReport = 25;
    if ((iteration + 1) % kReport == 0) {
      const double fall_share = falls / std::max(episodes, 1.0);
      std::printf("%.2f h  %.1f M steps  reward %.3f  episodes %.0f fell %.0f%%  shove %.0f Ns  kl %.4f  rate %.1e  noise %.2f\n", elapsed(),
                  double(iteration + 1) * samples / 1e6, reward_sum / kReport, episodes, 100 * fall_share, Course::push_limit,
                  kl_mean, rate, log_deviation.array().exp().mean());
      std::fflush(stdout);
      if (fall_share < 0.35) Course::push_limit = std::min(Course::push_limit + 1, 32.0);
      episodes = falls = reward_sum = 0;
      policy.mean = actor_scale.mean;
      policy.deviation = actor_scale.deviation();
      policy.save("policy/walk.bin");
    }
  }
  mj_deleteModel(model);
}
