#include "humanoid/network.hpp"

#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace humanoid {
namespace {
MatrixXf elu(const MatrixXf& x) {
  return (x.array() > 0).select(x.array(), x.array().min(0).exp() - 1).matrix();
}
}  // namespace

void writeMatrix(std::ostream& out, const MatrixXf& matrix) {
  const std::int32_t size[2] = {std::int32_t(matrix.rows()), std::int32_t(matrix.cols())};
  out.write(reinterpret_cast<const char*>(size), sizeof size);
  out.write(reinterpret_cast<const char*>(matrix.data()), matrix.size() * sizeof(float));
}

MatrixXf readMatrix(std::istream& in) {
  std::int32_t size[2] = {0, 0};
  in.read(reinterpret_cast<char*>(size), sizeof size);
  if (!in || size[0] < 0 || size[1] < 0 || size[0] > 1 << 16 || size[1] > 1 << 16) {
    throw std::runtime_error("the policy file is damaged");
  }
  MatrixXf matrix(size[0], size[1]);
  in.read(reinterpret_cast<char*>(matrix.data()), matrix.size() * sizeof(float));
  if (!in) {
    throw std::runtime_error("the policy file ends early");
  }
  return matrix;
}

Network::Network(const std::vector<int>& sizes, float output_scale, std::mt19937& random) {
  std::normal_distribution<float> normal;
  for (size_t i = 0; i + 1 < sizes.size(); ++i) {
    // Orthogonal starting weights keep signals the same size from layer to layer.
    const int large = std::max(sizes[i], sizes[i + 1]);
    const int small = std::min(sizes[i], sizes[i + 1]);
    const MatrixXf noise = MatrixXf::NullaryExpr(large, small, [&] { return normal(random); });
    const MatrixXf basis =
        Eigen::HouseholderQR<MatrixXf>(noise).householderQ() * MatrixXf::Identity(large, small);
    const float scale = i + 2 == sizes.size() ? output_scale : std::sqrt(2.0f);
    layers_.push_back({scale * (sizes[i + 1] >= sizes[i] ? basis : MatrixXf(basis.transpose())),
                       VectorXf::Zero(sizes[i + 1])});
  }
}

MatrixXf Network::evaluate(const MatrixXf& input) const {
  MatrixXf value = input;
  for (size_t i = 0; i < layers_.size(); ++i) {
    MatrixXf next = (layers_[i].weight * value).colwise() + layers_[i].bias;
    value = i + 1 < layers_.size() ? elu(next) : next;
  }
  return value;
}

const MatrixXf& Network::evaluate(const MatrixXf& input, Trace& trace) const {
  trace.values.resize(layers_.size() + 1);
  trace.values[0] = input;
  for (size_t i = 0; i < layers_.size(); ++i) {
    trace.values[i + 1].noalias() = layers_[i].weight * trace.values[i];
    trace.values[i + 1].colwise() += layers_[i].bias;
    if (i + 1 < layers_.size()) {
      trace.values[i + 1] = elu(trace.values[i + 1]);
    }
  }
  return trace.values.back();
}

void Network::backpropagate(const Trace& trace, const MatrixXf& output_gradient,
                            std::vector<Layer>& gradient) const {
  MatrixXf error = output_gradient;
  for (size_t i = layers_.size(); i-- > 0;) {
    gradient[i].weight.noalias() += error * trace.values[i].transpose();
    gradient[i].bias += error.rowwise().sum();
    if (i == 0) {
      break;
    }
    const auto slope =
        (trace.values[i].array() > 0)
            .select(MatrixXf::Ones(trace.values[i].rows(), trace.values[i].cols()).array(),
                    trace.values[i].array() + 1);
    error = ((layers_[i].weight.transpose() * error).array() * slope).matrix().eval();
  }
}

std::vector<Network::Layer> Network::zeros() const {
  std::vector<Layer> out;
  for (const Layer& layer : layers_) {
    out.push_back({MatrixXf::Zero(layer.weight.rows(), layer.weight.cols()),
                   VectorXf::Zero(layer.bias.size())});
  }
  return out;
}

void Network::write(std::ostream& out) const {
  const std::int32_t count = layers_.size();
  out.write(reinterpret_cast<const char*>(&count), sizeof count);
  for (const Layer& layer : layers_) {
    writeMatrix(out, layer.weight);
    writeMatrix(out, layer.bias);
  }
}

void Network::read(std::istream& in) {
  std::int32_t count = 0;
  in.read(reinterpret_cast<char*>(&count), sizeof count);
  if (!in || count < 1 || count > 16) {
    throw std::runtime_error("the policy file is damaged");
  }
  layers_.resize(count);
  for (Layer& layer : layers_) {
    layer.weight = readMatrix(in);
    layer.bias = readMatrix(in);
  }
}

}  // namespace humanoid
