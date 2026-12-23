#pragma once
#include <cmath>
#include <vector>

#include "humanoid/network.hpp"

namespace humanoid {

// Moves a network's weights down their gradient, with a step size of its own for each weight.
class Adam {
 public:
  explicit Adam(const Network& network) : first_(network.zeros()), second_(network.zeros()) {}

  void apply(Network& network, const std::vector<Network::Layer>& gradient, float rate) {
    ++steps_;
    const float first_bias = 1 - std::pow(0.9f, float(steps_));
    const float second_bias = 1 - std::pow(0.999f, float(steps_));
    const auto move = [&](auto& value, auto& momentum, auto& power, const auto& slope) {
      momentum = 0.9f * momentum + 0.1f * slope;
      power = 0.999f * power + 0.001f * slope.cwiseAbs2();
      value.array() -=
          rate * (momentum.array() / first_bias) / ((power.array() / second_bias).sqrt() + 1e-5f);
    };
    for (size_t i = 0; i < gradient.size(); ++i) {
      move(network.layers()[i].weight, first_[i].weight, second_[i].weight, gradient[i].weight);
      move(network.layers()[i].bias, first_[i].bias, second_[i].bias, gradient[i].bias);
    }
  }

 private:
  std::vector<Network::Layer> first_, second_;
  int steps_ = 0;
};

inline void addTo(std::vector<Network::Layer>& sum, const std::vector<Network::Layer>& part) {
  for (size_t i = 0; i < sum.size(); ++i) {
    sum[i].weight += part[i].weight;
    sum[i].bias += part[i].bias;
  }
}

}  // namespace humanoid
