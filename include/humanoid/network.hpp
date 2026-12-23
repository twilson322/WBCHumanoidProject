#pragma once
#include <Eigen/Dense>
#include <iosfwd>
#include <random>
#include <vector>

namespace humanoid {

using Eigen::MatrixXf;
using Eigen::VectorXf;

// A small fully connected network with ELU hidden layers. Samples are columns.
class Network {
 public:
  struct Layer {
    MatrixXf weight;
    VectorXf bias;
  };
  struct Trace {
    std::vector<MatrixXf> values;
  };  // each layer's output, starting with the input

  Network() = default;
  Network(const std::vector<int>& sizes, float output_scale, std::mt19937& random);

  MatrixXf evaluate(const MatrixXf& input) const;
  const MatrixXf& evaluate(const MatrixXf& input, Trace& trace) const;
  // Adds the gradient of the loss to `gradient`, given its derivative with respect to each output.
  void backpropagate(const Trace& trace, const MatrixXf& output_gradient,
                     std::vector<Layer>& gradient) const;

  std::vector<Layer>& layers() { return layers_; }
  const std::vector<Layer>& layers() const { return layers_; }
  std::vector<Layer> zeros() const;

  void write(std::ostream& out) const;
  void read(std::istream& in);

 private:
  std::vector<Layer> layers_;
};

void writeMatrix(std::ostream& out, const MatrixXf& matrix);
MatrixXf readMatrix(std::istream& in);

}  // namespace humanoid
