#pragma once

#include <cstddef>
#include <vector>

enum class Mode { naive, tiled, cublas };

struct Input {
  std::size_t m = 0;
  std::size_t k = 0;
  std::size_t n = 0;
  std::vector<float> h_a;
  std::vector<float> h_b;
};

// C = A * B, row-major, размер m * n.
using Output = std::vector<float>;

Output Compute(const Input &input, Mode mode, unsigned tile, unsigned repeat);
