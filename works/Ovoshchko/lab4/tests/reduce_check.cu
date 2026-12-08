#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_utils.h"
#include "kernels/kernels.h"

namespace {

void CheckMean(const std::vector<float> &values, float *mean) {
  const std::size_t bytes = values.size() * sizeof(float);
  const auto input = lab4::AllocateDevice(bytes);
  CUDA_CHECK(
      cudaMemcpy(input.get(), values.data(), bytes, cudaMemcpyHostToDevice));
  lab4::ReduceMse(input.get(), values.size(), mean);
  float actual;
  CUDA_CHECK(cudaMemcpy(&actual, mean, sizeof(actual), cudaMemcpyDeviceToHost));

  const thrust::device_ptr<const float> begin(input.get());
  const double expected = thrust::reduce(begin, begin + values.size(), 0.0,
                                         thrust::plus<double>()) /
                          static_cast<double>(values.size());
  const double error = std::abs(actual - expected);
  const double tolerance = 1e-6 + 1e-5 * std::abs(expected);
  std::cout << "n=" << values.size() << " mse=" << actual
            << " thrust_mean=" << expected << " abs_error=" << error << '\n';
  if (!std::isfinite(actual) || error > tolerance) {
    throw std::runtime_error("Reduce failed for n=" +
                             std::to_string(values.size()));
  }
}

}  // namespace

int main() {
  try {
    std::mt19937 random(17);
    std::uniform_real_distribution<float> distribution(0.0f, 3.0f);
    const auto mean = lab4::AllocateDevice(sizeof(float));
    std::cout << std::setprecision(9);
    for (const std::size_t count : {1U, 37U, 256U, 257U, 513U, 2049U}) {
      std::vector<float> values(count);
      for (std::size_t i = 0; i < count; ++i) {
        values[i] = count == 2049 ? distribution(random)
                                  : static_cast<float>(i % 11 + 1) * 0.125f;
      }
      CheckMean(values, mean.get());
    }
    std::cout << "Reduce checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
