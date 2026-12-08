#include <cuda_runtime.h>

#include <stdexcept>

#include "cuda_utils.h"
#include "kernels/kernels.h"

namespace lab4 {
namespace {

constexpr unsigned int threads_per_block = 256;

__global__ void ComputeMseTermsKernel(const float *predictions,
                                      const float *targets, std::size_t count,
                                      float *squared_errors,
                                      float *prediction_gradient) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const float diff = predictions[index] - targets[index];
    squared_errors[index] = diff * diff;
    prediction_gradient[index] = 2.0f * diff / static_cast<float>(count);
  }
}

__global__ void ReduceMseKernel(const float *squared_errors, std::size_t count,
                                float *mean) {
  __shared__ float sums[threads_per_block];

  const unsigned int tid = threadIdx.x;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;

  sums[tid] = index < count ? squared_errors[index] : 0.0f;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      sums[tid] += sums[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(mean, sums[0] / static_cast<float>(count));
  }
}

__global__ void SgdUpdateKernel(float *parameters, const float *gradients,
                                std::size_t count, float learning_rate) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    parameters[index] -= learning_rate * gradients[index];
  }
}
}  // namespace

void ComputeMseTerms(const float *predictions, const float *targets,
                     std::size_t count, float *squared_errors,
                     float *prediction_gradient) {
  if (count == 0) {
    throw std::invalid_argument("Cannot compute MSE terms for an empty batch");
  }

  const std::size_t blocks = 1 + (count - 1) / threads_per_block;
  ComputeMseTermsKernel<<<blocks, threads_per_block>>>(
      predictions, targets, count, squared_errors, prediction_gradient);
  CUDA_CHECK(cudaGetLastError());
}

void ReduceMse(const float *squared_errors, std::size_t count, float *mean) {
  if (count == 0) {
    throw std::invalid_argument("Cannot reduce an empty batch");
  }

  CUDA_CHECK(cudaMemsetAsync(mean, 0, sizeof(*mean)));
  const std::size_t blocks = 1 + (count - 1) / threads_per_block;
  ReduceMseKernel<<<blocks, threads_per_block>>>(squared_errors, count, mean);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSgdUpdate(float *parameters, const float *gradients,
                     std::size_t count, float learning_rate) {
  if (count == 0) {
    return;
  }

  const std::size_t blocks = 1 + (count - 1) / threads_per_block;
  SgdUpdateKernel<<<blocks, threads_per_block>>>(parameters, gradients, count,
                                                 learning_rate);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab4
