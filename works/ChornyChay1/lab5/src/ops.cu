#include <stdexcept>

#include "ops.h"

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

int Blocks(int count) { return (count + block_size - 1) / block_size; }

DeviceBuffer::~DeviceBuffer() { cudaFree(data); }

void DeviceBuffer::Allocate(int count) {
  CheckCuda(cudaMalloc(&data, count * sizeof(float)));
}

void DeviceBuffer::Upload(const float* host, int count) {
  CheckCuda(
      cudaMemcpy(data, host, count * sizeof(float), cudaMemcpyHostToDevice));
}

std::vector<float> DeviceBuffer::Download(int count) const {
  std::vector<float> host(count);
  CheckCuda(cudaMemcpy(host.data(), data, count * sizeof(float),
                       cudaMemcpyDeviceToHost));
  return host;
}

namespace {

// One block processes one sample. All threads need the result.
__device__ float ReduceRow(float value, bool maximum = false) {
  __shared__ float tile[features];
  int tx = threadIdx.x;
  tile[tx] = value;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step /= 2) {
    if (tx < step) {
      float other = tile[tx + step];
      tile[tx] = maximum ? fmaxf(tile[tx], other) : tile[tx] + other;
    }
    __syncthreads();
  }
  float result = tile[0];
  // Read before the next reduction reuses the same tile.
  __syncthreads();
  return result;
}

__global__ void Normalize(const float* input, const float* gamma,
                          const float* beta, float* normalized,
                          float* inverse_std, float* output) {
  const int feature = threadIdx.x;
  const int row = blockIdx.x;
  const int i = row * features + feature;
  const float centered = input[i] - ReduceRow(input[i]) / features;
  const float variance = ReduceRow(centered * centered) / features;
  const float scale = rsqrtf(variance + epsilon);
  if (feature == 0) {
    inverse_std[row] = scale;
  }
  normalized[i] = centered * scale;
  output[i] = gamma[feature] * normalized[i] + beta[feature];
}

__global__ void NormalizeBackward(const float* grad, const float* gamma,
                                  const float* normalized,
                                  const float* inverse_std, float* input_grad) {
  const int i = blockIdx.x * features + threadIdx.x;
  const float value = grad[i] * gamma[threadIdx.x];
  const float mean = ReduceRow(value) / features;
  const float projection = ReduceRow(value * normalized[i]) / features;
  input_grad[i] =
      inverse_std[blockIdx.x] * (value - mean - normalized[i] * projection);
}

// Baseline: sum over samples separately for gamma and beta.
__global__ void SumColumns(const float* grad, const float* normalized,
                           int count, float* output) {
  const int feature = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0;
  for (int i = feature; i < count * features; i += features) {
    sum += normalized ? grad[i] * normalized[i] : grad[i];
  }
  output[feature] = sum;
}

constexpr int tile_width = 32;
constexpr int tile_height = 8;

__global__ void CombinedGradients(const float* grad, const float* normalized,
                                  int count, float* gamma_grad,
                                  float* beta_grad) {
  __shared__ float gamma_sums[tile_height][tile_width];
  __shared__ float beta_sums[tile_height][tile_width];
  const int tx = threadIdx.x;
  const int row = threadIdx.y;
  const int feature = blockIdx.x * tile_width + tx;
  float gamma_sum = 0;
  float beta_sum = 0;
  for (int sample = row; sample < count; sample += tile_height) {
    const int i = sample * features + feature;
    gamma_sum += grad[i] * normalized[i];
    beta_sum += grad[i];
  }
  gamma_sums[row][tx] = gamma_sum;
  beta_sums[row][tx] = beta_sum;
  __syncthreads();

  // Each column belongs to one feature. Sum over the eight sample rows.
  for (int step = tile_height / 2; step > 0; step /= 2) {
    if (row < step) {
      gamma_sums[row][tx] += gamma_sums[row + step][tx];
      beta_sums[row][tx] += beta_sums[row + step][tx];
    }
    __syncthreads();
  }
  if (row == 0) {
    gamma_grad[feature] = gamma_sums[0][tx];
    beta_grad[feature] = beta_sums[0][tx];
  }
}

// Evaluation only needs the loss. Training also writes probabilities or
// dL/dlogits.
__global__ void SoftmaxLoss(const float* logits, const float* labels, int count,
                            float* losses, float* probabilities,
                            float* gradient) {
  const int row = blockIdx.x;
  const int column = threadIdx.x;
  const int i = row * classes + column;
  const int target = labels[row];
  const float value = column < classes ? logits[i] : -INFINITY;
  const float maximum = ReduceRow(value, true);
  const float numerator = expf(value - maximum);
  const float denominator = ReduceRow(numerator);
  if (column == target) {
    losses[row] = (maximum - value) + logf(denominator);
  }
  if (column < classes && gradient) {
    const float probability = numerator / denominator;
    if (probabilities) {
      probabilities[i] = probability;
    } else {
      gradient[i] = (probability - (column == target)) / count;
    }
  }
}

__global__ void LossBackward(const float* probabilities, const float* labels,
                             int count, float* gradient) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count * classes) {
    gradient[i] =
        (probabilities[i] - (i % classes == labels[i / classes])) / count;
  }
}

constexpr int argmax_threads = 128;

// One block per sample. Keep the smallest class index on ties.
__global__ void Argmax(const float* logits, float* predictions) {
  __shared__ float values[argmax_threads];
  __shared__ int indices[argmax_threads];

  const int row = blockIdx.x;
  const int column = threadIdx.x;
  const float* scores = logits + row * classes;
  const float value = column < classes ? scores[column] : -INFINITY;
  values[column] = isnan(value) ? -INFINITY : value;
  indices[column] = column;
  __syncthreads();

  for (int step = argmax_threads / 2; step > 0; step /= 2) {
    if (column < step) {
      const int other = column + step;
      const float current = values[column];
      const float candidate = values[other];
      if (candidate > current ||
          (candidate == current && indices[other] < indices[column])) {
        values[column] = candidate;
        indices[column] = indices[other];
      }
    }
    __syncthreads();
  }
  if (column == 0) {
    // Preserve the serial comparison behavior when the first score is NaN.
    predictions[row] = isnan(scores[0]) ? 0 : indices[0];
  }
}
}  // namespace

void LayerNorm::Init(int capacity) {
  normalized.Allocate(capacity * features);
  inverse_std.Allocate(capacity);
  output.Allocate(capacity * features);
}

void LayerNorm::Forward(const float* input, const float* gamma,
                        const float* beta, int count) {
  Normalize<<<count, features>>>(input, gamma, beta, normalized.data,
                                 inverse_std.data, output.data);
  CheckCuda(cudaGetLastError());
}

void LayerNorm::InputGradient(const float* grad, const float* gamma, int count,
                              float* input_grad) {
  NormalizeBackward<<<count, features>>>(grad, gamma, normalized.data,
                                         inverse_std.data, input_grad);
  CheckCuda(cudaGetLastError());
}

void LayerNorm::ParameterGradients(const float* grad, int count,
                                   float* gamma_grad, float* beta_grad,
                                   bool combined) {
  if (combined) {
    const dim3 block(tile_width, tile_height);
    CombinedGradients<<<features / tile_width, block>>>(
        grad, normalized.data, count, gamma_grad, beta_grad);
  } else {
    SumColumns<<<features / block_size, block_size>>>(grad, normalized.data,
                                                      count, gamma_grad);
    CheckCuda(cudaGetLastError());
    SumColumns<<<features / block_size, block_size>>>(grad, nullptr, count,
                                                      beta_grad);
  }
  CheckCuda(cudaGetLastError());
}

void CrossEntropy::Init(int capacity, bool fused) {
  if (!fused) {
    probabilities.Allocate(capacity * classes);
  }
  gradient.Allocate(capacity * classes);
}

void CrossEntropy::Compute(const float* logits, const float* labels, int count,
                           float* losses, bool backward) {
  float* grad = backward ? gradient.data : nullptr;
  SoftmaxLoss<<<count, 128>>>(logits, labels, count, losses, probabilities.data,
                              grad);
  CheckCuda(cudaGetLastError());
  if (backward && probabilities.data) {
    LossBackward<<<Blocks(count * classes), block_size>>>(
        probabilities.data, labels, count, gradient.data);
    CheckCuda(cudaGetLastError());
  }
}

void Predict(const float* logits, int count, float* predictions) {
  Argmax<<<count, argmax_threads>>>(logits, predictions);
  CheckCuda(cudaGetLastError());
}
