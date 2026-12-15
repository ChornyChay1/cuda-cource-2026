#pragma once

#include <cuda_runtime.h>

#include <vector>

constexpr int features = 512;
constexpr int classes = 100;
constexpr int block_size = 256;
constexpr float epsilon = 1e-5f;

void CheckCuda(cudaError_t status);
int Blocks(int count);

struct DeviceBuffer {
  DeviceBuffer() = default;
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Allocate(int count);
  void Upload(const float* host, int count);
  std::vector<float> Download(int count) const;
  float* data = nullptr;
};

struct LayerNorm {
  void Init(int capacity);
  void Forward(const float* input, const float* gamma, const float* beta,
               int count);
  void InputGradient(const float* grad, const float* gamma, int count,
                     float* input_grad);
  void ParameterGradients(const float* grad, int count, float* gamma_grad,
                          float* beta_grad, bool combined);

  DeviceBuffer normalized;
  DeviceBuffer inverse_std;
  DeviceBuffer output;
};

struct CrossEntropy {
  void Init(int capacity, bool fused);
  void Compute(const float* logits, const float* labels, int count,
               float* losses, bool backward = true);

  DeviceBuffer probabilities;
  DeviceBuffer gradient;
};

void Predict(const float* logits, int count, float* predictions);
std::vector<int> Compact(const std::vector<int>& mask);
