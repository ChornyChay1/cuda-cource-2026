#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <vector>

constexpr int hidden_size = 16;
constexpr int w1 = 0;
constexpr int b1 = w1 + hidden_size;
constexpr int w2 = b1 + hidden_size;
constexpr int b2 = w2 + hidden_size;
constexpr int parameter_count = b2 + 1;
constexpr int block_size = 256;
constexpr float pi = 3.14159265358979323846f;

void CheckCuda(cudaError_t status);

struct DeviceBuffer {
  DeviceBuffer() = default;
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Allocate(int count);
  void Upload(const float* host, int count);
  void Download(float* host, int count) const;
  std::vector<float> Download(int count) const;

  float* data = nullptr;
};

struct GpuReduce {
  void Init(int max_count);
  void Sum(const float* input, int count, float* result, float scale = 1.0f);

  DeviceBuffer first;
  DeviceBuffer second;
};

struct Model {
  Model() = default;
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  void Init(int capacity);
  void Forward(const float* x, int count);
  void Loss(const float* y, int count, float* mean_loss);
  void Backward(const float* x, int count);
  void Update(float lr);

  DeviceBuffer parameters;
  DeviceBuffer gradients;
  DeviceBuffer prediction;

 private:
  void Gemm(cublasOperation_t op_a, cublasOperation_t op_b, int m, int n, int k,
            const float* a, int a_stride, const float* b, int b_stride,
            float* out);
  void BiasGradient(const float* input, int channels, int count, float* out);

  cublasHandle_t blas = nullptr;
  cudnnHandle_t dnn = nullptr;
  cudnnTensorDescriptor_t hidden_desc = nullptr;
  cudnnActivationDescriptor_t tanh_desc = nullptr;
  int descriptor_count = 0;
  DeviceBuffer pre_activation;
  DeviceBuffer hidden;
  DeviceBuffer hidden_grad;
  DeviceBuffer pre_activation_grad;
  DeviceBuffer prediction_grad;
  DeviceBuffer squared_errors;
  DeviceBuffer ones;
  GpuReduce reduce;
};
