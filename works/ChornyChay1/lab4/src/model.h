#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <math_constants.h>

#include <vector>

constexpr int hidden_size = 16;
// Offsets of weights and biases in the flat parameter and gradient arrays.
constexpr int w1 = 0;
constexpr int b1 = w1 + hidden_size;
constexpr int w2 = b1 + hidden_size;
constexpr int b2 = w2 + hidden_size;
constexpr int parameter_count = b2 + 1;
constexpr int block_size = 256;
constexpr float pi = CUDART_PI_F;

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

  // Alternate between these buffers when reducing partial sums.
  DeviceBuffer first;
  DeviceBuffer second;
};

struct Model {
  Model() = default;
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  void Init(int capacity);
  void InitForTraining(int capacity);
  void Forward(const float* x, int count);
  void Loss(const float* y, int count, float* mean_loss);
  void Backward(const float* x, int count);
  void Update(float lr);

  DeviceBuffer parameters;
  DeviceBuffer gradients;
  DeviceBuffer prediction;

 private:
  // C = A * B for contiguous column-major matrices, optionally transposed.
  void Gemm(int m, int n, int k, const float* a, const float* b, float* out,
            cublasOperation_t op_a = CUBLAS_OP_N,
            cublasOperation_t op_b = CUBLAS_OP_N);
  void Linear(const float* input, const float* weights, const float* bias,
              int in_channels, int out_channels, int count, float* output);
  void FirstLayerGradient(const float* x, int count);
  void BiasGradient(const float* input, int channels, int count, float* out);

  cublasHandle_t blas = nullptr;
  cudnnHandle_t dnn = nullptr;
  cudnnTensorDescriptor_t hidden_desc = nullptr;
  cudnnActivationDescriptor_t tanh_desc = nullptr;
  int descriptor_count = 0;
  // Forward intermediates: Z and H = tanh(Z).
  DeviceBuffer pre_activation;
  DeviceBuffer hidden;

  // Backward intermediates: dY, dH and dZ.
  DeviceBuffer prediction_grad;
  DeviceBuffer hidden_grad;
  DeviceBuffer pre_activation_grad;

  // Workspace for the loss and bias-gradient reductions.
  DeviceBuffer squared_errors;
  DeviceBuffer ones;
  GpuReduce reduce;
};
