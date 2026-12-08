#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_utils.h"
#include "kernels/kernels.h"
#include "model/mlp.h"

namespace lab4 {
namespace {

constexpr std::size_t kHiddenRowBytes = kHiddenSize * sizeof(float);
constexpr std::size_t kW1Offset = 0;
constexpr std::size_t kB1Offset = kW1Offset + kHiddenSize;
constexpr std::size_t kW2Offset = kB1Offset + kHiddenSize;
constexpr std::size_t kB2Offset = kW2Offset + kHiddenSize;
constexpr std::size_t kParameterCount = kB2Offset + 1;
constexpr std::size_t kParameterBytes = kParameterCount * sizeof(float);
constexpr std::size_t kMaxTensorBatchSize =
    std::numeric_limits<int>::max() / kHiddenSize;

void CheckCudnn(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudnnGetErrorString(status));
  }
}

void CheckCublas(cublasStatus_t status, const char *operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(status));
  }
}

std::size_t ValidateBatchCapacity(std::size_t max_batch_size) {
  if (max_batch_size == 0 || max_batch_size > kMaxTensorBatchSize ||
      max_batch_size >
          std::numeric_limits<std::size_t>::max() / kHiddenRowBytes) {
    throw std::invalid_argument("Invalid maximum batch size");
  }
  return max_batch_size;
}

void SetTensorShape(cudnnTensorDescriptor_t descriptor, int batch,
                    int channels) {
  CheckCudnn(
      cudnnSetTensor4dDescriptor(descriptor, CUDNN_TENSOR_NCHW,
                                 CUDNN_DATA_FLOAT, batch, channels, 1, 1),
      "Configure tensor descriptor");
}

ModelParameters DownloadParameters(const float *buffer) {
  ModelParameters result;
  CUDA_CHECK(cudaMemcpy(result.w1.data(), buffer + kW1Offset, kHiddenRowBytes,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(result.b1.data(), buffer + kB1Offset, kHiddenRowBytes,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(result.w2.data(), buffer + kW2Offset, kHiddenRowBytes,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&result.b2, buffer + kB2Offset, sizeof(float),
                        cudaMemcpyDeviceToHost));
  return result;
}

}  // namespace

Mlp::TensorDescriptor Mlp::CreateTensorDescriptor() {
  cudnnTensorDescriptor_t tensor = nullptr;
  CheckCudnn(cudnnCreateTensorDescriptor(&tensor), "Create tensor descriptor");
  return TensorDescriptor(tensor, cudnnDestroyTensorDescriptor);
}

Mlp::Mlp(std::size_t max_batch_size, std::uint32_t seed)
    : max_batch_size_(ValidateBatchCapacity(max_batch_size)),
      parameters_(AllocateDevice(kParameterBytes)),
      gradients_(AllocateDevice(kParameterBytes)),
      z_(AllocateDevice(max_batch_size_ * kHiddenRowBytes)),
      h_(AllocateDevice(max_batch_size_ * kHiddenRowBytes)),
      predictions_(AllocateDevice(max_batch_size_ * sizeof(float))),
      dh_(AllocateDevice(max_batch_size_ * kHiddenRowBytes)),
      dz_(AllocateDevice(max_batch_size_ * kHiddenRowBytes)),
      batch_ones_(AllocateDevice(max_batch_size_ * sizeof(float))),
      hidden_tensor_desc_(CreateTensorDescriptor()),
      output_tensor_desc_(CreateTensorDescriptor()),
      hidden_bias_desc_(CreateTensorDescriptor()),
      output_bias_desc_(CreateTensorDescriptor()) {
  cublasHandle_t cublas = nullptr;
  CheckCublas(cublasCreate(&cublas), "Create cuBLAS handle");
  cublas_handle_.reset(cublas);

  cudnnHandle_t cudnn = nullptr;
  CheckCudnn(cudnnCreate(&cudnn), "Create cuDNN handle");
  cudnn_handle_.reset(cudnn);

  SetTensorShape(hidden_bias_desc_.get(), 1, kHiddenSize);
  SetTensorShape(output_bias_desc_.get(), 1, 1);

  cudnnActivationDescriptor_t activation = nullptr;
  CheckCudnn(cudnnCreateActivationDescriptor(&activation),
             "Create activation descriptor");
  tanh_desc_.reset(activation);
  CheckCudnn(
      cudnnSetActivationDescriptor(tanh_desc_.get(), CUDNN_ACTIVATION_TANH,
                                   CUDNN_PROPAGATE_NAN, 0.0),
      "Configure tanh activation");

  const std::vector<float> ones(max_batch_size_, 1.0f);
  CUDA_CHECK(cudaMemcpy(batch_ones_.get(), ones.data(),
                        ones.size() * sizeof(float), cudaMemcpyHostToDevice));
  InitializeParameters(seed);
}

void Mlp::InitializeParameters(std::uint32_t seed) {
  const float limit = std::sqrt(6.0f / (kHiddenSize + 1));
  std::mt19937 random(seed);
  std::uniform_real_distribution<float> distribution(-limit, limit);
  ModelParameters parameters;
  for (float &weight : parameters.w1) {
    weight = distribution(random);
  }
  for (float &weight : parameters.w2) {
    weight = distribution(random);
  }
  SetParameters(parameters);
}

void Mlp::SetParameters(const ModelParameters &parameters) {
  last_inputs_ = nullptr;
  float *buffer = parameters_.get();
  CUDA_CHECK(cudaMemcpy(buffer + kW1Offset, parameters.w1.data(),
                        kHiddenRowBytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(buffer + kB1Offset, parameters.b1.data(),
                        kHiddenRowBytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(buffer + kW2Offset, parameters.w2.data(),
                        kHiddenRowBytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(buffer + kB2Offset, &parameters.b2, sizeof(float),
                        cudaMemcpyHostToDevice));
}

ModelParameters Mlp::GetParameters() const {
  return DownloadParameters(parameters_.get());
}

ModelParameters Mlp::GetGradients() const {
  return DownloadParameters(gradients_.get());
}

const float *Mlp::Forward(const float *inputs, std::size_t batch_size) {
  if (inputs == nullptr) {
    throw std::invalid_argument("Input buffer is null");
  }
  if (batch_size == 0 || batch_size > max_batch_size_) {
    throw std::invalid_argument("Batch size is out of range");
  }

  last_inputs_ = nullptr;
  const int batch = static_cast<int>(batch_size);
  SetTensorShape(hidden_tensor_desc_.get(), batch, kHiddenSize);
  SetTensorShape(output_tensor_desc_.get(), batch, 1);
  const float one = 1.0f;
  const float zero = 0.0f;
  const float *w1 = parameters_.get() + kW1Offset;
  const float *b1 = parameters_.get() + kB1Offset;
  const float *w2 = parameters_.get() + kW2Offset;
  const float *b2 = parameters_.get() + kB2Offset;

  CheckCublas(cublasSgemm(cublas_handle_.get(), CUBLAS_OP_N, CUBLAS_OP_N,
                          kHiddenSize, batch, 1, &one, w1, kHiddenSize, inputs,
                          1, &zero, z_.get(), kHiddenSize),
              "Hidden layer multiplication");
  CheckCudnn(cudnnAddTensor(cudnn_handle_.get(), &one, hidden_bias_desc_.get(),
                            b1, &one, hidden_tensor_desc_.get(), z_.get()),
             "Add hidden layer bias");
  CheckCudnn(cudnnActivationForward(cudnn_handle_.get(), tanh_desc_.get(), &one,
                                    hidden_tensor_desc_.get(), z_.get(), &zero,
                                    hidden_tensor_desc_.get(), h_.get()),
             "Hidden layer tanh");

  CheckCublas(cublasSgemm(cublas_handle_.get(), CUBLAS_OP_N, CUBLAS_OP_N, 1,
                          batch, kHiddenSize, &one, w2, 1, h_.get(),
                          kHiddenSize, &zero, predictions_.get(), 1),
              "Output layer multiplication");
  CheckCudnn(
      cudnnAddTensor(cudnn_handle_.get(), &one, output_bias_desc_.get(), b2,
                     &one, output_tensor_desc_.get(), predictions_.get()),
      "Add output layer bias");

  last_inputs_ = inputs;
  last_batch_size_ = batch_size;
  return predictions_.get();
}

void Mlp::Backward(const float *prediction_gradient) {
  if (prediction_gradient == nullptr) {
    throw std::invalid_argument("Prediction gradient buffer is null");
  }
  if (last_inputs_ == nullptr) {
    throw std::logic_error("Backward requires a completed forward pass");
  }

  const int batch = static_cast<int>(last_batch_size_);
  const float one = 1.0f;
  const float zero = 0.0f;
  const float *w2 = parameters_.get() + kW2Offset;
  float *dw1 = gradients_.get() + kW1Offset;
  float *db1 = gradients_.get() + kB1Offset;
  float *dw2 = gradients_.get() + kW2Offset;
  float *db2 = gradients_.get() + kB2Offset;

  CheckCublas(cublasSgemm(cublas_handle_.get(), CUBLAS_OP_N, CUBLAS_OP_T, 1,
                          kHiddenSize, batch, &one, prediction_gradient, 1,
                          h_.get(), kHiddenSize, &zero, dw2, 1),
              "Output layer weight gradient");
  CheckCublas(
      cublasSgemv(cublas_handle_.get(), CUBLAS_OP_N, 1, batch, &one,
                  prediction_gradient, 1, batch_ones_.get(), 1, &zero, db2, 1),
      "Output layer bias gradient");

  CheckCublas(
      cublasSgemm(cublas_handle_.get(), CUBLAS_OP_T, CUBLAS_OP_N, kHiddenSize,
                  batch, 1, &one, w2, 1, prediction_gradient, 1, &zero,
                  dh_.get(), kHiddenSize),
      "Gradient through output layer");
  const auto hidden_desc = hidden_tensor_desc_.get();
  CheckCudnn(cudnnActivationBackward(cudnn_handle_.get(), tanh_desc_.get(),
                                     &one, hidden_desc, h_.get(), hidden_desc,
                                     dh_.get(), hidden_desc, z_.get(), &zero,
                                     hidden_desc, dz_.get()),
             "Hidden layer tanh backward");

  CheckCublas(cublasSgemm(cublas_handle_.get(), CUBLAS_OP_N, CUBLAS_OP_T,
                          kHiddenSize, 1, batch, &one, dz_.get(), kHiddenSize,
                          last_inputs_, 1, &zero, dw1, kHiddenSize),
              "Hidden layer weight gradient");
  CheckCublas(
      cublasSgemv(cublas_handle_.get(), CUBLAS_OP_N, kHiddenSize, batch, &one,
                  dz_.get(), kHiddenSize, batch_ones_.get(), 1, &zero, db1, 1),
      "Hidden layer bias gradient");
}

void Mlp::Step(float learning_rate) {
  last_inputs_ = nullptr;
  LaunchSgdUpdate(parameters_.get(), gradients_.get(), kParameterCount,
                  learning_rate);
}

}  // namespace lab4
