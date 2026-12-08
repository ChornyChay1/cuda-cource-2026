#pragma once

#include <cublas_v2.h>
#include <cudnn.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "cuda_utils.h"

namespace lab4 {

inline constexpr int kHiddenSize = 16;

struct ModelParameters {
  std::array<float, kHiddenSize> w1{};
  std::array<float, kHiddenSize> b1{};
  std::array<float, kHiddenSize> w2{};
  float b2 = 0.0f;
};

class Mlp {
 public:
  explicit Mlp(std::size_t max_batch_size, std::uint32_t seed = 42);

  // The caller keeps inputs alive through backward. Mlp owns the GPU result.
  const float *Forward(const float *inputs, std::size_t batch_size);

  // Use intermediates from the last Forward and the GPU gradient of its output.
  void Backward(const float *prediction_gradient);
  void Step(float learning_rate);
  ModelParameters GetParameters() const;
  void SetParameters(const ModelParameters &parameters);
  ModelParameters GetGradients() const;

 private:
  using TensorDescriptor =
      std::unique_ptr<std::remove_pointer_t<cudnnTensorDescriptor_t>,
                      decltype(&cudnnDestroyTensorDescriptor)>;
  using ActivationDescriptor =
      std::unique_ptr<std::remove_pointer_t<cudnnActivationDescriptor_t>,
                      decltype(&cudnnDestroyActivationDescriptor)>;
  using CublasHandle = std::unique_ptr<std::remove_pointer_t<cublasHandle_t>,
                                       decltype(&cublasDestroy)>;
  using CudnnHandle = std::unique_ptr<std::remove_pointer_t<cudnnHandle_t>,
                                      decltype(&cudnnDestroy)>;

  static TensorDescriptor CreateTensorDescriptor();
  void InitializeParameters(std::uint32_t seed);

  std::size_t max_batch_size_;
  const float *last_inputs_ = nullptr;
  std::size_t last_batch_size_ = 0;

  DeviceBuffer parameters_;
  DeviceBuffer gradients_;

  DeviceBuffer z_;
  DeviceBuffer h_;
  DeviceBuffer predictions_;
  DeviceBuffer dh_;
  DeviceBuffer dz_;
  DeviceBuffer batch_ones_;

  TensorDescriptor hidden_tensor_desc_;
  TensorDescriptor output_tensor_desc_;
  TensorDescriptor hidden_bias_desc_;
  TensorDescriptor output_bias_desc_;
  ActivationDescriptor tanh_desc_{nullptr, cudnnDestroyActivationDescriptor};
  CublasHandle cublas_handle_{nullptr, cublasDestroy};
  CudnnHandle cudnn_handle_{nullptr, cudnnDestroy};
};

}  // namespace lab4
