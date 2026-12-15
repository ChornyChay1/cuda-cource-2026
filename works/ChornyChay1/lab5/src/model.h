#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cudnn.h>

#include <random>

#include "data.h"
#include "ops.h"

constexpr int flattened = 128 * 4 * 4;

struct Layer {
  void Init(int inputs, int outputs, int& offset, int kernel = 1);
  void InitWeights(float* parameters, std::mt19937& rng) const;
  int in_channels = 0;
  int out_channels = 0;
  int fan_in = 0;
  int weights = 0;
  int bias = 0;
  DeviceBuffer output;
};

struct Convolution {
  ~Convolution();
  void Init(int capacity, int inputs, int outputs, int size, bool pool,
            int& offset);
  void SetBatch(int count);
  void InitHalf();
  void SetHalfBatch(int count);
  float* Output();

  Layer layer;
  int side = 0;
  int batch = 0;
  DeviceBuffer pooled;
  cudnnTensorDescriptor_t input_desc = nullptr;
  cudnnTensorDescriptor_t output_desc = nullptr;
  cudnnTensorDescriptor_t pooled_desc = nullptr;
  cudnnTensorDescriptor_t bias_desc = nullptr;
  cudnnFilterDescriptor_t filter = nullptr;
  cudnnConvolutionDescriptor_t convolution = nullptr;
  cudnnTensorDescriptor_t half_input_desc = nullptr;
  cudnnTensorDescriptor_t half_output_desc = nullptr;
  cudnnFilterDescriptor_t half_filter = nullptr;
  cudnnConvolutionDescriptor_t half_convolution = nullptr;
};

struct Model {
  ~Model();
  void Init(int capacity, bool fp16);
  std::vector<float> InitForTraining(int capacity, int seed, bool fused,
                                     bool fp16);
  void Forward(const float* images, int count);
  void Backward(const float* images, int count, bool combined);
  void Update(float lr);

  Convolution conv[5];
  Layer linear1;
  Layer linear2;
  Layer linear3;
  LayerNorm norm;
  CrossEntropy loss;
  int gamma = 0;
  int beta = 0;
  int parameter_count = 0;
  DeviceBuffer parameters;
  DeviceBuffer gradients;
  DeviceBuffer velocity;
  DeviceBuffer norm_grad;

 private:
  void InitHalf(int capacity);
  void ConvHalfForward(Convolution& layer, const float* input, float* output);
  void ConvHalfBackward(Convolution& layer, const float* input,
                        const float* grad, float* input_grad);
  void* half_workspace = nullptr;
  __half* half_input = nullptr;
  __half* half_output = nullptr;
  __half* half_weights = nullptr;
  __half* half_result = nullptr;

  void ConvForward(Convolution& layer, const float* input, int count);
  void ConvBackward(Convolution& layer, const float* input, float* grad,
                    float* input_grad);
  void Linear(Layer& layer, const float* input, int count, bool relu);
  void LinearBackward(Layer& layer, const float* input, int count, float* grad,
                      float* input_grad);
  void Gemm(int m, int n, int k, const float* a, const float* b, float* out,
            cublasOperation_t op_a = CUBLAS_OP_N,
            cublasOperation_t op_b = CUBLAS_OP_N);

  cublasHandle_t blas = nullptr;
  cudnnHandle_t dnn = nullptr;
  cudnnPoolingDescriptor_t pooling = nullptr;
  cudnnActivationDescriptor_t relu_desc = nullptr;
  DeviceBuffer first_grad;
  DeviceBuffer second_grad;
  DeviceBuffer pool_grad;
  DeviceBuffer ones;
};
