#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "model.h"

namespace {
constexpr float one = 1;
constexpr float zero = 0;
constexpr float grad_scale = 128;
constexpr size_t half_workspace_bytes = 32 * 1024 * 1024;
constexpr auto half_forward = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
constexpr auto half_data = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
constexpr auto half_filter_grad = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;

void CheckBlas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLAS error " + std::to_string(status));
  }
}

void CheckDnn(cudnnStatus_t status) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(cudnnGetErrorString(status));
  }
}

__global__ void AddBias(float* values, const float* bias, int channels,
                        int elements, bool relu) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    const float value = values[i] + bias[i % channels];
    values[i] = relu ? fmaxf(value, 0) : value;
  }
}

__global__ void Relu(float* values, int elements) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    values[i] = fmaxf(values[i], 0);
  }
}

__global__ void ReluBackward(const float* output, float* grad, int elements) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements && output[i] <= 0) {
    grad[i] = 0;
  }
}

__global__ void Sgd(float* parameters, const float* gradients, float* velocity,
                    int count, float lr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    velocity[i] = 0.9f * velocity[i] + gradients[i];
    parameters[i] -= lr * velocity[i];
  }
}

void SetTensor(cudnnTensorDescriptor_t desc, int count, int channels,
               int side) {
  CheckDnn(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                      count, channels, side, side));
}
}  // namespace

// Weights and biases occupy consecutive ranges in one checkpoint.
void Layer::Init(int inputs, int outputs, int& offset, int kernel) {
  in_channels = inputs;
  out_channels = outputs;
  fan_in = inputs * kernel * kernel;
  weights = offset;
  bias = weights + fan_in * outputs;
  offset = bias + outputs;
}

void Layer::InitWeights(float* parameters, std::mt19937& rng) const {
  // He normal. One convolution filter has inputs * kernel * kernel weights.
  std::normal_distribution<float> normal(0, std::sqrt(2.0f / fan_in));
  for (int i = weights; i < bias; ++i) {
    parameters[i] = normal(rng);
  }
}

Convolution::~Convolution() {
  if (!input_desc) {
    return;
  }
  if (half_input_desc) {
    cudnnDestroyTensorDescriptor(half_input_desc);
    cudnnDestroyTensorDescriptor(half_output_desc);
    cudnnDestroyFilterDescriptor(half_filter);
    cudnnDestroyConvolutionDescriptor(half_convolution);
  }
  cudnnDestroyTensorDescriptor(input_desc);
  cudnnDestroyTensorDescriptor(output_desc);
  cudnnDestroyTensorDescriptor(bias_desc);
  if (pooled_desc) {
    cudnnDestroyTensorDescriptor(pooled_desc);
  }
  cudnnDestroyFilterDescriptor(filter);
  cudnnDestroyConvolutionDescriptor(convolution);
}

void Convolution::Init(int capacity, int inputs, int outputs, int size,
                       bool pool, int& offset) {
  side = size;
  layer.Init(inputs, outputs, offset, 3);
  layer.output.Allocate(capacity * outputs * side * side);
  CheckDnn(cudnnCreateTensorDescriptor(&input_desc));
  CheckDnn(cudnnCreateTensorDescriptor(&output_desc));
  CheckDnn(cudnnCreateTensorDescriptor(&bias_desc));
  SetTensor(bias_desc, 1, outputs, 1);
  CheckDnn(cudnnCreateFilterDescriptor(&filter));
  CheckDnn(cudnnSetFilter4dDescriptor(
      filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, outputs, inputs, 3, 3));
  CheckDnn(cudnnCreateConvolutionDescriptor(&convolution));
  CheckDnn(cudnnSetConvolution2dDescriptor(convolution, 1, 1, 1, 1, 1, 1,
                                           CUDNN_CROSS_CORRELATION,
                                           CUDNN_DATA_FLOAT));
  CheckDnn(cudnnSetConvolutionMathType(convolution, CUDNN_FMA_MATH));
  if (pool) {
    CheckDnn(cudnnCreateTensorDescriptor(&pooled_desc));
    pooled.Allocate(capacity * outputs * side * side / 4);
  }
}

void Convolution::SetBatch(int count) {
  if (batch != count) {
    SetTensor(input_desc, count, layer.in_channels, side);
    SetTensor(output_desc, count, layer.out_channels, side);
    if (pooled_desc) {
      SetTensor(pooled_desc, count, layer.out_channels, side / 2);
    }
    if (half_input_desc) {
      SetHalfBatch(count);
    }
    batch = count;
  }
}

float* Convolution::Output() {
  return pooled_desc ? pooled.data : layer.output.data;
}

Model::~Model() {
  cudaFree(half_workspace);
  cudaFree(half_input);
  cudaFree(half_output);
  cudaFree(half_weights);
  cudaFree(half_result);
  if (!blas) {
    return;
  }
  cudnnDestroyActivationDescriptor(relu_desc);
  cudnnDestroyPoolingDescriptor(pooling);
  cudnnDestroy(dnn);
  cublasDestroy(blas);
}

void Model::Init(int capacity, bool fp16) {
  CheckBlas(cublasCreate(&blas));
  CheckBlas(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
  CheckDnn(cudnnCreate(&dnn));
  CheckDnn(cudnnCreatePoolingDescriptor(&pooling));
  CheckDnn(cudnnSetPooling2dDescriptor(pooling, CUDNN_POOLING_MAX,
                                       CUDNN_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
  CheckDnn(cudnnCreateActivationDescriptor(&relu_desc));
  CheckDnn(cudnnSetActivationDescriptor(relu_desc, CUDNN_ACTIVATION_RELU,
                                        CUDNN_PROPAGATE_NAN, 0));

  // Offset of the next layer in the flat parameter array.
  int offset = 0;
  conv[0].Init(capacity, 3, 32, 32, true, offset);
  conv[1].Init(capacity, 32, 64, 16, true, offset);
  conv[2].Init(capacity, 64, 128, 8, false, offset);
  conv[3].Init(capacity, 128, 128, 8, false, offset);
  conv[4].Init(capacity, 128, 128, 8, true, offset);
  linear1.Init(flattened, features, offset);
  gamma = offset;
  beta = gamma + features;
  offset = beta + features;
  linear2.Init(features, 256, offset);
  linear3.Init(256, classes, offset);
  parameter_count = offset;
  if (parameter_count != checkpoint_floats) {
    throw std::runtime_error("Checkpoint layout does not match model");
  }
  parameters.Allocate(parameter_count);
  linear1.output.Allocate(capacity * features);
  norm.Init(capacity);
  linear2.output.Allocate(capacity * 256);
  linear3.output.Allocate(capacity * classes);
  if (fp16) {
    InitHalf(capacity);
  }
}

std::vector<float> Model::InitForTraining(int capacity, int seed, bool fused,
                                          bool fp16) {
  Init(capacity, fp16);
  std::mt19937 rng(seed);
  std::vector<float> initial(parameter_count, 0);
  for (const auto& convolution : conv) {
    convolution.layer.InitWeights(initial.data(), rng);
  }
  linear1.InitWeights(initial.data(), rng);
  std::fill(initial.begin() + gamma, initial.begin() + beta, 1);
  linear2.InitWeights(initial.data(), rng);
  linear3.InitWeights(initial.data(), rng);
  parameters.Upload(initial.data(), parameter_count);

  gradients.Allocate(parameter_count);
  velocity.Allocate(parameter_count);
  CheckCuda(cudaMemset(velocity.data, 0, parameter_count * sizeof(float)));
  loss.Init(capacity, fused);
  norm_grad.Allocate(capacity * features);
  first_grad.Allocate(capacity * 128 * 8 * 8);
  second_grad.Allocate(capacity * 128 * 8 * 8);
  pool_grad.Allocate(capacity * 32 * 32 * 32);
  ones.Allocate(capacity);
  ones.Upload(std::vector<float>(capacity, 1).data(), capacity);
  return initial;
}

void Model::ConvForward(Convolution& conv_layer, const float* input,
                        int count) {
  conv_layer.SetBatch(count);
  const Layer& layer = conv_layer.layer;
  float* output = layer.output.data;
  const auto desc = conv_layer.output_desc;
  if (conv_layer.half_input_desc) {
    ConvHalfForward(conv_layer, input, output);
  } else {
    CheckDnn(cudnnConvolutionForward(
        dnn, &one, conv_layer.input_desc, input, conv_layer.filter,
        parameters.data + layer.weights, conv_layer.convolution,
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, desc,
        output));
  }
  CheckDnn(cudnnAddTensor(dnn, &one, conv_layer.bias_desc,
                          parameters.data + layer.bias, &one, desc, output));
  CheckDnn(cudnnActivationForward(dnn, relu_desc, &one, desc, output, &zero,
                                  desc, output));
  if (conv_layer.pooled_desc) {
    CheckDnn(cudnnPoolingForward(dnn, pooling, &one, desc, output, &zero,
                                 conv_layer.pooled_desc,
                                 conv_layer.pooled.data));
  }
}

void Model::ConvBackward(Convolution& conv_layer, const float* input,
                         float* grad, float* input_grad) {
  const Layer& layer = conv_layer.layer;
  const auto desc = conv_layer.output_desc;
  if (conv_layer.pooled_desc) {
    CheckDnn(cudnnPoolingBackward(
        dnn, pooling, &one, conv_layer.pooled_desc, conv_layer.pooled.data,
        conv_layer.pooled_desc, grad, desc, layer.output.data, &zero, desc,
        pool_grad.data));
    grad = pool_grad.data;
  }
  const int elements =
      conv_layer.batch * layer.out_channels * conv_layer.side * conv_layer.side;
  ReluBackward<<<Blocks(elements), block_size>>>(layer.output.data, grad,
                                                 elements);
  CheckCuda(cudaGetLastError());
  CheckDnn(cudnnConvolutionBackwardBias(dnn, &one, desc, grad, &zero,
                                        conv_layer.bias_desc,
                                        gradients.data + layer.bias));
  if (conv_layer.half_input_desc) {
    ConvHalfBackward(conv_layer, input, grad, input_grad);
    return;
  }
  CheckDnn(cudnnConvolutionBackwardFilter(
      dnn, &one, conv_layer.input_desc, input, desc, grad,
      conv_layer.convolution, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0,
      &zero, conv_layer.filter, gradients.data + layer.weights));
  if (input_grad) {
    CheckDnn(cudnnConvolutionBackwardData(
        dnn, &one, conv_layer.filter, parameters.data + layer.weights, desc,
        grad, conv_layer.convolution, CUDNN_CONVOLUTION_BWD_DATA_ALGO_0,
        nullptr, 0, &zero, conv_layer.input_desc, input_grad));
  }
}

// cuBLAS sees samples as columns and weights as a transposed matrix.
void Model::Gemm(int m, int n, int k, const float* a, const float* b,
                 float* out, cublasOperation_t op_a, cublasOperation_t op_b) {
  const int lda = op_a == CUBLAS_OP_N ? m : k;
  const int ldb = op_b == CUBLAS_OP_N ? k : n;
  CheckBlas(cublasSgemm(blas, op_a, op_b, m, n, k, &one, a, lda, b, ldb, &zero,
                        out, m));
}

void Model::Linear(Layer& layer, const float* input, int count, bool relu) {
  Gemm(layer.out_channels, count, layer.in_channels,
       parameters.data + layer.weights, input, layer.output.data, CUBLAS_OP_T);
  const int elements = count * layer.out_channels;
  AddBias<<<Blocks(elements), block_size>>>(layer.output.data,
                                            parameters.data + layer.bias,
                                            layer.out_channels, elements, relu);
  CheckCuda(cudaGetLastError());
}

void Model::LinearBackward(Layer& layer, const float* input, int count,
                           float* grad, float* input_grad) {
  // Stored dW transposed for cuBLAS, db sums the sample columns.
  Gemm(layer.in_channels, layer.out_channels, count, input, grad,
       gradients.data + layer.weights, CUBLAS_OP_N, CUBLAS_OP_T);
  CheckBlas(cublasSgemv(blas, CUBLAS_OP_N, layer.out_channels, count, &one,
                        grad, layer.out_channels, ones.data, 1, &zero,
                        gradients.data + layer.bias, 1));
  Gemm(layer.in_channels, count, layer.out_channels,
       parameters.data + layer.weights, grad, input_grad);
}

void Model::Forward(const float* images, int count) {
  const float* input = images;
  for (int i = 0; i < 5; ++i) {
    ConvForward(conv[i], input, count);
    input = conv[i].Output();
  }
  Linear(linear1, input, count, false);
  norm.Forward(linear1.output.data, parameters.data + gamma,
               parameters.data + beta, count);
  Relu<<<Blocks(count * features), block_size>>>(norm.output.data,
                                                 count * features);
  CheckCuda(cudaGetLastError());
  Linear(linear2, norm.output.data, count, true);
  Linear(linear3, linear2.output.data, count, false);
}

void Model::Backward(const float* images, int count, bool combined) {
  LinearBackward(linear3, linear2.output.data, count, loss.gradient.data,
                 first_grad.data);
  ReluBackward<<<Blocks(count * 256), block_size>>>(
      linear2.output.data, first_grad.data, count * 256);
  CheckCuda(cudaGetLastError());
  LinearBackward(linear2, norm.output.data, count, first_grad.data,
                 norm_grad.data);
  ReluBackward<<<Blocks(count * features), block_size>>>(
      norm.output.data, norm_grad.data, count * features);
  CheckCuda(cudaGetLastError());
  norm.ParameterGradients(norm_grad.data, count, gradients.data + gamma,
                          gradients.data + beta, combined);
  norm.InputGradient(norm_grad.data, parameters.data + gamma, count,
                     first_grad.data);
  LinearBackward(linear1, conv[4].Output(), count, first_grad.data,
                 second_grad.data);

  // Reuse two buffers. Each layer consumes dY and writes dX for the next one.
  float* grad = second_grad.data;
  float* input_grad = first_grad.data;
  for (int i = 4; i > 0; --i) {
    ConvBackward(conv[i], conv[i - 1].Output(), grad, input_grad);
    std::swap(grad, input_grad);
  }
  ConvBackward(conv[0], images, grad, nullptr);
}

void Model::Update(float lr) {
  Sgd<<<Blocks(parameter_count), block_size>>>(
      parameters.data, gradients.data, velocity.data, parameter_count, lr);
  CheckCuda(cudaGetLastError());
}

namespace {

// A [sample][channel][pixel] index mapped to [sample][pixel][channel].
// For a filter the sample index is the output channel and there are 9 pixels.
__device__ int ChannelsLast(int i, int channels, int area) {
  const int sample = i / (channels * area);
  const int channel = i / area % channels;
  return (sample * area + i % area) * channels + channel;
}

__global__ void PackHalf(const float* input, __half* output, int elements,
                         int channels, int area, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    output[ChannelsLast(i, channels, area)] = __float2half(input[i] * scale);
  }
}

__global__ void UnpackHalf(const __half* input, float* output, int elements,
                           int channels, int area, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    output[i] = __half2float(input[ChannelsLast(i, channels, area)]) * scale;
  }
}

void Pack(const float* input, __half* output, int count, int channels, int area,
          float scale = 1) {
  const int elements = count * channels * area;
  PackHalf<<<Blocks(elements), block_size>>>(input, output, elements, channels,
                                             area, scale);
  CheckCuda(cudaGetLastError());
}

void Unpack(const __half* input, float* output, int count, int channels,
            int area, float scale = 1) {
  const int elements = count * channels * area;
  UnpackHalf<<<Blocks(elements), block_size>>>(input, output, elements,
                                               channels, area, scale);
  CheckCuda(cudaGetLastError());
}
}  // namespace

void Convolution::InitHalf() {
  CheckDnn(cudnnCreateTensorDescriptor(&half_input_desc));
  CheckDnn(cudnnCreateTensorDescriptor(&half_output_desc));
  CheckDnn(cudnnCreateFilterDescriptor(&half_filter));
  CheckDnn(cudnnSetFilter4dDescriptor(half_filter, CUDNN_DATA_HALF,
                                      CUDNN_TENSOR_NHWC, layer.out_channels,
                                      layer.in_channels, 3, 3));
  CheckDnn(cudnnCreateConvolutionDescriptor(&half_convolution));
  CheckDnn(cudnnSetConvolution2dDescriptor(half_convolution, 1, 1, 1, 1, 1, 1,
                                           CUDNN_CROSS_CORRELATION,
                                           CUDNN_DATA_FLOAT));
  CheckDnn(cudnnSetConvolutionMathType(half_convolution, CUDNN_TENSOR_OP_MATH));
}

void Convolution::SetHalfBatch(int count) {
  CheckDnn(cudnnSetTensor4dDescriptor(half_input_desc, CUDNN_TENSOR_NHWC,
                                      CUDNN_DATA_HALF, count, layer.in_channels,
                                      side, side));
  CheckDnn(cudnnSetTensor4dDescriptor(half_output_desc, CUDNN_TENSOR_NHWC,
                                      CUDNN_DATA_HALF, count,
                                      layer.out_channels, side, side));
}

void Model::InitHalf(int capacity) {
  int input_elements = 0;
  int output_elements = 0;
  int filter_elements = 0;
  // Conv 1 has three input channels. The other four have multiples of eight.
  for (int i = 1; i < 5; ++i) {
    Convolution& layer = conv[i];
    layer.InitHalf();
    const int area = layer.side * layer.side;
    input_elements =
        std::max(input_elements, capacity * layer.layer.in_channels * area);
    output_elements =
        std::max(output_elements, capacity * layer.layer.out_channels * area);
    filter_elements =
        std::max(filter_elements, layer.layer.bias - layer.layer.weights);
  }
  CheckCuda(cudaMalloc(&half_input, input_elements * sizeof(__half)));
  CheckCuda(cudaMalloc(&half_output, output_elements * sizeof(__half)));
  CheckCuda(cudaMalloc(&half_weights, filter_elements * sizeof(__half)));
  CheckCuda(cudaMalloc(&half_result, std::max(input_elements, filter_elements) *
                                         sizeof(__half)));
  CheckCuda(cudaMalloc(&half_workspace, half_workspace_bytes));
}

void Model::ConvHalfForward(Convolution& conv_layer, const float* input,
                            float* output) {
  const Layer& layer = conv_layer.layer;
  const int area = conv_layer.side * conv_layer.side;
  const int count = conv_layer.batch;
  Pack(input, half_input, count, layer.in_channels, area);
  Pack(parameters.data + layer.weights, half_weights, layer.out_channels,
       layer.in_channels, 9);
  CheckDnn(cudnnConvolutionForward(
      dnn, &one, conv_layer.half_input_desc, half_input, conv_layer.half_filter,
      half_weights, conv_layer.half_convolution, half_forward, half_workspace,
      half_workspace_bytes, &zero, conv_layer.half_output_desc, half_output));
  Unpack(half_output, output, count, layer.out_channels, area);
}

void Model::ConvHalfBackward(Convolution& conv_layer, const float* input,
                             const float* grad, float* input_grad) {
  const Layer& layer = conv_layer.layer;
  const int area = conv_layer.side * conv_layer.side;
  const int count = conv_layer.batch;
  Pack(input, half_input, count, layer.in_channels, area);
  // Scale only the FP16 part of backward and undo the scale in FP32.
  Pack(grad, half_output, count, layer.out_channels, area, grad_scale);
  CheckDnn(cudnnConvolutionBackwardFilter(
      dnn, &one, conv_layer.half_input_desc, half_input,
      conv_layer.half_output_desc, half_output, conv_layer.half_convolution,
      half_filter_grad, half_workspace, half_workspace_bytes, &zero,
      conv_layer.half_filter, half_result));
  Unpack(half_result, gradients.data + layer.weights, layer.out_channels,
         layer.in_channels, 9, 1 / grad_scale);

  Pack(parameters.data + layer.weights, half_weights, layer.out_channels,
       layer.in_channels, 9);
  CheckDnn(cudnnConvolutionBackwardData(
      dnn, &one, conv_layer.half_filter, half_weights,
      conv_layer.half_output_desc, half_output, conv_layer.half_convolution,
      half_data, half_workspace, half_workspace_bytes, &zero,
      conv_layer.half_input_desc, half_result));
  Unpack(half_result, input_grad, count, layer.in_channels, area,
         1 / grad_scale);
}
