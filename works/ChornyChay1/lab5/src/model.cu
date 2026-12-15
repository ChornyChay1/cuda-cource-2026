#include <cmath>
#include <stdexcept>

#include "model.h"

namespace {
constexpr float one = 1;
constexpr float zero = 0;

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
void Layer::Init(int inputs, int outputs, std::vector<float>& parameters,
                 std::mt19937& rng) {
  in_channels = inputs;
  out_channels = outputs;
  weights = parameters.size();
  bias = weights + inputs * outputs;
  parameters.resize(bias + outputs, 0);
  std::normal_distribution<float> normal(0, std::sqrt(2.0f / inputs));
  for (int i = weights; i < bias; ++i) {
    parameters[i] = normal(rng);
  }
}

Convolution::~Convolution() {
  if (!input_desc) {
    return;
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
                       bool pool, std::vector<float>& parameters,
                       std::mt19937& rng) {
  side = size;
  layer.Init(inputs * 3 * 3, outputs, parameters, rng);
  layer.in_channels = inputs;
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
    batch = count;
  }
}

float* Convolution::Output() {
  return pooled_desc ? pooled.data : layer.output.data;
}

Model::~Model() {
  if (!blas) {
    return;
  }
  cudnnDestroyActivationDescriptor(relu_desc);
  cudnnDestroyPoolingDescriptor(pooling);
  cudnnDestroy(dnn);
  cublasDestroy(blas);
}

std::vector<float> Model::Init(int capacity, int seed) {
  CheckBlas(cublasCreate(&blas));
  CheckBlas(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
  CheckDnn(cudnnCreate(&dnn));
  CheckDnn(cudnnCreatePoolingDescriptor(&pooling));
  CheckDnn(cudnnSetPooling2dDescriptor(pooling, CUDNN_POOLING_MAX,
                                       CUDNN_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
  CheckDnn(cudnnCreateActivationDescriptor(&relu_desc));
  CheckDnn(cudnnSetActivationDescriptor(relu_desc, CUDNN_ACTIVATION_RELU,
                                        CUDNN_PROPAGATE_NAN, 0));

  std::mt19937 rng(seed);
  std::vector<float> initial;
  conv[0].Init(capacity, 3, 32, 32, true, initial, rng);
  conv[1].Init(capacity, 32, 64, 16, true, initial, rng);
  conv[2].Init(capacity, 64, 128, 8, false, initial, rng);
  conv[3].Init(capacity, 128, 128, 8, false, initial, rng);
  conv[4].Init(capacity, 128, 128, 8, true, initial, rng);
  linear1.Init(flattened, features, initial, rng);
  gamma = initial.size();
  beta = gamma + features;
  initial.resize(beta, 1);
  initial.resize(beta + features, 0);
  linear2.Init(features, 256, initial, rng);
  linear3.Init(256, classes, initial, rng);

  parameter_count = initial.size();
  if (parameter_count != checkpoint_floats) {
    throw std::runtime_error("Unexpected parameter count");
  }
  parameters.Allocate(parameter_count);
  parameters.Upload(initial.data(), parameter_count);
  AllocateBuffers(capacity);
  return initial;
}

void Model::AllocateBuffers(int capacity) {
  gradients.Allocate(parameter_count);
  velocity.Allocate(parameter_count);
  CheckCuda(cudaMemset(velocity.data, 0, parameter_count * sizeof(float)));
  linear1.output.Allocate(capacity * features);
  norm.Init(capacity);
  norm_grad.Allocate(capacity * features);
  linear2.output.Allocate(capacity * 256);
  linear3.output.Allocate(capacity * classes);
  loss.Init(capacity);
  first_grad.Allocate(capacity * 128 * 8 * 8);
  second_grad.Allocate(capacity * 128 * 8 * 8);
  pool_grad.Allocate(capacity * 32 * 32 * 32);
  ones.Allocate(capacity);
  ones.Upload(std::vector<float>(capacity, 1).data(), capacity);
}

void Model::ConvForward(Convolution& conv_layer, const float* input,
                        int count) {
  conv_layer.SetBatch(count);
  const Layer& layer = conv_layer.layer;
  float* output = layer.output.data;
  const auto desc = conv_layer.output_desc;
  CheckDnn(cudnnConvolutionForward(
      dnn, &one, conv_layer.input_desc, input, conv_layer.filter,
      parameters.data + layer.weights, conv_layer.convolution,
      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &zero, desc,
      output));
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

// cuBLAS sees each sample as one column. Weights are stored as [out][in] on
// disk.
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
