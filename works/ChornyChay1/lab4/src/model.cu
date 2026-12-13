#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"

namespace {

constexpr float one = 1.0f;
constexpr float zero = 0.0f;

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

int Blocks(int count) { return 1 + (count - 1) / block_size; }

__global__ void AddBias(float* values, const float* bias, int channels,
                        int elements) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    values[i] += bias[i % channels];
  }
}

__device__ float SumBlock(float value) {
  __shared__ float tile[block_size];
  const int tx = threadIdx.x;
  tile[tx] = value;
  __syncthreads();

  for (int step = block_size / 2; step > 0; step /= 2) {
    if (tx < step) {
      tile[tx] += tile[tx + step];
    }
    __syncthreads();
  }
  return tile[0];
}

__global__ void LossMap(const float* prediction, const float* target,
                        float* gradient, int count, float* squared_errors) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float error = prediction[i] - target[i];
    gradient[i] = (2.0f / count) * error;
    squared_errors[i] = error * error;
  }
}

__global__ void LossMapReduce(const float* prediction, const float* target,
                              float* gradient, int count, float* sums) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float error = 0.0f;
  if (i < count) {
    error = prediction[i] - target[i];
    gradient[i] = (2.0f / count) * error;
  }

  // Threads past the batch contribute zero and still reach every barrier.
  const float sum = SumBlock(error * error);
  if (threadIdx.x == 0) {
    const float scale = gridDim.x == 1 ? 1.0f / count : 1.0f;
    sums[blockIdx.x] = sum * scale;
  }
}

__global__ void ReduceSums(const float* input, int count, float* sums,
                           float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const float sum = SumBlock(i < count ? input[i] : 0.0f);
  if (threadIdx.x == 0) {
    sums[blockIdx.x] = sum * scale;
  }
}

constexpr int gradient_channels = 4;
constexpr int gradient_rows = 32;
static_assert(hidden_size % gradient_channels == 0);

__global__ void SharedFirstLayerGrad(const float* x, const float* dz, int count,
                                     float* dw, float* db) {
  __shared__ float tile_x[gradient_rows];
  __shared__ float weight_sums[gradient_rows][gradient_channels];
  __shared__ float bias_sums[gradient_rows][gradient_channels];

  const int tx = threadIdx.x;
  const int row = threadIdx.y;
  const int tid = row * gradient_channels + tx;
  const int channel = blockIdx.x * gradient_channels + tx;
  float weight_sum = 0.0f;
  float bias_sum = 0.0f;

  for (int begin = 0; begin < count; begin += gradient_rows) {
    if (tid < gradient_rows) {
      tile_x[tid] = begin + tid < count ? x[begin + tid] : 0.0f;
    }
    __syncthreads();

    const int sample = begin + row;
    if (sample < count) {
      const float value = dz[sample * hidden_size + channel];
      weight_sum += value * tile_x[row];
      bias_sum += value;
    }
    __syncthreads();
  }

  weight_sums[row][tx] = weight_sum;
  bias_sums[row][tx] = bias_sum;
  __syncthreads();

  // Each column belongs to one neuron. Sum over the sample rows.
  for (int step = gradient_rows / 2; step > 0; step /= 2) {
    if (row < step) {
      weight_sums[row][tx] += weight_sums[row + step][tx];
      bias_sums[row][tx] += bias_sums[row + step][tx];
    }
    __syncthreads();
  }
  if (row == 0) {
    dw[channel] = weight_sums[0][tx];
    db[channel] = bias_sums[0][tx];
  }
}

__global__ void SgdMap(float* parameters, const float* gradients, float lr) {
  const int i = threadIdx.x;
  parameters[i] -= lr * gradients[i];
}

}  // namespace

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

DeviceBuffer::~DeviceBuffer() {
  if (data) {
    cudaFree(data);
  }
}

void DeviceBuffer::Allocate(int count) {
  CheckCuda(cudaMalloc(&data, sizeof(float) * count));
}

void DeviceBuffer::Upload(const float* host, int count) {
  CheckCuda(
      cudaMemcpy(data, host, sizeof(float) * count, cudaMemcpyHostToDevice));
}

void DeviceBuffer::Download(float* host, int count) const {
  CheckCuda(
      cudaMemcpy(host, data, sizeof(float) * count, cudaMemcpyDeviceToHost));
}

std::vector<float> DeviceBuffer::Download(int count) const {
  std::vector<float> values(count);
  Download(values.data(), count);
  return values;
}

void GpuReduce::Init(int max_count) {
  const int blocks = Blocks(max_count);
  if (blocks > 1) {
    first.Allocate(blocks);
  }
  if (blocks > block_size) {
    second.Allocate(Blocks(blocks));
  }
}

void GpuReduce::Sum(const float* input, int count, float* result, float scale) {
  while (count > block_size) {
    float* partial = input == first.data ? second.data : first.data;
    const int blocks = Blocks(count);
    ReduceSums<<<blocks, block_size>>>(input, count, partial, 1.0f);
    CheckCuda(cudaGetLastError());
    input = partial;
    count = blocks;
  }
  ReduceSums<<<1, block_size>>>(input, count, result, scale);
  CheckCuda(cudaGetLastError());
}

Model::~Model() {
  if (tanh_desc) {
    cudnnDestroyActivationDescriptor(tanh_desc);
  }
  if (hidden_desc) {
    cudnnDestroyTensorDescriptor(hidden_desc);
  }
  if (dnn) {
    cudnnDestroy(dnn);
  }
  if (blas) {
    cublasDestroy(blas);
  }
}

void Model::Init(int capacity) {
  CheckBlas(cublasCreate(&blas));
  CheckDnn(cudnnCreate(&dnn));
  CheckDnn(cudnnCreateTensorDescriptor(&hidden_desc));
  CheckDnn(cudnnCreateActivationDescriptor(&tanh_desc));
  CheckDnn(cudnnSetActivationDescriptor(tanh_desc, CUDNN_ACTIVATION_TANH,
                                        CUDNN_PROPAGATE_NAN, 0.0));
  parameters.Allocate(parameter_count);
  pre_activation.Allocate(capacity * hidden_size);
  hidden.Allocate(capacity * hidden_size);
  prediction.Allocate(capacity);
}

void Model::InitForTraining(int capacity) {
  Init(capacity);
  gradients.Allocate(parameter_count);
  hidden_grad.Allocate(capacity * hidden_size);
  pre_activation_grad.Allocate(capacity * hidden_size);
  prediction_grad.Allocate(capacity);
  if (LAB4_SPLIT_LOSS) {
    squared_errors.Allocate(capacity);
  }
  ones.Allocate(capacity);
  const std::vector<float> host_ones(capacity, 1.0f);
  ones.Upload(host_ones.data(), capacity);
  reduce.Init(capacity);
}

void Model::Gemm(int m, int n, int k, const float* a, const float* b,
                 float* out, cublasOperation_t op_a, cublasOperation_t op_b) {
  // The leading dimension is the number of rows in the stored matrix.
  const int lda = op_a == CUBLAS_OP_N ? m : k;
  const int ldb = op_b == CUBLAS_OP_N ? k : n;
  CheckBlas(cublasSgemm(blas, op_a, op_b, m, n, k, &one, a, lda, b, ldb, &zero,
                        out, m));
}

void Model::Linear(const float* input, const float* weights, const float* bias,
                   int in_channels, int out_channels, int count,
                   float* output) {
  Gemm(out_channels, count, in_channels, weights, input, output);
  const int elements = count * out_channels;
  AddBias<<<Blocks(elements), block_size>>>(output, bias, out_channels,
                                            elements);
  CheckCuda(cudaGetLastError());
}

void Model::BiasGradient(const float* input, int channels, int count,
                         float* out) {
  // Summing columns is equivalent to multiplying by a vector of ones.
  CheckBlas(cublasSgemv(blas, CUBLAS_OP_N, channels, count, &one, input,
                        channels, ones.data, 1, &zero, out, 1));
}

void Model::Forward(const float* x, int count) {
  const float* params = parameters.data;

  // Z = W1 * X + b1. Each example occupies one column in cuBLAS.
  Linear(x, params + w1, params + b1, 1, hidden_size, count,
         pre_activation.data);

  // H = tanh(Z). The same memory layout is NCHW with H = W = 1 in cuDNN.
  if (descriptor_count != count) {
    CheckDnn(cudnnSetTensor4dDescriptor(hidden_desc, CUDNN_TENSOR_NCHW,
                                        CUDNN_DATA_FLOAT, count, hidden_size, 1,
                                        1));
    descriptor_count = count;
  }
  CheckDnn(cudnnActivationForward(dnn, tanh_desc, &one, hidden_desc,
                                  pre_activation.data, &zero, hidden_desc,
                                  hidden.data));
  // Y = W2 * H + b2.
  Linear(hidden.data, params + w2, params + b2, hidden_size, 1, count,
         prediction.data);
}

void Model::Loss(const float* y, int count, float* mean_loss) {
  const int blocks = Blocks(count);
  if (LAB4_SPLIT_LOSS) {
    LossMap<<<blocks, block_size>>>(prediction.data, y, prediction_grad.data,
                                    count, squared_errors.data);
    CheckCuda(cudaGetLastError());
    reduce.Sum(squared_errors.data, count, mean_loss, 1.0f / count);
    return;
  }

  float* sums = blocks == 1 ? mean_loss : reduce.first.data;
  LossMapReduce<<<blocks, block_size>>>(prediction.data, y,
                                        prediction_grad.data, count, sums);
  CheckCuda(cudaGetLastError());
  if (blocks > 1) {
    reduce.Sum(sums, blocks, mean_loss, 1.0f / count);
  }
}

void Model::Backward(const float* x, int count) {
  float* grad = gradients.data;

  // Output layer: dW2 = dY * H^T, db2 = sum(dY).
  Gemm(1, hidden_size, count, prediction_grad.data, hidden.data, grad + w2,
       CUBLAS_OP_N, CUBLAS_OP_T);
  BiasGradient(prediction_grad.data, 1, count, grad + b2);

  // Propagate the gradient to the hidden layer: dH = W2^T * dY.
  Gemm(hidden_size, count, 1, parameters.data + w2, prediction_grad.data,
       hidden_grad.data, CUBLAS_OP_T);

  // dZ = dH * (1 - H^2), elementwise.
  CheckDnn(cudnnActivationBackward(dnn, tanh_desc, &one, hidden_desc,
                                   hidden.data, hidden_desc, hidden_grad.data,
                                   hidden_desc, pre_activation.data, &zero,
                                   hidden_desc, pre_activation_grad.data));

  // Hidden layer: dW1 = dZ * X^T, db1 = sum(dZ).
  FirstLayerGradient(x, count);
}

void Model::FirstLayerGradient(const float* x, int count) {
  const float* dz = pre_activation_grad.data;
  float* dw = gradients.data + w1;
  float* db = gradients.data + b1;
  if (LAB4_SHARED_GRAD) {
    const dim3 block(gradient_channels, gradient_rows);
    SharedFirstLayerGrad<<<hidden_size / gradient_channels, block>>>(
        x, dz, count, dw, db);
    CheckCuda(cudaGetLastError());
  } else {
    Gemm(hidden_size, 1, count, dz, x, dw, CUBLAS_OP_N, CUBLAS_OP_T);
    BiasGradient(dz, hidden_size, count, db);
  }
}

void Model::Update(float lr) {
  SgdMap<<<1, parameter_count>>>(parameters.data, gradients.data, lr);
  CheckCuda(cudaGetLastError());
}
