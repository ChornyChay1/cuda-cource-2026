#include "kernel.cuh"

void Check(cudaError_t err) {
  if (err != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(err));
    exit(1);
  }
}

__global__ void VecAdd(float *a, float *b, float *c, int n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

__global__ void SAXPY(float *a, float *b, float *c, int n, float k) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = k * a[i] + b[i];
  }
}

__global__ void ReLU(float *a, float *c, int n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    if (a[i] > 0) {
      c[i] = a[i];
    } else {
      c[i] = 0;
    }
  }
}

__global__ void VecAddNcl(float *a, float *b, float *c, int n, int stride) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t start = tid * stride;
  size_t end = min(start + stride, static_cast<size_t>(n));

  for (size_t i = start; i < end; ++i) {
    c[i] = a[i] + b[i];
  }
}

__global__ void SaxpyNcl(float *a, float *b, float *c, int n, float k,
                         int stride) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t start = tid * stride;
  size_t end = min(start + stride, static_cast<size_t>(n));

  for (size_t i = start; i < end; ++i) {
    c[i] = k * a[i] + b[i];
  }
}

__global__ void ReluNcl(float *a, float *c, int n, int stride) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t start = tid * stride;
  size_t end = min(start + stride, static_cast<size_t>(n));

  for (size_t i = start; i < end; ++i) {
    if (a[i] > 0) {
      c[i] = a[i];
    } else {
      c[i] = 0;
    }
  }
}