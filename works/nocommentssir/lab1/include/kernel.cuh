#ifndef KERNEL_H
#define KERNEL_H

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

void Check(cudaError_t err);

__global__ void VecAdd(float *a, float *b, float *c, int n);
__global__ void SAXPY(float *a, float *b, float *c, int n, float k);
__global__ void ReLU(float *a, float *c, int n);
__global__ void VecAddNcl(float *a, float *b, float *c, int n, int stride);
__global__ void SaxpyNcl(float *a, float *b, float *c, int n, float k,
                         int stride);
__global__ void ReluNcl(float *a, float *c, int n, int stride);

#endif  // KERNEL_H