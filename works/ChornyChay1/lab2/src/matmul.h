#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

struct Shape {
  int m;
  int k;
  int n;
};

void CheckCuda(cudaError_t status);
void LaunchMatmul(const float* a, const float* b, float* c, Shape shape,
                  bool tiled, int tile);
cudaFuncAttributes MatmulAttributes(bool tiled);

struct FreeDevice {
  void operator()(float* pointer) const { cudaFree(pointer); }
};

using DeviceBuffer = std::unique_ptr<float, FreeDevice>;

DeviceBuffer AllocateDevice(std::size_t bytes);

struct DeviceMatrices {
  DeviceBuffer a;
  DeviceBuffer b;
  DeviceBuffer c;

  void Upload(Shape shape, const float* host_a, const float* host_b);
};
