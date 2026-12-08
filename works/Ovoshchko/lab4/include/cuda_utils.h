#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace lab4 {

inline void CheckCuda(cudaError_t status, const char *call) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(call) + ": " +
                             cudaGetErrorString(status));
  }
}

#define CUDA_CHECK(call) ::lab4::CheckCuda((call), #call)

using DeviceBuffer = std::unique_ptr<float, decltype(&cudaFree)>;

inline DeviceBuffer AllocateDevice(std::size_t bytes) {
  void *data = nullptr;
  CUDA_CHECK(cudaMalloc(&data, bytes));
  return DeviceBuffer(static_cast<float *>(data), cudaFree);
}

}  // namespace lab4
