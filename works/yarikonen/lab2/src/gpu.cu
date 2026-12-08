#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "gpu.hpp"
#include "kernels.cuh"

namespace {

using Clock = std::chrono::steady_clock;

void CudaCheck(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

void CublasCheck(cublasStatus_t status, const char *operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cublasGetStatusString(status));
  }
}

struct DeviceMemory {
  float *data = nullptr;
  ~DeviceMemory() {
    if (data) {
      cudaFree(data);
    }
  }
};

struct CublasHandle {
  cublasHandle_t handle = nullptr;
  CublasHandle() { CublasCheck(cublasCreate(&handle), "create cuBLAS handle"); }
  ~CublasHandle() {
    if (handle) {
      cublasDestroy(handle);
    }
  }
};

struct KernelEvents {
  std::array<cudaEvent_t, 2> marks{};
  ~KernelEvents() {
    for (auto mark : marks) {
      if (mark) {
        cudaEventDestroy(mark);
      }
    }
  }

  void Create() {
    for (auto &mark : marks) {
      CudaCheck(cudaEventCreate(&mark), "cudaEventCreate");
    }
  }

  void Record(unsigned i) const {
    CudaCheck(cudaEventRecord(marks[i]), "cudaEventRecord");
  }

  float Duration() const {
    float value = 0;
    CudaCheck(cudaEventElapsedTime(&value, marks[0], marks[1]),
              "cudaEventElapsedTime");
    return value;
  }
};

double Ms(Clock::duration duration) {
  return std::chrono::duration<double, std::milli>(duration).count();
}

void AllocateDevice(const Input &input, DeviceMemory &a, DeviceMemory &b,
                    DeviceMemory &c) {
  CudaCheck(cudaMalloc(&a.data, input.m * input.k * sizeof(float)),
            "allocate a");
  CudaCheck(cudaMalloc(&b.data, input.k * input.n * sizeof(float)),
            "allocate b");
  CudaCheck(cudaMalloc(&c.data, input.m * input.n * sizeof(float)),
            "allocate c");
}

void CopyToDevice(const Input &input, float *d_a, float *d_b) {
  CudaCheck(cudaMemcpy(d_a, input.h_a.data(), input.m * input.k * sizeof(float),
                       cudaMemcpyHostToDevice),
            "H2D a");
  CudaCheck(cudaMemcpy(d_b, input.h_b.data(), input.k * input.n * sizeof(float),
                       cudaMemcpyHostToDevice),
            "H2D b");
  CudaCheck(cudaStreamSynchronize(nullptr), "complete H2D");
}

void LaunchKernel(Mode mode, const Input &input, unsigned tile, const float *a,
                  const float *b, float *c, cublasHandle_t blas) {
  if (mode == Mode::cublas) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CublasCheck(
        cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(input.n),
                    static_cast<int>(input.m), static_cast<int>(input.k),
                    &alpha, b, static_cast<int>(input.n), a,
                    static_cast<int>(input.k), &beta, c,
                    static_cast<int>(input.n)),
        "cuBLAS gemm");
  } else if (mode == Mode::naive) {
    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned>((input.n + block.x - 1) / block.x),
                    static_cast<unsigned>((input.m + block.y - 1) / block.y));
    Naive<<<grid, block>>>(a, b, c, input.m, input.k, input.n);
  } else {
    const dim3 block(tile, tile);
    const dim3 grid(
        static_cast<unsigned>((input.n + 2 * tile - 1) / (2 * tile)),
        static_cast<unsigned>((input.m + 2 * tile - 1) / (2 * tile)));
    const auto smem = 4 * tile * tile * sizeof(float);
    Tiled<<<grid, block, smem>>>(a, b, c, input.m, input.k, input.n, tile);
  }
  CudaCheck(cudaGetLastError(), "launch kernel");
}

void TimedSeries(const Input &input, DeviceMemory &d_a, DeviceMemory &d_b,
                 DeviceMemory &d_c, Output &out, Mode mode, unsigned tile,
                 cublasHandle_t blas, KernelEvents &events, unsigned repeat,
                 double flops, double allocation) {
  const auto h2d_start = Clock::now();
  CopyToDevice(input, d_a.data, d_b.data);
  const double h2d_ms = Ms(Clock::now() - h2d_start);

  events.Record(0);
  for (unsigned i = 0; i < repeat; ++i) {
    LaunchKernel(mode, input, tile, d_a.data, d_b.data, d_c.data, blas);
  }
  events.Record(1);
  CudaCheck(cudaStreamSynchronize(nullptr), "complete kernels");
  const double kernel_ms = events.Duration() / repeat;

  const auto d2h_start = Clock::now();
  CudaCheck(cudaMemcpy(out.data(), d_c.data, input.m * input.n * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "D2H c");
  const double d2h_ms = Ms(Clock::now() - d2h_start);

  const double gflops = kernel_ms > 0 ? flops / (kernel_ms * 1e6) : 0;
  std::cout << std::fixed << std::setprecision(6)
            << "allocation_ms=" << allocation << " h2d_ms=" << h2d_ms
            << " kernel_ms=" << kernel_ms << " d2h_ms=" << d2h_ms
            << " gflops=" << gflops << '\n';
}

}  // namespace

Output Compute(const Input &input, Mode mode, unsigned tile, unsigned repeat) {
  Output out(input.m * input.n, 0.0f);
  if (input.m == 0 || input.n == 0 || input.k == 0) {
    return out;
  }

  constexpr auto int_max =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (mode == Mode::cublas &&
      (input.m > int_max || input.k > int_max || input.n > int_max)) {
    throw std::runtime_error(
        "cuBLAS mode requires dimensions within int range");
  }

  const double flops = 2.0 * static_cast<double>(input.m) * input.k * input.n;

  DeviceMemory d_a;
  DeviceMemory d_b;
  DeviceMemory d_c;
  if (repeat) {
    CudaCheck(cudaFree(nullptr), "initialize CUDA");
  }
  const auto allocation_start = Clock::now();
  AllocateDevice(input, d_a, d_b, d_c);
  const double allocation = Ms(Clock::now() - allocation_start);

  std::optional<CublasHandle> blas;
  if (mode == Mode::cublas) {
    blas.emplace();
  }
  KernelEvents events;
  if (repeat) {
    events.Create();
  }
  auto Cycle = [&]() {
    CopyToDevice(input, d_a.data, d_b.data);
    LaunchKernel(mode, input, tile, d_a.data, d_b.data, d_c.data,
                 blas ? blas->handle : nullptr);
    CudaCheck(cudaStreamSynchronize(nullptr), "complete kernel");
    CudaCheck(
        cudaMemcpy(out.data(), d_c.data, input.m * input.n * sizeof(float),
                   cudaMemcpyDeviceToHost),
        "D2H c");
  };

  Cycle();
  if (repeat) {
    TimedSeries(input, d_a, d_b, d_c, out, mode, tile,
                blas ? blas->handle : nullptr, events, repeat, flops,
                allocation);
  }
  return out;
}
