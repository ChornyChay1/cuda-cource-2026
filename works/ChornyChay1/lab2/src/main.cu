#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Shape {
  int m;
  int k;
  int n;
};

struct FreeDevice {
  void operator()(float* pointer) const { cudaFree(pointer); }
};

struct DeviceMatrices {
  std::unique_ptr<float, FreeDevice> a;
  std::unique_ptr<float, FreeDevice> b;
  std::unique_ptr<float, FreeDevice> c;

  void Upload(Shape shape, const float* host_a, const float* host_b);
};

// Matrix multiplication and GPU buffers

__global__ void NaiveMatmul(const float* a, const float* b, float* c,
                            Shape shape) {
  const auto row =
      static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const auto col =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < shape.m && col < shape.n) {
    float sum = 0.0f;
    for (int k = 0; k < shape.k; ++k) {
      sum = fmaf(a[row * shape.k + k],
                 b[static_cast<std::size_t>(k) * shape.n + col], sum);
    }
    c[row * shape.n + col] = sum;
  }
}

__global__ void TiledMatmul(const float* a, const float* b, float* c,
                            Shape shape) {
  extern __shared__ float shared[];
  const int tile = blockDim.x;
  float* tile_a = shared;
  float* tile_b = shared + tile * tile;
  const int x = threadIdx.x;
  const int y = threadIdx.y;
  const auto row = static_cast<std::size_t>(blockIdx.y) * tile + y;
  const auto col = static_cast<std::size_t>(blockIdx.x) * tile + x;
  const int local = y * tile + x;
  float sum = 0.0f;
  for (std::size_t start = 0; start < shape.k; start += tile) {
    const auto a_col = start + x;
    const auto b_row = start + y;
    tile_a[local] =
        (row < shape.m && a_col < shape.k) ? a[row * shape.k + a_col] : 0.0f;
    tile_b[local] =
        (b_row < shape.k && col < shape.n) ? b[b_row * shape.n + col] : 0.0f;
    __syncthreads();
    for (int k = 0; k < tile; ++k) {
      sum = fmaf(tile_a[y * tile + k], tile_b[k * tile + x], sum);
    }
    __syncthreads();
  }
  if (row < shape.m && col < shape.n) {
    c[row * shape.n + col] = sum;
  }
}

constexpr int kFullTile = 32;
constexpr int kBlockRows = 8;
constexpr int kRowsPerThread = kFullTile / kBlockRows;

bool UseFullTiles32(Shape shape, int tile) {
  return tile == kFullTile && shape.m % tile == 0 && shape.n % tile == 0 &&
         shape.k % tile == 0;
}

__global__ __launch_bounds__(kFullTile* kBlockRows,
                             4) void TiledMatmulFull32(const float* a,
                                                       const float* b, float* c,
                                                       Shape shape) {
  __shared__ float tile_a[kFullTile][kFullTile];
  __shared__ float tile_b[kFullTile][kFullTile];
  const int x = threadIdx.x;
  const int y = threadIdx.y;
  const auto row = static_cast<std::size_t>(blockIdx.y) * kFullTile + y;
  const auto col = static_cast<std::size_t>(blockIdx.x) * kFullTile + x;
  float sums[kRowsPerThread] = {};

  for (std::size_t start = 0; start < shape.k; start += kFullTile) {
#pragma unroll
    for (int r = 0; r < kRowsPerThread; ++r) {
      const int offset = r * kBlockRows;
      tile_a[y + offset][x] = a[(row + offset) * shape.k + start + x];
      tile_b[y + offset][x] = b[(start + y + offset) * shape.n + col];
    }
    __syncthreads();
    for (int k = 0; k < kFullTile; ++k) {
      const float b_value = tile_b[k][x];
#pragma unroll
      for (int r = 0; r < kRowsPerThread; ++r) {
        sums[r] = fmaf(tile_a[y + r * kBlockRows][k], b_value, sums[r]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < kRowsPerThread; ++r) {
    c[(row + r * kBlockRows) * shape.n + col] = sums[r];
  }
}

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

void LaunchMatmul(const float* a, const float* b, float* c, Shape shape,
                  bool tiled, int tile) {
  const dim3 block(tile, tile);
  const dim3 grid(1 + (shape.n - 1) / tile, 1 + (shape.m - 1) / tile);
  if (tiled && UseFullTiles32(shape, tile)) {
    TiledMatmulFull32<<<grid, dim3(kFullTile, kBlockRows)>>>(a, b, c, shape);
  } else if (tiled) {
    TiledMatmul<<<grid, block, 2 * tile * tile * sizeof(float)>>>(a, b, c,
                                                                  shape);
  } else {
    NaiveMatmul<<<grid, block>>>(a, b, c, shape);
  }
  CheckCuda(cudaGetLastError());
}

cudaFuncAttributes MatmulAttributes(bool tiled, bool full_tiles_32) {
  cudaFuncAttributes attributes{};
  if (full_tiles_32) {
    CheckCuda(cudaFuncGetAttributes(&attributes, TiledMatmulFull32));
  } else if (tiled) {
    CheckCuda(cudaFuncGetAttributes(&attributes, TiledMatmul));
  } else {
    CheckCuda(cudaFuncGetAttributes(&attributes, NaiveMatmul));
  }
  return attributes;
}

std::unique_ptr<float, FreeDevice> AllocateDevice(std::size_t bytes) {
  float* pointer = nullptr;
  CheckCuda(cudaMalloc(&pointer, bytes));
  return std::unique_ptr<float, FreeDevice>(pointer);
}

void DeviceMatrices::Upload(Shape shape, const float* host_a,
                            const float* host_b) {
  const auto a_bytes =
      static_cast<std::size_t>(shape.m) * shape.k * sizeof(float);
  const auto b_bytes =
      static_cast<std::size_t>(shape.k) * shape.n * sizeof(float);
  const auto c_bytes =
      static_cast<std::size_t>(shape.m) * shape.n * sizeof(float);
  a = AllocateDevice(a_bytes);
  b = AllocateDevice(b_bytes);
  c = AllocateDevice(c_bytes);
  CheckCuda(cudaMemcpy(a.get(), host_a, a_bytes, cudaMemcpyHostToDevice));
  CheckCuda(cudaMemcpy(b.get(), host_b, b_bytes, cudaMemcpyHostToDevice));
}

// Submission input and output

class InputError : public std::runtime_error {
 public:
  explicit InputError(const std::string& message)
      : std::runtime_error(message) {}
};

struct Options {
  std::string input;
  std::string output;
  bool tiled = true;
  int tile = 16;
};

struct Matrices {
  Shape shape{};
  std::vector<float> a;
  std::vector<float> b;
};

void PrintHelp() {
  std::cout
      << "Usage: submission --input PATH --output PATH [--mode naive|tiled]"
         " [--tile 8|16|32]\n"
         "       submission --benchmark\n"
         "Input: positive M K N, then row-major FP32 matrices A and B.\n"
         "Output: M N, then row-major FP32 matrix C.\n"
         "Defaults: --mode tiled --tile 16.\n";
}

void SetOption(Options& options, const std::string& flag,
               const std::string& value) {
  if (flag == "--input") {
    options.input = value;
  } else if (flag == "--output") {
    options.output = value;
  } else if (flag == "--mode") {
    if (value != "naive" && value != "tiled") {
      throw InputError("--mode must be naive or tiled");
    }
    options.tiled = value == "tiled";
  } else if (flag == "--tile") {
    if (value != "8" && value != "16" && value != "32") {
      throw InputError("--tile must be 8, 16, or 32");
    }
    options.tile = std::stoi(value);
  } else {
    throw InputError("Unknown option: " + flag);
  }
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; i += 2) {
    const std::string flag = argv[i];
    if (i + 1 == argc) {
      throw InputError("Missing value for " + flag);
    }
    const std::string value = argv[i + 1];
    if (value.empty() || value.compare(0, 2, "--") == 0) {
      throw InputError("Missing value for " + flag);
    }
    SetOption(options, flag, value);
  }
  if (options.input.empty() || options.output.empty()) {
    throw InputError("--input and --output are required");
  }
  return options;
}

int ReadDimension(std::istream& file) {
  std::string token;
  if (!(file >> token)) {
    throw InputError("Expected M K N");
  }
  const char* first = token.data();
  const char* last = first + token.size();
  if (*first == '+') {
    ++first;
  }
  int value = 0;
  const auto parsed = std::from_chars(first, last, value);
  if (parsed.ec != std::errc{} || parsed.ptr != last || value <= 0) {
    throw InputError("M, K and N must be positive integers");
  }
  return value;
}

std::size_t ElementCount(int rows, int columns) {
  const auto size = static_cast<std::size_t>(rows);
  if (size > std::vector<float>().max_size() / columns) {
    throw InputError("Matrix dimensions are too large");
  }
  return size * columns;
}

std::vector<float> ReadMatrix(std::istream& file, std::size_t count,
                              const char* name) {
  std::vector<float> matrix;
  std::string token;
  for (std::size_t i = 0; i < count; ++i) {
    if (!(file >> token)) {
      throw InputError(std::string("Missing value in ") + name);
    }
    char* end = nullptr;
    const float value = std::strtof(token.c_str(), &end);
    if (end != token.c_str() + token.size() || !std::isfinite(value)) {
      throw InputError(std::string("Invalid FP32 value in ") + name);
    }
    matrix.push_back(value);
  }
  return matrix;
}

Matrices ReadInput(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw InputError("Cannot open input: " + path);
  }
  const Shape shape{ReadDimension(file), ReadDimension(file),
                    ReadDimension(file)};
  ElementCount(shape.m, shape.n);
  Matrices input{shape, ReadMatrix(file, ElementCount(shape.m, shape.k), "A"),
                 ReadMatrix(file, ElementCount(shape.k, shape.n), "B")};
  std::string extra;
  if (file >> extra || file.bad()) {
    throw InputError("Expected exactly M*K + K*N matrix values");
  }
  return input;
}

void WriteOutput(const std::string& path, Shape shape,
                 const std::vector<float>& result) {
  std::ofstream file(path);
  if (!file) {
    throw std::runtime_error("Cannot open output: " + path);
  }
  file << shape.m << ' ' << shape.n << '\n';
  file << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (int i = 0; i < shape.m; ++i) {
    for (int j = 0; j < shape.n; ++j) {
      if (j > 0) {
        file << ' ';
      }
      file << result[static_cast<std::size_t>(i) * shape.n + j];
    }
    file << '\n';
  }
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write output: " + path);
  }
}

void RunSubmission(const Options& options) {
  const Matrices input_host = ReadInput(options.input);
  const Shape shape = input_host.shape;
  DeviceMatrices matrices_device;
  matrices_device.Upload(shape, input_host.a.data(), input_host.b.data());
  LaunchMatmul(matrices_device.a.get(), matrices_device.b.get(),
               matrices_device.c.get(), shape, options.tiled, options.tile);
  std::vector<float> result_host(ElementCount(shape.m, shape.n));
  CheckCuda(cudaMemcpy(result_host.data(), matrices_device.c.get(),
                       result_host.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
  for (const float value : result_host) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("The result is outside the finite FP32 range");
    }
  }
  WriteOutput(options.output, shape, result_host);
}

// Benchmarks

constexpr int kWarmups = 3;
constexpr int kRepeats = 30;
constexpr int kBankBlocks = 256;
constexpr int kBankThreads = 256;
constexpr int kBankReads = 256;

enum class BenchmarkMode { kNaive, kTiled, kCublas };

void CheckBlas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLAS error " + std::to_string(status));
  }
}

struct Stopwatch {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  ~Stopwatch() {
    if (stop != nullptr) {
      cudaEventDestroy(stop);
    }
    if (start != nullptr) {
      cudaEventDestroy(start);
    }
  }

  void Create() {
    CheckCuda(cudaEventCreate(&start));
    CheckCuda(cudaEventCreate(&stop));
  }

  void Begin() { CheckCuda(cudaEventRecord(start)); }

  float End() {
    CheckCuda(cudaEventRecord(stop));
    CheckCuda(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CheckCuda(cudaEventElapsedTime(&ms, start, stop));
    return ms;
  }
};

struct Blas {
  cublasHandle_t handle = nullptr;

  ~Blas() {
    if (handle != nullptr) {
      cublasDestroy(handle);
    }
  }

  void Multiply(const DeviceMatrices& gpu, Shape shape) const {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // The row-major buffers look transposed to cuBLAS. Compute C^T = B^T A^T.
    CheckBlas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, shape.n, shape.m,
                           shape.k, &alpha, gpu.b.get(), CUDA_R_32F, shape.n,
                           gpu.a.get(), CUDA_R_32F, shape.k, &beta, gpu.c.get(),
                           CUDA_R_32F, shape.n, CUBLAS_COMPUTE_32F_PEDANTIC,
                           CUBLAS_GEMM_DEFAULT));
  }
};

float Median(std::vector<float>& samples) {
  std::sort(samples.begin(), samples.end());
  return (samples[kRepeats / 2 - 1] + samples[kRepeats / 2]) / 2;
}

void RunMatmul(const DeviceMatrices& gpu, Shape shape, int tile,
               BenchmarkMode mode, const Blas& blas) {
  if (mode == BenchmarkMode::kCublas) {
    blas.Multiply(gpu, shape);
  } else {
    LaunchMatmul(gpu.a.get(), gpu.b.get(), gpu.c.get(), shape,
                 mode == BenchmarkMode::kTiled, tile);
  }
}

float TimeMatmul(const DeviceMatrices& gpu, Shape shape, int tile,
                 BenchmarkMode mode, const Blas& blas, Stopwatch& timer) {
  for (int i = 0; i < kWarmups; ++i) {
    RunMatmul(gpu, shape, tile, mode, blas);
  }
  std::vector<float> samples;
  for (int i = 0; i < kRepeats; ++i) {
    timer.Begin();
    RunMatmul(gpu, shape, tile, mode, blas);
    samples.push_back(timer.End());
  }
  return Median(samples);
}

void PrintMatmul(Shape shape, BenchmarkMode mode, int tile, float ms) {
  const double operations = 2.0 * shape.m * shape.k * shape.n;
  const bool tiled = mode == BenchmarkMode::kTiled;
  const char* name = tiled ? "tiled" : "naive";
  if (mode == BenchmarkMode::kCublas) {
    name = "cuBLAS";
  }
  std::cout << name << " M=" << shape.m << " K=" << shape.k << " N=" << shape.n
            << " tile=" << tile << " ms=" << ms
            << " GFLOP/s=" << operations / (ms * 1e6);
  if (mode != BenchmarkMode::kCublas) {
    const bool full_tiles_32 = tiled && UseFullTiles32(shape, tile);
    const auto attributes = MatmulAttributes(tiled, full_tiles_32);
    const auto dynamic_bytes =
        tiled && !full_tiles_32 ? 2 * tile * tile * sizeof(float) : 0;
    std::cout << " registers/thread=" << attributes.numRegs
              << " shared_bytes/block="
              << attributes.sharedSizeBytes + dynamic_bytes << " threads/block="
              << (full_tiles_32 ? kFullTile * kBlockRows : tile * tile);
  }
  std::cout << '\n';
}

void BenchmarkShape(Shape shape, const Blas& blas, Stopwatch& timer) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> random(-1.0f, 1.0f);
  std::vector<float> a(shape.m * shape.k);
  std::vector<float> b(shape.k * shape.n);
  for (float& value : a) {
    value = random(rng);
  }
  for (float& value : b) {
    value = random(rng);
  }
  DeviceMatrices gpu;
  gpu.Upload(shape, a.data(), b.data());
  for (const int tile : {8, 16, 32}) {
    for (const BenchmarkMode mode :
         {BenchmarkMode::kNaive, BenchmarkMode::kTiled}) {
      const float ms = TimeMatmul(gpu, shape, tile, mode, blas, timer);
      PrintMatmul(shape, mode, tile, ms);
    }
  }
  const float ms =
      TimeMatmul(gpu, shape, 0, BenchmarkMode::kCublas, blas, timer);
  PrintMatmul(shape, BenchmarkMode::kCublas, 0, ms);
}

__global__ void BankReads(float* output, int stride) {
  extern __shared__ volatile float data[];
  const int t = threadIdx.x;
  for (int i = t; i < 32 * 32; i += blockDim.x) {
    data[(i / 32) * stride + i % 32] = static_cast<float>(i);
  }
  __syncthreads();

  // Within one warp all lanes read the same column of different rows.
  const int row = t % 32;
  const int warp = t / 32;
  float sum = 0.0f;
  for (int i = 0; i < kBankReads; ++i) {
    const int col = (i + warp) % 32;
    sum += data[row * stride + col];
  }
  output[blockIdx.x * blockDim.x + t] = sum;
}

void LaunchBankReads(float* output, int stride) {
  BankReads<<<kBankBlocks, kBankThreads, 32 * stride * sizeof(float)>>>(output,
                                                                        stride);
  CheckCuda(cudaGetLastError());
}

float TimeBankReads(float* output, int stride, Stopwatch& timer) {
  for (int i = 0; i < kWarmups; ++i) {
    LaunchBankReads(output, stride);
  }
  std::vector<float> samples;
  for (int i = 0; i < kRepeats; ++i) {
    timer.Begin();
    LaunchBankReads(output, stride);
    samples.push_back(timer.End());
  }
  return Median(samples);
}

std::vector<float> ReadBankOutput(const float* output) {
  std::vector<float> host(kBankBlocks * kBankThreads);
  CheckCuda(cudaMemcpy(host.data(), output, host.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
  return host;
}

void BenchmarkBanks(Stopwatch& timer) {
  const std::unique_ptr<float, FreeDevice> output =
      AllocateDevice(kBankBlocks * kBankThreads * sizeof(float));
  const float compact_ms = TimeBankReads(output.get(), 32, timer);
  const auto compact = ReadBankOutput(output.get());
  const float padded_ms = TimeBankReads(output.get(), 33, timer);
  if (compact != ReadBankOutput(output.get())) {
    throw std::runtime_error("Bank experiment returned different sums");
  }
  std::cout << "bank stride=32 ms=" << compact_ms << '\n'
            << "bank stride=33 ms=" << padded_ms << '\n';
}

void RunBenchmark() {
  cudaDeviceProp device{};
  int device_id = 0;
  int driver = 0;
  int runtime = 0;
  CheckCuda(cudaGetDevice(&device_id));
  CheckCuda(cudaGetDeviceProperties(&device, device_id));
  CheckCuda(cudaDriverGetVersion(&driver));
  CheckCuda(cudaRuntimeGetVersion(&runtime));
  Blas blas;
  CheckBlas(cublasCreate(&blas.handle));
  int blas_version = 0;
  CheckBlas(cublasGetVersion(blas.handle, &blas_version));
  std::cout << "GPU=" << device.name << " CUDA_driver_API=" << driver
            << " CUDA_runtime=" << runtime << " cuBLAS=" << blas_version
            << " warmups=" << kWarmups << " repeats=" << kRepeats << '\n'
            << std::fixed << std::setprecision(6);

  Stopwatch timer;
  timer.Create();
  for (const Shape shape :
       {Shape{127, 65, 257}, Shape{512, 512, 512}, Shape{1024, 1024, 1024}}) {
    BenchmarkShape(shape, blas, timer);
  }
  BenchmarkBanks(timer);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  try {
    if (argc == 2 && std::string(argv[1]) == "--benchmark") {
      RunBenchmark();
    } else {
      RunSubmission(ParseOptions(argc, argv));
    }
    return 0;
  } catch (const InputError& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
