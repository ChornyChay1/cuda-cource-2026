#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "image.h"

namespace {

enum class Mode { kGlobal, kSharedLinear, kShared };

__device__ bool IsBorder(int x, int y, int width, int height) {
  return x == 0 || y == 0 || x == width - 1 || y == height - 1;
}

__device__ std::uint8_t Sobel(const std::uint8_t* center, int stride) {
  const auto* top = center - stride;
  const auto* bottom = center + stride;
  const int gx = (top[1] - top[-1]) + 2 * (center[1] - center[-1]) +
                 (bottom[1] - bottom[-1]);
  const int gy =
      (bottom[-1] - top[-1]) + 2 * (bottom[0] - top[0]) + (bottom[1] - top[1]);
  const int rounded = static_cast<int>(sqrtf(gx * gx + gy * gy) + 0.5f);
  return rounded > 255 ? 255 : rounded;
}

__global__ void SobelGlobal(const std::uint8_t* input, std::uint8_t* output,
                            int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < width && y < height) {
    const std::size_t row = y;
    const std::size_t index = row * width + x;
    output[index] =
        IsBorder(x, y, width, height) ? 0 : Sobel(input + index, width);
  }
}

__device__ std::uint8_t ReadPixel(const std::uint8_t* input, int width,
                                  int height, int x, int y) {
  if (x < 0 || y < 0 || x >= width || y >= height) {
    return 0;
  }
  const std::size_t row = y;
  return input[row * width + x];
}

__device__ void LoadLinear(const std::uint8_t* input, int width, int height,
                           int origin_x, int origin_y, std::uint8_t* tile) {
  const int tile_width = blockDim.x + 2;
  const int tile_height = blockDim.y + 2;
  const int thread = threadIdx.y * blockDim.x + threadIdx.x;
  const int threads = blockDim.x * blockDim.y;
  for (int i = thread; i < tile_width * tile_height; i += threads) {
    tile[i] = ReadPixel(input, width, height, origin_x + i % tile_width - 1,
                        origin_y + i / tile_width - 1);
  }
}

__device__ void LoadRows(const std::uint8_t* input, int width, int height,
                         int origin_x, int origin_y, std::uint8_t* tile) {
  const int tile_width = blockDim.x + 2;
  const int tile_height = blockDim.y + 2;
  for (int y = threadIdx.y; y < tile_height; y += blockDim.y) {
    for (int x = threadIdx.x; x < tile_width; x += blockDim.x) {
      tile[y * tile_width + x] =
          ReadPixel(input, width, height, origin_x + x - 1, origin_y + y - 1);
    }
  }
}

template <bool Rows>
__global__ void SobelShared(const std::uint8_t* input, std::uint8_t* output,
                            int width, int height) {
  extern __shared__ std::uint8_t tile[];
  const int origin_x = blockIdx.x * blockDim.x;
  const int origin_y = blockIdx.y * blockDim.y;
  if constexpr (Rows) {
    LoadRows(input, width, height, origin_x, origin_y, tile);
  } else {
    LoadLinear(input, width, height, origin_x, origin_y, tile);
  }
  __syncthreads();

  const int x = origin_x + threadIdx.x;
  const int y = origin_y + threadIdx.y;
  if (x < width && y < height) {
    const int stride = blockDim.x + 2;
    const int center = (threadIdx.y + 1) * stride + threadIdx.x + 1;
    const std::size_t row = y;
    output[row * width + x] =
        IsBorder(x, y, width, height) ? 0 : Sobel(tile + center, stride);
  }
}

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

void LaunchSobel(const std::uint8_t* input, std::uint8_t* output, int width,
                 int height, Mode mode, dim3 block) {
  const dim3 grid(1 + (width - 1) / block.x, 1 + (height - 1) / block.y);
  const std::size_t shared_bytes = (block.x + 2) * (block.y + 2);
  if (mode == Mode::kGlobal) {
    SobelGlobal<<<grid, block>>>(input, output, width, height);
  } else if (mode == Mode::kSharedLinear) {
    SobelShared<false>
        <<<grid, block, shared_bytes>>>(input, output, width, height);
  } else {
    SobelShared<true>
        <<<grid, block, shared_bytes>>>(input, output, width, height);
  }
  CheckCuda(cudaGetLastError());
}

struct FreeDevice {
  void operator()(std::uint8_t* pointer) const { cudaFree(pointer); }
};

std::unique_ptr<std::uint8_t, FreeDevice> AllocateDevice(std::size_t bytes) {
  std::uint8_t* pointer = nullptr;
  CheckCuda(cudaMalloc(&pointer, bytes));
  return std::unique_ptr<std::uint8_t, FreeDevice>(pointer);
}

struct DeviceImages {
  explicit DeviceImages(const Image& image)
      : input(AllocateDevice(image.pixels.size())),
        output(AllocateDevice(image.pixels.size())) {
    CheckCuda(cudaMemcpy(input.get(), image.pixels.data(), image.pixels.size(),
                         cudaMemcpyHostToDevice));
  }

  std::unique_ptr<std::uint8_t, FreeDevice> input;
  std::unique_ptr<std::uint8_t, FreeDevice> output;
};

struct Options {
  std::string input;
  std::string output;
  Mode mode = Mode::kGlobal;
};

void PrintHelp() {
  std::cout
      << "Usage: submission --input PATH --output PATH [--mode global|shared]\n"
         "       submission --benchmark\n"
         "Input: 8-bit grayscale or RGB PNG without transparency.\n"
         "Output: single-channel 8-bit PNG. Default mode: global.\n";
}

Mode ParseMode(const std::string& value) {
  if (value == "global") {
    return Mode::kGlobal;
  }
  if (value == "shared") {
    return Mode::kShared;
  }
  throw InputError("Mode must be global or shared");
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (++i >= argc || std::string(argv[i]).empty() ||
        std::string(argv[i]).compare(0, 2, "--") == 0) {
      throw InputError("Missing value for " + flag);
    }
    if (flag == "--input") {
      options.input = argv[i];
    } else if (flag == "--output") {
      options.output = argv[i];
    } else if (flag == "--mode") {
      options.mode = ParseMode(argv[i]);
    } else {
      throw InputError("Unknown option: " + flag);
    }
  }
  if (options.input.empty() || options.output.empty()) {
    throw InputError("--input and --output are required");
  }
  return options;
}

void RunSubmission(const Options& options) {
  Image image = ReadGrayPng(options.input);
  const DeviceImages gpu(image);
  LaunchSobel(gpu.input.get(), gpu.output.get(), image.width, image.height,
              options.mode, dim3(16, 16));
  CheckCuda(cudaMemcpy(image.pixels.data(), gpu.output.get(),
                       image.pixels.size(), cudaMemcpyDeviceToHost));
  WriteGrayPng(options.output, image);
}

constexpr int kWarmups = 3;
constexpr int kRepeats = 30;

struct Event {
  Event() { CheckCuda(cudaEventCreate(&handle)); }
  ~Event() { cudaEventDestroy(handle); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  cudaEvent_t handle = nullptr;
};

float TimeSobel(const Image& image, const DeviceImages& gpu, Mode mode,
                dim3 block) {
  const auto launch = [&] {
    LaunchSobel(gpu.input.get(), gpu.output.get(), image.width, image.height,
                mode, block);
  };
  const Event start;
  const Event stop;
  for (int i = 0; i < kWarmups; ++i) {
    launch();
  }
  std::vector<float> samples(kRepeats);
  for (float& elapsed : samples) {
    CheckCuda(cudaEventRecord(start.handle));
    launch();
    CheckCuda(cudaEventRecord(stop.handle));
    CheckCuda(cudaEventSynchronize(stop.handle));
    CheckCuda(cudaEventElapsedTime(&elapsed, start.handle, stop.handle));
  }
  std::sort(samples.begin(), samples.end());
  return (samples[kRepeats / 2 - 1] + samples[kRepeats / 2]) / 2;
}

const char* ModeName(Mode mode) {
  if (mode == Mode::kGlobal) {
    return "global";
  }
  if (mode == Mode::kSharedLinear) {
    return "shared-linear";
  }
  return "shared";
}

void BenchmarkImage(int width, int height) {
  const std::size_t count = static_cast<std::size_t>(width) * height;
  Image image{width, height, std::vector<std::uint8_t>(count)};
  std::mt19937 rng(42);
  for (auto& pixel : image.pixels) {
    pixel = rng() % 256;
  }
  const DeviceImages gpu(image);
  for (const dim3 block : {dim3(8, 8), dim3(16, 16), dim3(32, 8)}) {
    for (Mode mode : {Mode::kGlobal, Mode::kSharedLinear, Mode::kShared}) {
      const float ms = TimeSobel(image, gpu, mode, block);
      std::cout << ModeName(mode) << " width=" << width << " height=" << height
                << " block=" << block.x << 'x' << block.y << " ms=" << ms
                << " MPix/s=" << count / (1000.0 * ms) << '\n';
    }
  }
}

void RunBenchmark() {
  int device = 0;
  cudaDeviceProp properties{};
  CheckCuda(cudaGetDevice(&device));
  CheckCuda(cudaGetDeviceProperties(&properties, device));
  std::cout << "GPU=" << properties.name << " warmups=" << kWarmups
            << " repeats=" << kRepeats << '\n'
            << std::fixed << std::setprecision(6);
  BenchmarkImage(640, 480);
  BenchmarkImage(1920, 1080);
  BenchmarkImage(3840, 2160);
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
