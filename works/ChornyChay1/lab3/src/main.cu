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

enum class Mode { kGlobal, kShared, kSharedVector };

constexpr int kWindowBlockWidth = 32;
constexpr int kWindowBlockHeight = 8;
constexpr int kDefaultRows = 1;

__device__ bool IsBorder(int x, int y, int width, int height) {
  return x == 0 || y == 0 || x == width - 1 || y == height - 1;
}

__device__ std::uint8_t GradientMagnitude(int gx, int gy) {
  const int rounded = sqrtf(gx * gx + gy * gy) + 0.5f;
  return rounded > 255 ? 255 : rounded;
}

__device__ std::uint8_t Sobel(const std::uint8_t* center, int stride) {
  const auto* top = center - stride;
  const auto* bottom = center + stride;
  const int gx = (top[1] - top[-1]) + 2 * (center[1] - center[-1]) +
                 (bottom[1] - bottom[-1]);
  const int gy =
      (bottom[-1] - top[-1]) + 2 * (bottom[0] - top[0]) + (bottom[1] - top[1]);
  return GradientMagnitude(gx, gy);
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

__global__ void SobelShared(const std::uint8_t* input,
                            std::uint8_t* output, int width, int height) {
  extern __shared__ std::uint8_t tile[];
  const int origin_x = blockIdx.x * blockDim.x;
  const int origin_y = blockIdx.y * blockDim.y;
  LoadLinear(input, width, height, origin_x, origin_y, tile);
  __syncthreads();

  const int x = origin_x + threadIdx.x;
  const int y = origin_y + threadIdx.y;
  if (x < width && y < height) {
    const int stride = blockDim.x + 2;
    const int center = (threadIdx.y + 1) * stride + threadIdx.x + 1;
    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    output[index] =
        IsBorder(x, y, width, height) ? 0 : Sobel(tile + center, stride);
  }
}

struct SobelRow {
  int difference;
  int weighted_sum;
};

__device__ SobelRow ReadSobelRow(const std::uint8_t* center) {
  const int left = center[-1];
  const int right = center[1];
  return {right - left, left + 2 * center[0] + right};
}

template <int Rows, bool Interior>
__device__ void WriteSobelColumn(const std::uint8_t* input, int input_stride,
                                 std::uint8_t* output, int width, int height,
                                 int first_y) {
  SobelRow top =
      Interior || first_y > 0 ? ReadSobelRow(input - input_stride) : SobelRow{};
  SobelRow middle = ReadSobelRow(input);
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    const int y = first_y + i;
    if (!Interior && y >= height) {
      break;
    }
    const SobelRow bottom =
        Interior || y + 1 < height
            ? ReadSobelRow(input +
                           static_cast<std::size_t>(i + 1) * input_stride)
            : SobelRow{};
    const int gx = top.difference + 2 * middle.difference + bottom.difference;
    const int gy = bottom.weighted_sum - top.weighted_sum;
    output[static_cast<std::size_t>(i) * width] =
        !Interior && (y == 0 || y == height - 1) ? 0
                                                 : GradientMagnitude(gx, gy);
    top = middle;
    middle = bottom;
  }
}

template <int Rows>
__device__ void RunSobelColumn(const std::uint8_t* input, int input_stride,
                               std::uint8_t* output, int width, int height,
                               int x, int first_y) {
  if (x >= width || first_y >= height) {
    return;
  }
  output += static_cast<std::size_t>(first_y) * width + x;
  if (x == 0 || x == width - 1) {
    for (int i = 0; i < Rows && first_y + i < height; ++i) {
      output[static_cast<std::size_t>(i) * width] = 0;
    }
  } else if (first_y > 0 && first_y + Rows < height) {
    WriteSobelColumn<Rows, true>(input, input_stride, output, width, height,
                                 first_y);
  } else {
    WriteSobelColumn<Rows, false>(input, input_stride, output, width, height,
                                  first_y);
  }
}

template <int Rows>
__global__ void SobelGlobalWindow(const std::uint8_t* input,
                                  std::uint8_t* output, int width, int height) {
  const int x = blockIdx.x * kWindowBlockWidth + threadIdx.x;
  const int y = (blockIdx.y * kWindowBlockHeight + threadIdx.y) * Rows;
  if (x < width && y < height) {
    const std::size_t index = static_cast<std::size_t>(y) * width + x;
    RunSobelColumn<Rows>(input + index, width, output, width, height, x, y);
  }
}

template <int Rows>
__global__ void SobelSharedWindow(const std::uint8_t* input,
                                  std::uint8_t* output, int width, int height) {
  constexpr int kTileWidth = kWindowBlockWidth + 2;
  constexpr int kTileHeight = kWindowBlockHeight * Rows + 2;
  constexpr int kThreads = kWindowBlockWidth * kWindowBlockHeight;
  __shared__ std::uint8_t tile[kTileHeight * kTileWidth];

  const int origin_x = blockIdx.x * kWindowBlockWidth;
  const int origin_y = blockIdx.y * kWindowBlockHeight * Rows;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int thread = ty * kWindowBlockWidth + tx;
  for (int i = thread; i < kTileHeight * kTileWidth; i += kThreads) {
    tile[i] = ReadPixel(input, width, height, origin_x + i % kTileWidth - 1,
                        origin_y + i / kTileWidth - 1);
  }
  __syncthreads();

  const int x = origin_x + tx;
  const int y = origin_y + ty * Rows;
  const int center = (ty * Rows + 1) * kTileWidth + tx + 1;
  RunSobelColumn<Rows>(tile + center, kTileWidth, output, width, height, x, y);
}

// Four consecutive pixels form one aligned 32-bit memory access.
__device__ uchar4 ReadFour(const std::uint8_t* input, int width, int height,
                           int x, int y) {
  if (y < 0 || y >= height || x >= width) {
    return uchar4{};
  }
  const std::size_t index = static_cast<std::size_t>(y) * width + x;
  if (width - x >= 4 && index % 4 == 0) {
    return *reinterpret_cast<const uchar4*>(input + index);
  }
  return make_uchar4(ReadPixel(input, width, height, x, y),
                     ReadPixel(input, width, height, x + 1, y),
                     ReadPixel(input, width, height, x + 2, y),
                     ReadPixel(input, width, height, x + 3, y));
}

__device__ void WriteFour(std::uint8_t* output, int width, int x, int y,
                          uchar4 pixels) {
  const std::size_t index = static_cast<std::size_t>(y) * width + x;
  if (width - x >= 4 && index % 4 == 0) {
    *reinterpret_cast<uchar4*>(output + index) = pixels;
    return;
  }
  output[index] = pixels.x;
  if (x + 1 < width) {
    output[index + 1] = pixels.y;
  }
  if (x + 2 < width) {
    output[index + 2] = pixels.z;
  }
  if (x + 3 < width) {
    output[index + 3] = pixels.w;
  }
}

// Column contributions: the horizontal version of the sliding window.
__device__ SobelRow Column(int top, int middle, int bottom) {
  return {bottom - top, top + 2 * middle + bottom};
}

__device__ std::uint8_t ColumnMagnitude(SobelRow left, SobelRow middle,
                                       SobelRow right) {
  const int gx = right.weighted_sum - left.weighted_sum;
  const int gy = left.difference + 2 * middle.difference + right.difference;
  return GradientMagnitude(gx, gy);
}

template <int BlockHeight>
__global__ void SobelSharedVector(const std::uint8_t* input,
                                  std::uint8_t* output, int width, int height) {
  constexpr int kBlockWidth = 32;
  __shared__ uchar4 tile[BlockHeight + 2][kBlockWidth + 2];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int origin_x = blockIdx.x * (4 * kBlockWidth);
  const int origin_y = blockIdx.y * BlockHeight;
  const int x = origin_x + 4 * tx;
  const int y = origin_y + ty;

  // Interior and top/bottom halo, four pixels per thread.
  tile[ty + 1][tx + 1] = ReadFour(input, width, height, x, y);
  if (ty == 0) {
    tile[0][tx + 1] = ReadFour(input, width, height, x, origin_y - 1);
  }
  if (ty == BlockHeight - 1) {
    tile[BlockHeight + 1][tx + 1] =
        ReadFour(input, width, height, x, origin_y + BlockHeight);
  }

  // Only the adjacent byte of each side word is needed, including corners.
  const int thread = ty * kBlockWidth + tx;
  if (thread < 2 * (BlockHeight + 2)) {
    const int row = thread / 2;
    const int halo_y = origin_y + row - 1;
    if (thread % 2 == 0) {
      tile[row][0] = make_uchar4(
          0, 0, 0, ReadPixel(input, width, height, origin_x - 1, halo_y));
    } else {
      tile[row][kBlockWidth + 1] = make_uchar4(
          ReadPixel(input, width, height, origin_x + 4 * kBlockWidth, halo_y),
          0, 0, 0);
    }
  }
  __syncthreads();

  if (x >= width || y >= height) {
    return;
  }

  uchar4 result{};
  if (y > 0 && y < height - 1) {
    const uchar4 top = tile[ty][tx + 1];
    const uchar4 middle = tile[ty + 1][tx + 1];
    const uchar4 bottom = tile[ty + 2][tx + 1];

    const SobelRow a = Column(tile[ty][tx].w, tile[ty + 1][tx].w,
                              tile[ty + 2][tx].w);
    const SobelRow b = Column(top.x, middle.x, bottom.x);
    const SobelRow c = Column(top.y, middle.y, bottom.y);
    const SobelRow d = Column(top.z, middle.z, bottom.z);
    const SobelRow e = Column(top.w, middle.w, bottom.w);
    const SobelRow f = Column(tile[ty][tx + 2].x, tile[ty + 1][tx + 2].x,
                              tile[ty + 2][tx + 2].x);

    if (x > 0 && x < width - 1) {
      result.x = ColumnMagnitude(a, b, c);
    }
    if (x + 1 < width - 1) {
      result.y = ColumnMagnitude(b, c, d);
    }
    if (x + 2 < width - 1) {
      result.z = ColumnMagnitude(c, d, e);
    }
    if (x + 3 < width - 1) {
      result.w = ColumnMagnitude(d, e, f);
    }
  }
  WriteFour(output, width, x, y, result);
}

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

template <int Rows>
void LaunchWindow(const std::uint8_t* input, std::uint8_t* output, int width,
                  int height, Mode mode) {
  const dim3 block(kWindowBlockWidth, kWindowBlockHeight);
  const dim3 grid(1 + (width - 1) / kWindowBlockWidth,
                  1 + (height - 1) / (kWindowBlockHeight * Rows));
  if (mode == Mode::kGlobal) {
    SobelGlobalWindow<Rows><<<grid, block>>>(input, output, width, height);
  } else {
    SobelSharedWindow<Rows><<<grid, block>>>(input, output, width, height);
  }
}

void LaunchSobel(const std::uint8_t* input, std::uint8_t* output, int width,
                 int height, Mode mode, dim3 block, int rows) {
  if (mode == Mode::kSharedVector) {
    const dim3 grid(1 + (width - 1) / (4 * block.x),
                    1 + (height - 1) / block.y);
    if (block.y == 4) {
      SobelSharedVector<4><<<grid, block>>>(input, output, width, height);
    } else if (block.y == 8) {
      SobelSharedVector<8><<<grid, block>>>(input, output, width, height);
    } else {
      SobelSharedVector<16><<<grid, block>>>(input, output, width, height);
    }
  } else if (rows == 4) {
    LaunchWindow<4>(input, output, width, height, mode);
  } else if (rows == 8) {
    LaunchWindow<8>(input, output, width, height, mode);
  } else {
    const dim3 grid(1 + (width - 1) / block.x, 1 + (height - 1) / block.y);
    if (mode == Mode::kGlobal) {
      SobelGlobal<<<grid, block>>>(input, output, width, height);
    } else {
      const std::size_t bytes = (block.x + 2) * (block.y + 2);
      SobelShared<<<grid, block, bytes>>>(input, output, width, height);
    }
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
  int rows = kDefaultRows;
  dim3 block{kWindowBlockWidth, kWindowBlockHeight};
};

void PrintHelp() {
  std::cout << "Usage: submission --input PATH --output PATH [--mode MODE] "
               "[--rows N] [--block WxH]\n"
               "       submission --benchmark\n"
               "       submission --profile MODE N [WxH]\n"
               "Modes: global (default), shared, shared-vector.\n"
               "Rows per thread: 1 (default), 4 or 8; rows > 1 need 32x8.\n"
               "Blocks: 8x8, 16x16, 32x4, 32x8 (default), 32x16.\n"
               "shared-vector computes 4 horizontal pixels; needs rows=1 "
               "and block width 32.\n";
}

Mode ParseMode(const std::string& value) {
  if (value == "global") {
    return Mode::kGlobal;
  }
  if (value == "shared") {
    return Mode::kShared;
  }
  if (value == "shared-vector") {
    return Mode::kSharedVector;
  }
  throw InputError("Unknown mode: " + value);
}

dim3 ParseBlock(const std::string& value) {
  if (value == "8x8") {
    return dim3(8, 8);
  }
  if (value == "16x16") {
    return dim3(16, 16);
  }
  if (value == "32x4") {
    return dim3(32, 4);
  }
  if (value == "32x8") {
    return dim3(32, 8);
  }
  if (value == "32x16") {
    return dim3(32, 16);
  }
  throw InputError("Unsupported block: " + value);
}

int ParseRows(const std::string& value) {
  if (value == "1" || value == "4" || value == "8") {
    return std::stoi(value);
  }
  throw InputError("Rows must be 1, 4 or 8");
}

void CheckConfiguration(Mode mode, int rows, dim3 block) {
  if (mode == Mode::kSharedVector) {
    if (rows != 1 || block.x != 32) {
      throw InputError("shared-vector needs rows=1 and block width 32");
    }
  } else if (rows > 1 && (block.x != 32 || block.y != 8)) {
    throw InputError("Vertical windows need block 32x8");
  }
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
    } else if (flag == "--rows") {
      options.rows = ParseRows(argv[i]);
    } else if (flag == "--block") {
      options.block = ParseBlock(argv[i]);
    } else {
      throw InputError("Unknown option: " + flag);
    }
  }
  if (options.input.empty() || options.output.empty()) {
    throw InputError("--input and --output are required");
  }
  CheckConfiguration(options.mode, options.rows, options.block);
  return options;
}

void RunSubmission(const Options& options) {
  Image image = ReadGrayPng(options.input);
  const DeviceImages gpu(image);
  LaunchSobel(gpu.input.get(), gpu.output.get(), image.width, image.height,
              options.mode, options.block, options.rows);
  CheckCuda(cudaMemcpy(image.pixels.data(), gpu.output.get(),
                       image.pixels.size(), cudaMemcpyDeviceToHost));
  WriteGrayPng(options.output, image);
}

constexpr int kWarmups = 3;
constexpr int kSamples = 15;
constexpr int kLaunchesPerSample = 10;

struct Event {
  Event() { CheckCuda(cudaEventCreate(&handle)); }
  ~Event() { cudaEventDestroy(handle); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  cudaEvent_t handle = nullptr;
};

float TimeSobel(const Image& image, const DeviceImages& gpu, Mode mode,
                dim3 block, int rows) {
  const auto launch = [&] {
    LaunchSobel(gpu.input.get(), gpu.output.get(), image.width, image.height,
                mode, block, rows);
  };
  const Event start;
  const Event stop;
  for (int i = 0; i < kWarmups; ++i) {
    launch();
  }
  std::vector<float> samples(kSamples);
  for (float& elapsed : samples) {
    CheckCuda(cudaEventRecord(start.handle));
    for (int i = 0; i < kLaunchesPerSample; ++i) {
      launch();
    }
    CheckCuda(cudaEventRecord(stop.handle));
    CheckCuda(cudaEventSynchronize(stop.handle));
    CheckCuda(cudaEventElapsedTime(&elapsed, start.handle, stop.handle));
  }
  std::sort(samples.begin(), samples.end());
  return samples[kSamples / 2] / kLaunchesPerSample;
}

const char* ModeName(Mode mode) {
  if (mode == Mode::kGlobal) {
    return "global";
  }
  if (mode == Mode::kShared) {
    return "shared";
  }
  return "shared-vector";
}

Image SyntheticImage(int width, int height) {
  const std::size_t row_size = width;
  const std::size_t count = row_size * height;
  Image image{width, height, std::vector<std::uint8_t>(count)};
  std::mt19937 rng(42);
  for (auto& pixel : image.pixels) {
    pixel = rng() % 256;
  }
  return image;
}

void PrintTiming(const Image& image, const DeviceImages& gpu, Mode mode,
                 dim3 block, int rows) {
  const float ms = TimeSobel(image, gpu, mode, block, rows);
  std::cout << ModeName(mode) << " width=" << image.width
            << " height=" << image.height << " block=" << block.x << 'x'
            << block.y << " rows=" << rows << " ms=" << ms
            << " MPix/s=" << image.pixels.size() / (1000.0 * ms) << '\n';
}

void BenchmarkImage(int width, int height) {
  const Image image = SyntheticImage(width, height);
  const DeviceImages gpu(image);
  const dim3 window_block(kWindowBlockWidth, kWindowBlockHeight);
  for (const dim3 block :
       {dim3(8, 8), dim3(16, 16), dim3(32, 4), window_block, dim3(32, 16)}) {
    for (Mode mode : {Mode::kGlobal, Mode::kShared}) {
      PrintTiming(image, gpu, mode, block, 1);
    }
    if (block.x == 32) {
      PrintTiming(image, gpu, Mode::kSharedVector, block, 1);
    }
  }
  for (int rows : {4, 8}) {
    for (Mode mode : {Mode::kGlobal, Mode::kShared}) {
      PrintTiming(image, gpu, mode, window_block, rows);
    }
  }
}

void RunBenchmark() {
  int device = 0;
  cudaDeviceProp properties{};
  CheckCuda(cudaGetDevice(&device));
  CheckCuda(cudaGetDeviceProperties(&properties, device));
  std::cout << "GPU=" << properties.name << " warmups=" << kWarmups
            << " samples=" << kSamples
            << " launches_per_sample=" << kLaunchesPerSample << '\n'
            << std::fixed << std::setprecision(6);
  BenchmarkImage(640, 480);
  BenchmarkImage(1920, 1080);
  BenchmarkImage(3840, 2160);
  BenchmarkImage(7680, 4320);
}

void RunProfile(Mode mode, int rows, dim3 block) {
  CheckConfiguration(mode, rows, block);
  const Image image = SyntheticImage(3840, 2160);
  const DeviceImages gpu(image);
  LaunchSobel(gpu.input.get(), gpu.output.get(), image.width, image.height,
              mode, block, rows);
  CheckCuda(cudaDeviceSynchronize());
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
    } else if ((argc == 4 || argc == 5) && std::string(argv[1]) == "--profile") {
      const dim3 block = argc == 5 ? ParseBlock(argv[4]) : dim3(32, 8);
      RunProfile(ParseMode(argv[2]), ParseRows(argv[3]), block);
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
