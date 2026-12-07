#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "image.h"

namespace {

enum class Mode { kGlobal, kShared };

constexpr int window_block_width = 32;
constexpr int window_block_height = 8;
constexpr int shared_rows = 8;

// Sobel kernels

__device__ bool IsBorder(int x, int y, int width, int height) {
  return x == 0 || y == 0 || x == width - 1 || y == height - 1;
}

__device__ std::uint8_t GradientMagnitude(int gx, int gy) {
  const int rounded = sqrtf(gx * gx + gy * gy) + 0.5f;
  return rounded > 255 ? 255 : rounded;
}

__device__ std::uint8_t Sobel(const std::uint8_t* center, int stride) {
  const std::uint8_t* top = center - stride;
  const std::uint8_t* bottom = center + stride;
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

struct SobelRow {
  int difference;
  int weighted_sum;
};

__device__ SobelRow ReadSobelRow(const std::uint8_t* center) {
  const int left = center[-1];
  const int right = center[1];
  return {right - left, left + 2 * center[0] + right};
}

__device__ void WriteSobelColumn(const std::uint8_t* input, int input_stride,
                                 std::uint8_t* output, int width, int height,
                                 int first_y) {
  const std::size_t stride = width;
  const int begin = first_y == 0 ? 1 : 0;
  const int end = min(shared_rows, height - 1 - first_y);

  if (first_y == 0) {
    output[0] = 0;
  }
  if (first_y + shared_rows >= height) {
    output[(height - 1 - first_y) * stride] = 0;
  }
  if (begin >= end) {
    return;
  }

  input += begin * input_stride;
  SobelRow top = ReadSobelRow(input - input_stride);
  SobelRow middle = ReadSobelRow(input);
  for (int i = begin; i < end; ++i) {
    const SobelRow bottom = ReadSobelRow(input + input_stride);
    const int gx = top.difference + 2 * middle.difference + bottom.difference;
    const int gy = bottom.weighted_sum - top.weighted_sum;
    output[i * stride] = GradientMagnitude(gx, gy);
    top = middle;
    middle = bottom;
    input += input_stride;
  }
}

__device__ void RunSobelColumn(const std::uint8_t* input, int input_stride,
                               std::uint8_t* output, int width, int height,
                               int x, int first_y) {
  if (x >= width || first_y >= height) {
    return;
  }
  const std::size_t stride = width;
  output += first_y * stride + x;
  if (x == 0 || x == width - 1) {
    for (int i = 0; i < shared_rows && first_y + i < height; ++i) {
      output[i * stride] = 0;
    }
  } else {
    WriteSobelColumn(input, input_stride, output, width, height, first_y);
  }
}

__global__ void SobelShared(const std::uint8_t* input, std::uint8_t* output,
                            int width, int height) {
  constexpr int halo = 1;
  constexpr int output_width = window_block_width;
  constexpr int output_height = window_block_height * shared_rows;
  constexpr int tile_width = output_width + 2 * halo;
  constexpr int tile_height = output_height + 2 * halo;
  __shared__ std::uint8_t tile[tile_height * tile_width];

  const int origin_x = blockIdx.x * output_width;
  const int origin_y = blockIdx.y * output_height;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  // Each warp loads consecutive pixels from one image row.
  for (int row = ty; row < tile_height; row += window_block_height) {
    const int input_y = origin_y + row - halo;
    tile[row * tile_width + tx + halo] =
        ReadPixel(input, width, height, origin_x + tx, input_y);

    // Load the two side halo pixels separately.
    if (tx == 0) {
      tile[row * tile_width] =
          ReadPixel(input, width, height, origin_x - halo, input_y);
    }
    if (tx == window_block_width - 1) {
      tile[row * tile_width + output_width + halo] =
          ReadPixel(input, width, height, origin_x + output_width, input_y);
    }
  }
  __syncthreads();

  const int x = origin_x + tx;
  const int y = origin_y + ty * shared_rows;
  // Skip the top and left halo to find the first output center.
  const int center_x = tx + halo;
  const int center_y = ty * shared_rows + halo;
  const int center = center_y * tile_width + center_x;
  RunSobelColumn(tile + center, tile_width, output, width, height, x, y);
}

// Kernel launch and GPU buffers

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

void LaunchSobel(const std::uint8_t* input, std::uint8_t* output, int width,
                 int height, Mode mode) {
  const dim3 block(window_block_width, window_block_height);
  if (mode == Mode::kGlobal) {
    const dim3 grid(1 + (width - 1) / window_block_width,
                    1 + (height - 1) / window_block_height);
    SobelGlobal<<<grid, block>>>(input, output, width, height);
  } else {
    const dim3 grid(1 + (width - 1) / window_block_width,
                    1 + (height - 1) / (window_block_height * shared_rows));
    SobelShared<<<grid, block>>>(input, output, width, height);
  }
  CheckCuda(cudaGetLastError());
}

struct DeviceImages {
  std::uint8_t* input = nullptr;
  std::uint8_t* output = nullptr;

  ~DeviceImages() {
    cudaFree(input);
    cudaFree(output);
  }
};

void UploadImage(const Image& image, DeviceImages& gpu) {
  const std::size_t bytes = image.pixels.size();
  CheckCuda(cudaMalloc(&gpu.input, bytes));
  CheckCuda(cudaMalloc(&gpu.output, bytes));
  CheckCuda(cudaMemcpy(gpu.input, image.pixels.data(), bytes,
                       cudaMemcpyHostToDevice));
}

// Submission input and output

struct Options {
  std::string input;
  std::string output;
  Mode mode = Mode::kGlobal;
};

void PrintHelp() {
  std::cout << "Usage: submission --input PATH --output PATH [--mode MODE]\n"
               "Input: 8-bit grayscale or RGB PNG without transparency.\n"
               "Output: 8-bit grayscale PNG without transparency.\n"
               "Modes: global (default), shared.\n";
}

Mode ParseMode(const std::string& value) {
  if (value == "global") {
    return Mode::kGlobal;
  }
  if (value == "shared") {
    return Mode::kShared;
  }
  throw InputError("Unknown mode: " + value);
}

void SetOption(Options& options, const std::string& flag,
               const std::string& value) {
  if (flag == "--input") {
    options.input = value;
  } else if (flag == "--output") {
    options.output = value;
  } else if (flag == "--mode") {
    options.mode = ParseMode(value);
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

void RunSubmission(const Options& options) {
  Image image = ReadGrayPng(options.input);
  DeviceImages gpu;
  UploadImage(image, gpu);
  LaunchSobel(gpu.input, gpu.output, image.width, image.height, options.mode);
  CheckCuda(cudaMemcpy(image.pixels.data(), gpu.output, image.pixels.size(),
                       cudaMemcpyDeviceToHost));
  WriteGrayPng(options.output, image);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  try {
    RunSubmission(ParseOptions(argc, argv));
    return 0;
  } catch (const InputError& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
