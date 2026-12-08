#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Index = std::size_t;
constexpr Index warp_size_for_mapping = 32;
constexpr Index tile_size = warp_size_for_mapping * warp_size_for_mapping;

class InputError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

void CheckCuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

template <bool pinned>
class Buffer {
 public:
  explicit Buffer(Index count) {
    void *memory = nullptr;
    const Index bytes = count * sizeof(float);
    if constexpr (pinned) {
      CheckCuda(cudaMallocHost(&memory, bytes), "cudaMallocHost");
    } else {
      CheckCuda(cudaMalloc(&memory, bytes), "cudaMalloc");
    }
    data = static_cast<float *>(memory);
  }

  ~Buffer() {
    if constexpr (pinned) {
      cudaFreeHost(data);
    } else {
      cudaFree(data);
    }
  }

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  float *data = nullptr;
};

class Event {
 public:
  Event() { CheckCuda(cudaEventCreate(&handle), "cudaEventCreate"); }
  ~Event() { cudaEventDestroy(handle); }
  Event(const Event &) = delete;
  Event &operator=(const Event &) = delete;

  void Record() const { CheckCuda(cudaEventRecord(handle), "cudaEventRecord"); }
  void Wait() const {
    CheckCuda(cudaEventSynchronize(handle), "cudaEventSynchronize");
  }
  float Since(const Event &start) const {
    float elapsed = 0;
    CheckCuda(cudaEventElapsedTime(&elapsed, start.handle, handle),
              "cudaEventElapsedTime");
    return elapsed;
  }

 private:
  cudaEvent_t handle{};
};

template <bool strided>
__device__ Index ElementIndex(Index linear, Index count) {
  if constexpr (strided) {
    const Index tile_start = linear / tile_size * tile_size;
    // Transpose each full tile. The partial tile keeps its original indexing.
    if (count - tile_start >= tile_size) {
      const Index offset = linear - tile_start;
      return tile_start +
             offset % warp_size_for_mapping * warp_size_for_mapping +
             offset / warp_size_for_mapping;
    }
  }
  return linear;
}

template <bool strided>
__global__ void AddKernel(const float *x, const float *y, float *out,
                          Index count) {
  const Index step = Index{blockDim.x} * gridDim.x;
  for (Index linear = Index{blockIdx.x} * blockDim.x + threadIdx.x;
       linear < count; linear += step) {
    const Index i = ElementIndex<strided>(linear, count);
    out[i] = x[i] + y[i];
  }
}

template <bool strided>
__global__ void SaxpyKernel(const float *x, const float *y, float *out,
                            Index count, float alpha) {
  const Index step = Index{blockDim.x} * gridDim.x;
  for (Index linear = Index{blockIdx.x} * blockDim.x + threadIdx.x;
       linear < count; linear += step) {
    const Index i = ElementIndex<strided>(linear, count);
    out[i] = fmaf(alpha, x[i], y[i]);
  }
}

template <bool strided>
__global__ void ReluKernel(const float *x, float *out, Index count) {
  const Index step = Index{blockDim.x} * gridDim.x;
  for (Index linear = Index{blockIdx.x} * blockDim.x + threadIdx.x;
       linear < count; linear += step) {
    const Index i = ElementIndex<strided>(linear, count);
    out[i] = fmaxf(0.0f, x[i]);
  }
}

template <bool strided>
void Launch(const float *input, float *output, Index count, float alpha,
            unsigned block) {
  const auto grid =
      static_cast<unsigned>(std::min<Index>((count - 1) / block + 1, 65535));
  const float *y = input + count;
  AddKernel<strided><<<grid, block>>>(input, y, output, count);
  CheckCuda(cudaGetLastError(), "add kernel launch");
  SaxpyKernel<strided><<<grid, block>>>(input, y, output + count, count, alpha);
  CheckCuda(cudaGetLastError(), "SAXPY kernel launch");
  ReluKernel<strided><<<grid, block>>>(input, output + 2 * count, count);
  CheckCuda(cudaGetLastError(), "ReLU kernel launch");
}

struct Options {
  std::string input;
  std::string output;
  bool strided = false;
  unsigned block = 256;
  unsigned warmup = 0;
  unsigned repeats = 1;
};

template <typename Integer>
Integer ParseInteger(std::string_view value, std::string_view field) {
  Integer number{};
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, number);
  if (parsed.ec != std::errc{} || parsed.ptr != end) {
    throw InputError("Invalid integer for " + std::string(field));
  }
  return number;
}

void SetOption(Options &options, std::string_view flag,
               std::string_view value) {
  if (flag == "--input") {
    options.input = value;
  } else if (flag == "--output") {
    options.output = value;
  } else if (flag == "--mode" &&
             (value == "coalesced" || value == "noncoalesced")) {
    options.strided = value == "noncoalesced";
  } else if (flag == "--block-size") {
    options.block = ParseInteger<unsigned>(value, flag);
  } else if (flag == "--warmup") {
    options.warmup = ParseInteger<unsigned>(value, flag);
  } else if (flag == "--repeats") {
    options.repeats = ParseInteger<unsigned>(value, flag);
  } else {
    throw InputError("Invalid option or value for " + std::string(flag));
  }
}

Options ParseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; i += 2) {
    const std::string_view flag = argv[i];
    const std::string_view value = i + 1 < argc ? argv[i + 1] : "";
    if (value.empty() || value.substr(0, 2) == "--") {
      throw InputError("Missing value for " + std::string(flag));
    }
    SetOption(options, flag, value);
  }
  if (options.input.empty() || options.output.empty()) {
    throw InputError("--input and --output are required");
  }
  if (options.block == 0 || options.block > 1024 ||
      options.block % warp_size_for_mapping != 0) {
    throw InputError("--block-size must be a multiple of 32 from 32 to 1024");
  }
  if (options.repeats == 0) {
    throw InputError("--repeats must be positive");
  }
  return options;
}

struct Input {
  float alpha{};
  std::vector<float> x;
  std::vector<float> y;
};

bool ReadFloat(std::istream &file, std::string &token, float &value) {
  if (!(file >> token)) {
    return false;
  }
  char *end = nullptr;
  value = std::strtof(token.c_str(), &end);
  return end == token.c_str() + token.size() && std::isfinite(value);
}

Input ReadInput(const std::string &path) {
  std::ifstream file(path);
  if (!file) {
    throw InputError("Cannot open input: " + path);
  }
  Input input;
  std::string size, token;
  if (!(file >> size) || !ReadFloat(file, token, input.alpha)) {
    throw InputError("Expected N and a finite FP32 alpha");
  }
  const auto count = ParseInteger<Index>(size, "N");
  if (count > std::numeric_limits<Index>::max() / (3 * sizeof(float))) {
    throw InputError("N is too large");
  }
  for (Index i = 0; i < count; ++i) {
    float x, y;
    if (!ReadFloat(file, token, x) || !ReadFloat(file, token, y)) {
      throw InputError("Expected a finite FP32 pair at row " +
                       std::to_string(i + 1));
    }
    input.x.push_back(x);
    input.y.push_back(y);
  }
  if (file >> token || file.bad()) {
    throw InputError("Unexpected trailing data or input read failure");
  }
  return input;
}

void WriteOutput(const std::string &path, const float *output, Index count) {
  std::ofstream file(path);
  file << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (Index i = 0; i < count && file; ++i) {
    file << output[i] << ' ' << output[count + i] << ' '
         << output[2 * count + i] << '\n';
  }
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write output: " + path);
  }
}

double Median(std::vector<double> &samples) {
  std::sort(samples.begin(), samples.end());
  const Index mid = samples.size() / 2;
  return (samples[(samples.size() - 1) / 2] + samples[mid]) / 2;
}

struct Buffers {
  explicit Buffers(Index count)
      : host_input(2 * count),
        host_output(3 * count),
        device_input(2 * count),
        device_output(3 * count) {}

  Buffer<true> host_input;
  Buffer<true> host_output;
  Buffer<false> device_input;
  Buffer<false> device_output;
};

struct CycleEvents {
  Event start;
  Event after_h2d;
  Event after_kernels;
  Event after_d2h;
};

struct LaunchConfig {
  decltype(&Launch<false>) launch_kernels;
  Index count;
  float alpha;
  unsigned block;
};

double RunCycle(const Buffers &buffers, const LaunchConfig &config,
                const CycleEvents &events) {
  const auto wall_start = Clock::now();
  // The events and all work are issued in the same CUDA stream.
  events.start.Record();
  CheckCuda(
      cudaMemcpyAsync(buffers.device_input.data, buffers.host_input.data,
                      2 * config.count * sizeof(float), cudaMemcpyHostToDevice),
      "H2D");
  events.after_h2d.Record();
  config.launch_kernels(buffers.device_input.data, buffers.device_output.data,
                        config.count, config.alpha, config.block);
  events.after_kernels.Record();
  CheckCuda(
      cudaMemcpyAsync(buffers.host_output.data, buffers.device_output.data,
                      3 * config.count * sizeof(float), cudaMemcpyDeviceToHost),
      "D2H");
  events.after_d2h.Record();
  events.after_d2h.Wait();
  return std::chrono::duration<double, std::milli>(Clock::now() - wall_start)
      .count();
}

void Run(const Options &options, const Input &input) {
  const Index count = input.x.size();
  if (count == 0) {
    WriteOutput(options.output, nullptr, 0);
    return;
  }

  const auto allocation_start = Clock::now();
  const Buffers buffers(count);
  const double allocation_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - allocation_start)
          .count();
  std::copy(input.x.begin(), input.x.end(), buffers.host_input.data);
  std::copy(input.y.begin(), input.y.end(), buffers.host_input.data + count);

  const CycleEvents events;
  const LaunchConfig config{options.strided ? Launch<true> : Launch<false>,
                            count, input.alpha, options.block};
  std::array<std::vector<double>, 4> samples;
  for (auto &sample : samples) {
    sample.reserve(options.repeats);
  }
  for (Index i = 0; i < Index{options.warmup} + options.repeats; ++i) {
    const double wall_ms = RunCycle(buffers, config, events);
    if (i >= options.warmup) {
      samples[0].push_back(events.after_h2d.Since(events.start));
      samples[1].push_back(events.after_kernels.Since(events.after_h2d));
      samples[2].push_back(events.after_d2h.Since(events.after_kernels));
      samples[3].push_back(wall_ms);
    }
  }
  WriteOutput(options.output, buffers.host_output.data, count);
  std::cout << std::fixed << std::setprecision(6) << "timing_ms "
            << Median(samples[0]) << ' ' << Median(samples[1]) << ' '
            << Median(samples[2]) << ' ' << Median(samples[3]) << ' '
            << allocation_ms << '\n';
}

void PrintHelp() {
  std::cout
      << "Usage: submission --input PATH --output PATH [--mode MODE]\n"
         "  MODE: coalesced (default) or noncoalesced\n"
         "  Input: N alpha followed by N pairs x y (finite FP32 values)\n"
         "  Output: N rows with add, SAXPY and ReLU in input order, without a "
         "header\n"
         "  N=0 writes an empty output without using CUDA\n"
         "  --block-size N  multiple of 32 from 32 to 1024 (default 256)\n"
         "  --warmup N      number of warmup cycles (default 0)\n"
         "  --repeats N     number of measured cycles (default 1)\n"
         "  Non-empty runs log median H2D, kernels, D2H and wall-cycle times,\n"
         "  followed by the one-time buffer allocation cost, all in ms\n";
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  try {
    const auto options = ParseOptions(argc, argv);
    Run(options, ReadInput(options.input));
  } catch (const InputError &error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
