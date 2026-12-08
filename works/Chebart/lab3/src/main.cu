#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../include/utils.h"
#include "kernels.h"

namespace {

constexpr const char* modes[] = {"global", "shared"};

struct SobelGpu {
  unsigned char* d_grayscale = nullptr;
  unsigned char* d_edges = nullptr;
  cudaEvent_t filter_start = nullptr;
  cudaEvent_t filter_end = nullptr;
};

void PrepareGpu(const Image& input, SobelGpu& gpu) {
  const std::size_t bytes = input.h_pixels.size();
  CheckCuda(cudaMalloc(&gpu.d_grayscale, bytes), "allocate grayscale buffer");
  CheckCuda(cudaMalloc(&gpu.d_edges, bytes), "allocate edges buffer");
  CheckCuda(cudaEventCreate(&gpu.filter_start), "create filter start event");
  CheckCuda(cudaEventCreate(&gpu.filter_end), "create filter end event");

  CheckCuda(cudaMemcpy(gpu.d_grayscale, input.h_pixels.data(), bytes,
                       cudaMemcpyHostToDevice),
            "copy grayscale to GPU");
}

void ReleaseGpu(const SobelGpu& gpu) {
  if (gpu.filter_end != nullptr) {
    cudaEventDestroy(gpu.filter_end);
  }
  if (gpu.filter_start != nullptr) {
    cudaEventDestroy(gpu.filter_start);
  }
  if (gpu.d_edges != nullptr) {
    cudaFree(gpu.d_edges);
  }
  if (gpu.d_grayscale != nullptr) {
    cudaFree(gpu.d_grayscale);
  }
}

RunTimes RunOnce(const Image& input, const SobelGpu& gpu,
                 const Experiment& experiment, std::string_view mode) {
#ifdef SOBEL_BASELINE
  if (mode == "shared" && experiment.rows_per_thread != 1) {
    throw std::invalid_argument("Baseline requires one output per thread");
  }
#endif

  const dim3 block_size(experiment.block_width, experiment.block_height);
  const unsigned output_height =
      block_size.y * (mode == "shared" ? experiment.rows_per_thread : 1);
  const dim3 num_blocks((input.width - 1) / block_size.x + 1,
                        (input.height - 1) / output_height + 1);

  CheckCuda(cudaEventRecord(gpu.filter_start), "record filter start");
  if (mode == "shared") {
#ifdef SOBEL_BASELINE
    const std::size_t tile_bytes = (block_size.x + 2) * (block_size.y + 2);
    SobelSharedBaseline<<<num_blocks, block_size, tile_bytes>>>(
        gpu.d_grayscale, gpu.d_edges, input.width, input.height);
#else
    const unsigned tile_stride =
        ((block_size.x + pixels_per_word) / pixels_per_word + 1) *
        pixels_per_word;
    const std::size_t tile_bytes = tile_stride * (output_height + 2);
    SobelSharedOptimized<<<num_blocks, block_size, tile_bytes>>>(
        gpu.d_grayscale, gpu.d_edges, input.width, input.height,
        experiment.rows_per_thread, tile_stride);
#endif
  } else {
    SobelGlobal<<<num_blocks, block_size>>>(gpu.d_grayscale, gpu.d_edges,
                                            input.width, input.height);
  }
  CheckCuda(cudaGetLastError(), "launch Sobel kernel");
  CheckCuda(cudaEventRecord(gpu.filter_end), "record filter end");
  CheckCuda(cudaEventSynchronize(gpu.filter_end), "wait for Sobel kernel");

  return {ElapsedTime(gpu.filter_start, gpu.filter_end)};
}

void WriteSelectedResult(const Options& options, const Image& input,
                         const SobelGpu& gpu,
                         const std::vector<Experiment>& experiments) {
  const std::size_t bytes = input.h_pixels.size();
  Image output{input.width, input.height, 1, std::vector<unsigned char>(bytes)};
  const Experiment configuration =
      experiments.empty() ? Experiment{} : experiments.front();
  const RunTimes times = RunOnce(input, gpu, configuration, options.mode);

  CheckCuda(cudaMemcpy(output.h_pixels.data(), gpu.d_edges, bytes,
                       cudaMemcpyDeviceToHost),
            "copy edges to CPU");
  WritePng(options.output, output);
  std::cout << "Sobel " << options.mode << ": " << times.filter_ms << " ms\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }

  SobelGpu gpu;
  int exit_code = 0;

  try {
    const Options options = ParseOptions(argc, argv);
    const std::vector<Experiment> experiments =
        ReadExperiments(options.experiments);
    Image image = ReadPng(options.input);
    ConvertToGrayscale(image);
    PrepareGpu(image, gpu);
    WriteSelectedResult(options, image, gpu, experiments);

    for (const Experiment& experiment : experiments) {
      for (const char* mode : modes) {
        if (std::string_view(mode) == "global" &&
            experiment.rows_per_thread != 1) {
          continue;
        }

        for (int warmup = 0; warmup < experiment.warmups; ++warmup) {
          RunOnce(image, gpu, experiment, mode);
        }

        std::vector<float> samples(experiment.repeats);
        for (int repeat = 0; repeat < experiment.repeats; ++repeat) {
          samples[repeat] = RunOnce(image, gpu, experiment, mode).filter_ms;
        }
        PrintStatistics(mode, experiment, image, samples);
      }
    }
  } catch (const std::invalid_argument& error) {
    std::cerr << error.what() << '\n';
    exit_code = 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    exit_code = 1;
  }

  ReleaseGpu(gpu);
  return exit_code;
}
