#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "../include/utils.h"
#include "../third_party/lodepng/system_header.h"

namespace {

bool ParseExperiment(std::istringstream& row, Experiment& experiment) {
  if (!(row >> experiment.block_width >> experiment.block_height >>
        experiment.warmups >> experiment.repeats)) {
    return false;
  }
  if (!(row >> std::ws).eof() && !(row >> experiment.rows_per_thread)) {
    return false;
  }
  return (row >> std::ws).eof();
}

bool IsExperimentValid(const Experiment& experiment) {
  const unsigned rows = experiment.rows_per_thread;
  return experiment.block_width > 0 && experiment.block_height > 0 &&
         experiment.block_width <= 1024 / experiment.block_height &&
         experiment.warmups >= 0 && experiment.repeats > 0 &&
         (rows == 1 || rows == 2 || rows == 4 || rows == 8);
}

}  // namespace

void PrintHelp() {
  std::cout
      << "submission --help\n"
      << "submission --input <PNG> --output <PNG> [--mode global|shared]\n"
      << "           [--experiments <file>]\n"
      << "Input: 8-bit RGB or grayscale PNG without transparency.\n"
      << "Output: 8-bit grayscale PNG. Default mode: global.\n"
      << "Experiments: block_width block_height warmups repeats "
         "[shared_rows] per line.\n"
      << "Shared output rows per thread: 1, 2, 4 or 8. Default: 1.\n";
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int idx = 1; idx < argc; idx += 2) {
    const std::string_view flag = argv[idx];
    if (idx + 1 >= argc || std::string_view(argv[idx + 1]).empty() ||
        std::string_view(argv[idx + 1]).substr(0, 2) == "--") {
      throw std::invalid_argument("Missing value for " + std::string(flag));
    }

    if (flag == "--input") {
      options.input = argv[idx + 1];
    } else if (flag == "--output") {
      options.output = argv[idx + 1];
    } else if (flag == "--mode") {
      options.mode = argv[idx + 1];
    } else if (flag == "--experiments") {
      options.experiments = argv[idx + 1];
    } else {
      throw std::invalid_argument("Unknown option: " + std::string(flag));
    }
  }

  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument("--input and --output are required");
  }
  if (options.mode != "global" && options.mode != "shared") {
    throw std::invalid_argument("--mode must be global or shared");
  }

  return options;
}

std::vector<Experiment> ReadExperiments(const std::string& path) {
  if (path.empty()) {
    return {};
  }

  std::ifstream file(path);
  if (!file) {
    throw std::invalid_argument("Cannot open experiments file: " + path);
  }

  std::vector<Experiment> experiments;
  std::string line;
  for (int line_number = 1; std::getline(file, line); ++line_number) {
    std::istringstream row(line);
    row >> std::ws;
    if (row.eof() || row.peek() == '#') {
      continue;
    }

    Experiment experiment;
    if (!ParseExperiment(row, experiment) || !IsExperimentValid(experiment)) {
      throw std::invalid_argument("Invalid experiment at line " +
                                  std::to_string(line_number));
    }
    experiments.push_back(experiment);
  }

  if (file.bad() || experiments.empty()) {
    throw std::invalid_argument("No valid experiments in: " + path);
  }
  return experiments;
}

void PrintStatistics(const char* mode, const Experiment& experiment,
                     const Image& image, std::vector<float>& samples) {
  std::sort(samples.begin(), samples.end());
  const std::size_t middle = samples.size() / 2;
  float median = samples[middle];
  if (samples.size() % 2 == 0) {
    median = (samples[middle - 1] + samples[middle]) / 2.0F;
  }

  std::cout << mode << " image=" << image.width << 'x' << image.height
            << " block=" << experiment.block_width << 'x'
            << experiment.block_height << " warmups=" << experiment.warmups
            << " repeats=" << experiment.repeats;
  if (std::string_view(mode) == "shared") {
    std::cout << " rows=" << experiment.rows_per_thread;
  }
  std::cout << " median_ms=" << median << " min_ms=" << samples.front()
            << " max_ms=" << samples.back() << '\n';
}

Image ReadPng(const std::string& path) {
  std::vector<unsigned char> file;
  unsigned status = lodepng::load_file(file, path);
  if (status != 0) {
    throw std::invalid_argument(path + ": " + lodepng_error_text(status));
  }

  Image image;
  lodepng::State state;
  // Сохраняем исходные каналы, чтобы для RGB применить формулу из задания.
  state.decoder.color_convert = 0;
  status =
      lodepng::decode(image.h_pixels, image.width, image.height, state, file);
  if (status != 0) {
    throw std::invalid_argument(path + ": " + lodepng_error_text(status));
  }

  const LodePNGColorMode& color = state.info_png.color;
  if (color.bitdepth != 8 || color.key_defined ||
      (color.colortype != LCT_GREY && color.colortype != LCT_RGB)) {
    throw std::invalid_argument(path + ": expected 8-bit RGB or grayscale PNG");
  }

  image.channels = color.colortype == LCT_RGB ? 3 : 1;
  return image;
}

void ConvertToGrayscale(Image& image) {
  if (image.channels == 1) {
    return;
  }

  const std::size_t n = image.h_pixels.size() / 3;
  std::vector<unsigned char> h_grayscale(n);
  for (std::size_t idx = 0; idx < n; ++idx) {
    const std::size_t rgb_idx = 3 * idx;
    const int red = image.h_pixels[rgb_idx];
    const int green = image.h_pixels[rgb_idx + 1];
    const int blue = image.h_pixels[rgb_idx + 2];

    // Прибавляем 500, чтобы целочисленное деление округляло до ближайшего.
    h_grayscale[idx] = static_cast<unsigned char>(
        (299 * red + 587 * green + 114 * blue + 500) / 1000);
  }

  image.h_pixels = std::move(h_grayscale);
  image.channels = 1;
}

void WritePng(const std::string& path, const Image& image) {
  lodepng::State state;
  // Фиксируем глубину 8 бит даже для изображения, состоящего из нулей.
  state.info_raw.colortype = LCT_GREY;
  state.info_png.color.colortype = LCT_GREY;
  state.encoder.auto_convert = 0;

  std::vector<unsigned char> file;
  unsigned status =
      lodepng::encode(file, image.h_pixels, image.width, image.height, state);
  if (status == 0) {
    status = lodepng::save_file(file, path);
  }
  if (status != 0) {
    throw std::runtime_error(path + ": " + lodepng_error_text(status));
  }
}

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

float ElapsedTime(cudaEvent_t start, cudaEvent_t end) {
  float milliseconds = 0.0F;
  CheckCuda(cudaEventElapsedTime(&milliseconds, start, end),
            "cudaEventElapsedTime");
  return milliseconds;
}
