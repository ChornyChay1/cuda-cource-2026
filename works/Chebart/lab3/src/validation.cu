#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../include/sobel_reference.h"
#include "../include/utils.h"

namespace {

constexpr int tolerance = 5;

Image MakePattern(unsigned width, unsigned height) {
  const std::size_t n = static_cast<std::size_t>(width) * height;
  Image image{width, height, 1, std::vector<unsigned char>(n)};
  for (unsigned y = 0; y < height; ++y) {
    for (unsigned x = 0; x < width; ++x) {
      const std::size_t idx = static_cast<std::size_t>(y) * width + x;
      image.h_pixels[idx] = static_cast<unsigned char>((x * 7 + y * 11) % 256);
    }
  }
  return image;
}

void GenerateInputs(const std::filesystem::path& directory, bool benchmark) {
  std::filesystem::create_directories(directory);

  const Image constant{31, 19, 1, std::vector<unsigned char>(31 * 19, 80)};
  Image step{31, 19, 1, std::vector<unsigned char>(31 * 19, 130)};
  for (unsigned y = 0; y < step.height; ++y) {
    std::fill_n(step.h_pixels.begin() + y * step.width, 15, 20);
  }

  const Image example{3, 3, 1, {20, 23, 26, 24, 27, 30, 28, 31, 34}};
  Image small_width{2, 19, 1, std::vector<unsigned char>(2 * 19, 10)};
  for (unsigned y = 0; y < small_width.height; ++y) {
    small_width.h_pixels[2 * y + 1] = 200;
  }
  const Image small_height{
      19,
      1,
      1,
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}};

  WritePng((directory / "constant.png").string(), constant);
  WritePng((directory / "step.png").string(), step);
  WritePng((directory / "example_3x3.png").string(), example);
  WritePng((directory / "small_width.png").string(), small_width);
  WritePng((directory / "small_height.png").string(), small_height);
  WritePng((directory / "partial_blocks.png").string(), MakePattern(641, 479));
  if (benchmark) {
    WritePng((directory / "benchmark_1920x1080.png").string(),
             MakePattern(1920, 1080));
    WritePng((directory / "benchmark_3840x2160.png").string(),
             MakePattern(3840, 2160));
  }
}

bool CompareOutput(const char* mode, const Image& expected,
                   const Image& actual) {
  if (actual.width != expected.width || actual.height != expected.height ||
      actual.channels != 1) {
    throw std::invalid_argument(
        "Output must match input dimensions and be grayscale");
  }

  int max_error = 0;
  std::size_t mismatches = 0;
  std::size_t violations = 0;
  for (unsigned y = 0; y < expected.height; ++y) {
    for (unsigned x = 0; x < expected.width; ++x) {
      const std::size_t idx = static_cast<std::size_t>(y) * expected.width + x;
      const int error = std::abs(actual.h_pixels[idx] - expected.h_pixels[idx]);
      const bool border = x == 0 || y == 0 || x == expected.width - 1 ||
                          y == expected.height - 1;
      max_error = std::max(max_error, error);
      mismatches += error != 0;
      violations += error > (border ? 0 : tolerance);
    }
  }

  std::cout << mode << " compared_pixels=" << expected.h_pixels.size()
            << " tolerance=" << tolerance
            << " border_tolerance=0 max_error=" << max_error
            << " mismatches=" << mismatches << " violations=" << violations
            << " result=" << (violations == 0 ? "PASS" : "FAIL") << '\n';
  return violations == 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view command = argc > 1 ? argv[1] : "";
  const bool generate = command == "--generate";
  const bool benchmark =
      argc == 4 && std::string_view(argv[3]) == "--benchmark";
  if ((generate && argc != 3 && !benchmark) || (!generate && argc != 4)) {
    std::cerr << "check_sobel <input.png> <global.png> <shared.png>\n"
              << "check_sobel --generate <directory> [--benchmark]\n";
    return 2;
  }

  try {
    if (generate) {
      GenerateInputs(argv[2], benchmark);
      return 0;
    }

    Image input = ReadPng(argv[1]);
    std::cout << "size=" << input.width << 'x' << input.height
              << " input_channels=" << input.channels << '\n';
#ifdef SOBEL_USE_NPP
    std::cout << "reference=NPP\n";
#else
    std::cout << "reference=CPU\n";
#endif
    ConvertToGrayscale(input);
    const Image expected = ComputeSobelReference(input);
    const bool global_ok = CompareOutput("global", expected, ReadPng(argv[2]));
    const bool shared_ok = CompareOutput("shared", expected, ReadPng(argv[3]));
    return global_ok && shared_ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
