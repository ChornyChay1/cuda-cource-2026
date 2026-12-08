#include <charconv>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <string>
#include <string_view>

#include "gpu.hpp"

namespace {

constexpr unsigned max_dimension = 1U << 30;
constexpr unsigned long long max_elements = 1ULL << 33;

struct Options {
  std::string input;
  std::string output;
  Mode mode = Mode::tiled;
  unsigned tile = 16;
  unsigned repeat = 0;
};

bool ReadPositive(std::string_view arg, unsigned &value) {
  const auto end = arg.data() + arg.size();
  const auto result = std::from_chars(arg.data(), end, value);
  return result.ec == std::errc{} && result.ptr == end && value > 0;
}

bool ParseMode(std::string_view value, Mode &mode) {
  if (value == "naive") {
    mode = Mode::naive;
  } else if (value == "tiled") {
    mode = Mode::tiled;
  } else if (value == "cublas") {
    mode = Mode::cublas;
  } else {
    return false;
  }
  return true;
}

bool SetOption(std::string_view key, std::string_view value, Options &options) {
  if (key == "--input") {
    options.input = value;
  } else if (key == "--output") {
    options.output = value;
  } else if (key == "--mode") {
    return ParseMode(value, options.mode);
  } else if (key == "--tile-size") {
    return ReadPositive(value, options.tile) && options.tile <= 32;
  } else if (key == "--repeat") {
    return ReadPositive(value, options.repeat);
  } else {
    return false;
  }
  return true;
}

bool ParseOptions(int argc, char **argv, Options &options) {
  if (argc % 2 == 0) {
    return false;
  }
  for (int i = 1; i < argc; i += 2) {
    if (!SetOption(argv[i], argv[i + 1], options)) {
      return false;
    }
  }
  return !options.input.empty() && !options.output.empty();
}

bool ReadFloat(std::istream &file, std::string &token, float &value) {
  if (!(file >> token)) {
    return false;
  }
  char *end = nullptr;
  value = std::strtof(token.c_str(), &end);
  return end == token.c_str() + token.size() && std::isfinite(value);
}

bool ReadDimension(std::istream &file, std::string &token, std::size_t &value) {
  if (!(file >> token)) {
    return false;
  }
  auto digits = std::string_view(token);
  if (digits.front() == '+') {
    digits.remove_prefix(1);
  }
  unsigned long long parsed = 0;
  const auto end = digits.data() + digits.size();
  const auto result = std::from_chars(digits.data(), end, parsed);
  value = static_cast<std::size_t>(parsed);
  return result.ec == std::errc{} && result.ptr == end &&
         value <= max_dimension;
}

bool ReadMatrix(std::istream &file, std::string &token, std::size_t count,
                std::vector<float> &matrix) {
  matrix.reserve(count);
  float value = 0;
  for (std::size_t i = 0; i < count && ReadFloat(file, token, value); ++i) {
    matrix.push_back(value);
  }
  return matrix.size() == count;
}

bool ReadInput(const std::string &path, Input &input) {
  std::ifstream file(path);
  file.imbue(std::locale::classic());
  std::string token;
  if (!ReadDimension(file, token, input.m) ||
      !ReadDimension(file, token, input.k) ||
      !ReadDimension(file, token, input.n)) {
    return false;
  }
  const auto count_a = static_cast<unsigned long long>(input.m) * input.k;
  const auto count_b = static_cast<unsigned long long>(input.k) * input.n;
  if (count_a > max_elements || count_b > max_elements) {
    return false;
  }
  return ReadMatrix(file, token, static_cast<std::size_t>(count_a),
                    input.h_a) &&
         ReadMatrix(file, token, static_cast<std::size_t>(count_b),
                    input.h_b) &&
         !file.bad() && (file >> std::ws).eof();
}

bool WriteOutput(const std::string &path, std::size_t m, std::size_t n,
                 const Output &out) {
  std::ofstream file(path, std::ios::binary);
  file.imbue(std::locale::classic());
  file << m << ' ' << n << '\n';
  file << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (std::size_t row = 0; row < m && file; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      file << out[row * n + col] << (col + 1 < n ? ' ' : '\n');
    }
  }
  file.close();
  return bool(file);
}

int Run(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout
        << "Usage: submission --input PATH --output PATH [--mode MODE] "
           "[--tile-size N] [--repeat N]\n"
           "Modes: tiled (default), naive, cublas. Tile size: 1..32 (default "
           "16).\n"
           "--repeat N: warmup, then N kernel launches timed as a series;\n"
           "  prints average kernel time (transfers and allocation excluded)\n"
           "  and GFLOP/s on stdout.\n"
           "Input: M K N, then A (M*K values) and B (K*N values), row-major.\n"
           "Output: header M N, then M*N values of C = A*B row-major, 9 "
           "digits.\n"
           "M, K, N are non-negative; zero sizes write only the header,\n"
           "except K=0 which writes the zero matrix without launching CUDA.\n";
    return 0;
  }
  try {
    Options options;
    if (!ParseOptions(argc, argv, options)) {
      std::cerr << "Invalid arguments\n";
      return 2;
    }
    Input input;
    if (!ReadInput(options.input, input)) {
      std::cerr << "Invalid input: " << options.input << '\n';
      return 2;
    }
    const auto out = Compute(input, options.mode, options.tile, options.repeat);
    if (!WriteOutput(options.output, input.m, input.n, out)) {
      std::cerr << "Cannot write output: " << options.output << '\n';
      return 1;
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) { return Run(argc, argv); }
