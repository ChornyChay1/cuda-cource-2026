#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

#include "io/io.h"
#include "model/mlp.h"

namespace lab4 {
namespace {

constexpr std::streamoff kMaxCheckpointBytes = 1024 * 1024;
constexpr char kCheckpointHeader[] = "lab4-mlp-1";

float ReadValue(std::istream &input, const std::filesystem::path &path) {
  std::string line;
  std::getline(input, line);
  std::istringstream number(line);
  number.imbue(std::locale::classic());
  float value;
  std::string extra;
  if (!(number >> value) || !std::isfinite(value) || number >> extra) {
    throw std::invalid_argument("Invalid checkpoint parameter: " +
                                path.string());
  }
  return value;
}

}  // namespace

ModelParameters ReadCheckpoint(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::invalid_argument("Cannot open checkpoint: " + path.string());
  }

  const std::streamoff size = input.tellg();
  if (size <= 0 || size > kMaxCheckpointBytes) {
    throw std::invalid_argument("Invalid checkpoint size: " + path.string());
  }
  input.seekg(0);
  std::string header;
  if (!std::getline(input, header) || header != kCheckpointHeader) {
    throw std::invalid_argument("Invalid checkpoint header: " + path.string());
  }

  ModelParameters parameters;
  for (auto *values : {&parameters.w1, &parameters.b1, &parameters.w2}) {
    for (float &value : *values) {
      value = ReadValue(input, path);
    }
  }
  parameters.b2 = ReadValue(input, path);
  input >> std::ws;
  if (input.bad() || !input.eof()) {
    throw std::invalid_argument("Invalid checkpoint contents: " +
                                path.string());
  }
  return parameters;
}

void WriteCheckpoint(const std::filesystem::path &path,
                     const ModelParameters &parameters) {
  std::ostringstream content;
  content.imbue(std::locale::classic());
  content << kCheckpointHeader << '\n'
          << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (const auto *values : {&parameters.w1, &parameters.b1, &parameters.w2}) {
    for (float value : *values) {
      if (!std::isfinite(value)) {
        throw std::runtime_error("Cannot save non-finite model parameters");
      }
      content << value << '\n';
    }
  }
  if (!std::isfinite(parameters.b2)) {
    throw std::runtime_error("Cannot save non-finite model parameters");
  }
  content << parameters.b2 << '\n';

  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("Cannot open checkpoint for writing: " +
                             path.string());
  }
  output << content.str();
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write checkpoint: " + path.string());
  }
}

}  // namespace lab4
