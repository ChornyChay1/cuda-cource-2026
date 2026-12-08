#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

#include "io/io.h"

namespace lab4 {
namespace {

bool ParseFiniteFloat(const std::string &token, float &value) {
  std::istringstream number(token);
  number.imbue(std::locale::classic());
  return (number >> value) && number.eof() && std::isfinite(value);
}

template <std::size_t Columns, typename ConsumeRow>
void ReadRows(const std::filesystem::path &path, ConsumeRow consume_row) {
  std::ifstream input(path);
  if (!input) {
    throw std::invalid_argument("Cannot open input: " + path.string());
  }

  std::size_t line_number = 0;
  std::string line;
  while (std::getline(input, line)) {
    ++line_number;
    std::istringstream row(line);
    row.imbue(std::locale::classic());
    std::array<float, Columns> values;
    std::string token;
    for (float &value : values) {
      if (!(row >> token) || !ParseFiniteFloat(token, value)) {
        throw std::invalid_argument(
            path.string() + ":" + std::to_string(line_number) + ": expected " +
            std::to_string(Columns) + " finite numbers");
      }
    }
    if (row >> token) {
      throw std::invalid_argument(path.string() + ":" +
                                  std::to_string(line_number) +
                                  ": unexpected extra value");
    }
    consume_row(values);
  }
  if (input.bad() || !input.eof()) {
    throw std::invalid_argument("Cannot read input: " + path.string());
  }
  if (line_number == 0) {
    throw std::invalid_argument("Empty input: " + path.string());
  }
}

}  // namespace

TrainingData ReadTrainingData(const std::filesystem::path &path) {
  TrainingData data;
  ReadRows<2>(path, [&data](const std::array<float, 2> &row) {
    data.inputs.push_back(row[0]);
    data.targets.push_back(row[1]);
  });
  return data;
}

std::vector<float> ReadEvaluationInputs(const std::filesystem::path &path) {
  std::vector<float> inputs;
  ReadRows<1>(path, [&inputs](const std::array<float, 1> &row) {
    inputs.push_back(row[0]);
  });
  return inputs;
}

void WritePredictions(const std::filesystem::path &path,
                      const std::vector<float> &predictions) {
  for (float value : predictions) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Cannot write a non-finite prediction");
    }
  }

  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("Cannot open output: " + path.string());
  }
  output.imbue(std::locale::classic());
  output << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (float value : predictions) {
    output << value << '\n';
  }
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write predictions: " + path.string());
  }
}

}  // namespace lab4
