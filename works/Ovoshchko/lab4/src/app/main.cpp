#include <charconv>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "app/application.h"

namespace {

enum class Mode { kTrain, kEval };

struct Options {
  std::filesystem::path input;
  std::filesystem::path output;
  Mode mode = Mode::kEval;
  lab4::TrainingOptions training;
  bool has_training_options = false;
};

Mode ParseMode(std::string_view value) {
  if (value == "train") {
    return Mode::kTrain;
  }
  if (value == "eval") {
    return Mode::kEval;
  }
  throw std::invalid_argument("Unknown mode: " + std::string(value));
}

std::size_t ParsePositive(std::string_view value, std::string_view flag) {
  std::size_t result = 0;
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end || result == 0) {
    throw std::invalid_argument("Expected a positive integer for " +
                                std::string(flag));
  }
  return result;
}

Options ParseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "--timing") {
      options.training.timing = true;
      options.has_training_options = true;
      continue;
    }
    if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
      throw std::invalid_argument("Missing value for " + std::string(flag));
    }

    const char *value = argv[++i];
    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else if (flag == "--mode") {
      options.mode = ParseMode(value);
    } else if (flag == "--epochs") {
      options.training.epochs = ParsePositive(value, flag);
      options.has_training_options = true;
    } else if (flag == "--batch-size") {
      options.training.batch_size = ParsePositive(value, flag);
      options.has_training_options = true;
    } else {
      throw std::invalid_argument("Unknown option: " + std::string(flag));
    }
  }
  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument("--input and --output are required");
  }
  if (options.mode == Mode::kEval && options.has_training_options) {
    throw std::invalid_argument("Training options require --mode train");
  }
  return options;
}

void PrintHelp() {
  std::cout << "Usage: submission --input PATH --output PATH "
               "[--mode train|eval]\n"
               "Train: read one x y pair per line and write a checkpoint.\n"
               "Training options: --epochs N (300), --batch-size N (32).\n"
               "Use --timing to print training time in milliseconds.\n"
               "Eval (default): read one x per line, load model.ckpt next to "
               "the input file, and write one prediction per line.\n";
}

void Run(const Options &options) {
  if (options.mode == Mode::kTrain) {
    lab4::RunTraining(options.input, options.output, options.training);
    return;
  }

  lab4::RunEvaluation(options.input, options.output);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  try {
    Run(ParseOptions(argc, argv));
    return 0;
  } catch (const std::invalid_argument &error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
