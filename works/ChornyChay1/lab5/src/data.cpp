#include "data.h"

#include <sys/stat.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>

namespace {

std::string CheckpointPath(const std::string& input) {
  return input.substr(0, input.rfind('/') + 1) + "model.ckpt";
}

bool SameFile(const std::string& a, const std::string& b) {
  struct stat first;
  struct stat second;
  return a == b ||
         (stat(a.c_str(), &first) == 0 && stat(b.c_str(), &second) == 0 &&
          first.st_dev == second.st_dev && first.st_ino == second.st_ino);
}

void CheckOutput(const Options& options) {
  if (SameFile(options.input, options.output) ||
      (!options.validation.empty() &&
       SameFile(options.validation, options.output)) ||
      (options.mode == "eval" &&
       SameFile(CheckpointPath(options.input), options.output))) {
    throw std::runtime_error("Output would overwrite input or weights");
  }
  struct stat info;
  if (options.mode == "train" && lstat(options.output.c_str(), &info) == 0 &&
      (!S_ISREG(info.st_mode) || info.st_nlink != 1)) {
    throw std::runtime_error("Checkpoint must be a regular file without links");
  }
}

int ReadInt(const std::string& value, int minimum, const std::string& flag) {
  try {
    std::size_t used = 0;
    const int number = std::stoi(value, &used);
    if (used == value.size() && number >= minimum) {
      return number;
    }
  } catch (const std::logic_error&) {
  }
  throw InputError("Invalid value for " + flag);
}

float ReadRate(const std::string& value) {
  try {
    std::size_t used = 0;
    const float number = std::stof(value, &used);
    if (used == value.size() && std::isfinite(number) && number > 0) {
      return number;
    }
  } catch (const std::logic_error&) {
  }
  throw InputError("Invalid value for --lr");
}

void SetOption(Options& options, const std::string& flag,
               const std::string& value) {
  if (flag == "--input") {
    options.input = value;
  } else if (flag == "--output") {
    options.output = value;
  } else if (flag == "--val") {
    options.validation = value;
  } else if (flag == "--mode") {
    options.mode = value;
  } else if (flag == "--batch") {
    options.batch = ReadInt(value, 1, flag);
  } else if (flag == "--epochs") {
    options.epochs = ReadInt(value, 1, flag);
  } else if (flag == "--seed") {
    options.seed = ReadInt(value, 0, flag);
  } else if (flag == "--lr") {
    options.lr = ReadRate(value);
  } else if (flag == "--opt") {
    options.optimization = ReadInt(value, 0, flag);
  } else if (flag == "--augment" && (value == "0" || value == "1")) {
    options.augment = value == "1";
  } else if (flag == "--precision" && (value == "fp32" || value == "fp16")) {
    options.fp16 = value == "fp16";
  } else if (flag == "--profile" && (value == "0" || value == "1")) {
    options.profile = value == "1";
  } else {
    throw InputError("Unsupported option or value: " + flag);
  }
}

std::uint32_t Checksum(const std::vector<float>& weights) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(weights.data());
  std::uint32_t hash = 2166136261u;
  for (std::size_t i = 0; i < weights.size() * sizeof(float); ++i) {
    hash = (hash ^ bytes[i]) * 16777619u;
  }
  return hash;
}

constexpr std::uint32_t magic = 0x354e4e43;
}  // namespace

void PrintHelp() {
  std::cout
      << "Usage: submission --input FILE --output FILE [--mode eval|train]\n"
         "CIFAR-100 binary: coarse, fine, 3072 planar RGB bytes per image.\n"
         "train saves weights. eval (default) loads model.ckpt beside input, "
         "writes one class per line.\n"
         "--batch 32 --lr 0.01 --seed 42 --epochs N (default: at least 1500 "
         "steps in whole epochs)\n"
         "--val FILE optional validation binary. --profile 0|1 (default 0) "
         "times training stages.\n"
         "--opt 0 baseline, 1 fused loss, 2 also combined LayerNorm gradients "
         "(default).\n"
         "--precision fp32|fp16 (default fp32). FP16 for Conv 2-5.\n"
         "--augment 0|1 (default 0). Random flip and crop during training.\n"
         "Diagnostics: --mode scan reads text mask, writes indices. --mode "
         "step writes binary trace\n"
         "for first CIFAR batch. --mode ops reads and writes FP32 test arrays "
         "(see README).\n";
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
  if (options.mode != "train" && options.mode != "eval" &&
      options.mode != "scan" && options.mode != "step" &&
      options.mode != "ops") {
    throw InputError("Unknown mode");
  }
  if (options.batch > 1024 || options.optimization > 2) {
    throw InputError("Invalid batch or optimization level");
  }
  CheckOutput(options);
  return options;
}

int Samples::Size() const { return order.size(); }

int Samples::Label(int index) const {
  return records[order[index] * record_size + 1];
}

namespace {
void AugmentImage(const unsigned char* image, float* output,
                  std::mt19937& rng) {
  std::uniform_int_distribution<int> shift(-4, 4);
  const int shift_x = shift(rng);
  const int shift_y = shift(rng);
  const bool flip = std::bernoulli_distribution(0.5)(rng);

  for (int i = 0; i < pixels; ++i) {
    const int channel = i / 1024;
    const int x = i % 32 + shift_x;
    const int y = i / 32 % 32 + shift_y;
    if (x < 0 || x >= 32 || y < 0 || y >= 32) {
      output[i] = 0;
    } else {
      const int source_x = flip ? 31 - x : x;
      output[i] = image[channel * 1024 + y * 32 + source_x] / 127.5f - 1.0f;
    }
  }
}
}  // namespace

void Samples::Batch(int begin, int count, float* images_host,
                    float* labels_host, std::mt19937* augmentation_rng) const {
  for (int i = 0; i < count; ++i) {
    const int offset = order[begin + i] * record_size;
    labels_host[i] = records[offset + 1];
    const unsigned char* image = records.data() + offset + 2;
    float* output = images_host + i * pixels;
    if (augmentation_rng) {
      AugmentImage(image, output, *augmentation_rng);
    } else {
      for (int j = 0; j < pixels; ++j) {
        output[j] = image[j] / 127.5f - 1.0f;
      }
    }
  }
}

Samples ReadSamples(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const std::streamoff bytes = file.tellg();
  if (bytes <= 0 || bytes % record_size != 0 ||
      bytes > std::numeric_limits<int>::max()) {
    throw InputError("Invalid CIFAR-100 file: " + path);
  }
  Samples samples;
  samples.records.resize(bytes);
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(samples.records.data()), bytes)) {
    throw InputError("Cannot read " + path);
  }
  samples.order.resize(bytes / record_size);
  std::iota(samples.order.begin(), samples.order.end(), 0);
  for (int i = 0; i < samples.Size(); ++i) {
    if (samples.records[i * record_size] >= 20 || samples.Label(i) >= 100) {
      throw InputError("Invalid CIFAR-100 label");
    }
  }
  return samples;
}

std::vector<float> LoadWeights(const std::string& input) {
  std::ifstream file(CheckpointPath(input), std::ios::binary);
  std::uint32_t header[2];
  std::vector<float> weights(checkpoint_floats);
  if (!file.read(reinterpret_cast<char*>(header), sizeof(header)) ||
      header[0] != magic ||
      !file.read(reinterpret_cast<char*>(weights.data()),
                 weights.size() * sizeof(float)) ||
      file.peek() != EOF || header[1] != Checksum(weights)) {
    throw InputError("Invalid or missing model.ckpt");
  }
  for (float value : weights) {
    if (!std::isfinite(value)) {
      throw InputError("Non-finite model parameter");
    }
  }
  return weights;
}

void SaveWeights(const std::string& path, const std::vector<float>& weights) {
  for (float value : weights) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Training produced non-finite parameters");
    }
  }
  const std::uint32_t header[] = {magic, Checksum(weights)};
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(header), sizeof(header));
  file.write(reinterpret_cast<const char*>(weights.data()),
             weights.size() * sizeof(float));
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write " + path);
  }
}

void WriteIndices(const std::string& path, const std::vector<int>& indices) {
  std::ofstream file(path);
  for (int index : indices) {
    file << index << '\n';
  }
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write " + path);
  }
}
