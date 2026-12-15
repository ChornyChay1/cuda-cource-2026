#pragma once

#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int pixels = 3 * 32 * 32;
constexpr int record_size = pixels + 2;
constexpr int checkpoint_floats = 1595556;

struct InputError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Options {
  std::string input;
  std::string output;
  std::string validation;
  std::string mode = "eval";
  int batch = 32;
  int epochs = 0;
  int seed = 42;
  float lr = 0.01f;
  int optimization = 2;
  bool profile = false;
  bool fp16 = false;
  bool augment = false;
};

struct Samples {
  std::vector<unsigned char> records;
  std::vector<int> order;
  int Size() const;
  int Label(int index) const;
  void Batch(int begin, int count, float* images_host, float* labels_host,
             std::mt19937* augmentation_rng = nullptr) const;
};

void PrintHelp();
Options ParseOptions(int argc, char** argv);
Samples ReadSamples(const std::string& path);
std::vector<float> LoadWeights(const std::string& input);
void SaveWeights(const std::string& path, const std::vector<float>& weights);
void WriteIndices(const std::string& path, const std::vector<int>& indices);
