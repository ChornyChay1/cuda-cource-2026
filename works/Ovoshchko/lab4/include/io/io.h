#pragma once

#include <filesystem>
#include <vector>

namespace lab4 {

struct ModelParameters;

struct TrainingData {
  std::vector<float> inputs;
  std::vector<float> targets;
};

TrainingData ReadTrainingData(const std::filesystem::path &path);
std::vector<float> ReadEvaluationInputs(const std::filesystem::path &path);
void WritePredictions(const std::filesystem::path &path,
                      const std::vector<float> &predictions);

ModelParameters ReadCheckpoint(const std::filesystem::path &path);
void WriteCheckpoint(const std::filesystem::path &path,
                     const ModelParameters &parameters);

}  // namespace lab4
