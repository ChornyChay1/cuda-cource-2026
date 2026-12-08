#pragma once

#include <cstddef>
#include <filesystem>

namespace lab4 {

struct TrainingOptions {
  std::size_t epochs = 300;
  std::size_t batch_size = 32;
  bool timing = false;
};

void RunTraining(const std::filesystem::path &input,
                 const std::filesystem::path &checkpoint,
                 const TrainingOptions &options);
void RunEvaluation(const std::filesystem::path &input,
                   const std::filesystem::path &output);

}  // namespace lab4
