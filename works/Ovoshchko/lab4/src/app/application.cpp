#include "app/application.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "cuda_utils.h"
#include "io/io.h"
#include "kernels/kernels.h"
#include "model/mlp.h"

namespace lab4 {
namespace {

constexpr float kLearningRate = 0.05f;
constexpr std::uint32_t kSeed = 42;

struct TrainingBuffers {
  TrainingBuffers(std::size_t count, std::size_t batch_size)
      : inputs(AllocateDevice(count * sizeof(float))),
        targets(AllocateDevice(count * sizeof(float))),
        squared_errors(AllocateDevice(batch_size * sizeof(float))),
        prediction_gradient(AllocateDevice(batch_size * sizeof(float))),
        batch_losses(
            AllocateDevice((1 + (count - 1) / batch_size) * sizeof(float))) {}

  DeviceBuffer inputs;
  DeviceBuffer targets;
  DeviceBuffer squared_errors;
  DeviceBuffer prediction_gradient;
  DeviceBuffer batch_losses;
};

void UploadEpoch(const TrainingData &data,
                 const std::vector<std::size_t> &order, TrainingData &shuffled,
                 TrainingBuffers &buffers) {
  const std::size_t count = order.size();
  for (std::size_t i = 0; i < count; ++i) {
    shuffled.inputs[i] = data.inputs[order[i]];
    shuffled.targets[i] = data.targets[order[i]];
  }
  CUDA_CHECK(cudaMemcpy(buffers.inputs.get(), shuffled.inputs.data(),
                        count * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(buffers.targets.get(), shuffled.targets.data(),
                        count * sizeof(float), cudaMemcpyHostToDevice));
}

void TrainEpoch(Mlp &model, TrainingBuffers &buffers, std::size_t count,
                std::size_t batch_size) {
  for (std::size_t offset = 0; offset < count; offset += batch_size) {
    const std::size_t current = std::min(batch_size, count - offset);
    const float *predictions =
        model.Forward(buffers.inputs.get() + offset, current);
    ComputeMseTerms(predictions, buffers.targets.get() + offset, current,
                    buffers.squared_errors.get(),
                    buffers.prediction_gradient.get());
    ReduceMse(buffers.squared_errors.get(), current,
              buffers.batch_losses.get() + offset / batch_size);
    model.Backward(buffers.prediction_gradient.get());
    model.Step(kLearningRate);
  }
}

double ReadEpochLoss(const TrainingBuffers &buffers, std::size_t count,
                     std::size_t batch_size) {
  std::vector<float> losses(1 + (count - 1) / batch_size);
  CUDA_CHECK(cudaMemcpy(losses.data(), buffers.batch_losses.get(),
                        losses.size() * sizeof(float), cudaMemcpyDeviceToHost));
  double sum = 0.0;
  for (std::size_t i = 0; i < losses.size(); ++i) {
    const std::size_t current = std::min(batch_size, count - i * batch_size);
    sum += static_cast<double>(losses[i]) * static_cast<double>(current);
  }
  return sum / static_cast<double>(count);
}

}  // namespace

void RunTraining(const std::filesystem::path &input,
                 const std::filesystem::path &checkpoint,
                 const TrainingOptions &options) {
  if (options.epochs == 0 || options.batch_size == 0) {
    throw std::invalid_argument("Epoch count and batch size must be positive");
  }
  const auto data = ReadTrainingData(input);
  const std::size_t count = data.inputs.size();
  const std::size_t batch_size = std::min(options.batch_size, count);
  Mlp model(batch_size, kSeed);
  TrainingBuffers buffers(count, batch_size);
  TrainingData shuffled{std::vector<float>(count), std::vector<float>(count)};
  std::vector<std::size_t> order(count);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::mt19937 random(kSeed);

  using TrainingClock = std::chrono::steady_clock;
  const std::size_t warmup_epochs = options.epochs > 1 ? 1 : 0;
  TrainingClock::time_point training_start;
  for (std::size_t epoch = 0; epoch < options.epochs; ++epoch) {
    if (options.timing && epoch == warmup_epochs) {
      training_start = TrainingClock::now();
    }
    std::shuffle(order.begin(), order.end(), random);
    UploadEpoch(data, order, shuffled, buffers);
    TrainEpoch(model, buffers, count, batch_size);
    if (options.timing && epoch + 1 == options.epochs) {
      CUDA_CHECK(cudaStreamSynchronize(nullptr));
      const auto elapsed = TrainingClock::now() - training_start;
      const auto milliseconds =
          std::chrono::duration<double, std::milli>(elapsed).count();
      std::cout << "training_ms=" << milliseconds
                << " timed_epochs=" << options.epochs - warmup_epochs
                << " batches_per_epoch=" << 1 + (count - 1) / batch_size
                << '\n';
    }
    if (epoch == 0 || epoch + 1 == options.epochs) {
      const double loss = ReadEpochLoss(buffers, count, batch_size);
      std::cout << "epoch=" << epoch + 1 << " batch_mse=" << loss << '\n';
    }
  }

  WriteCheckpoint(checkpoint, model.GetParameters());
}

void RunEvaluation(const std::filesystem::path &input,
                   const std::filesystem::path &output) {
  const auto inputs = ReadEvaluationInputs(input);
  const auto checkpoint = input.parent_path() / "model.ckpt";
  const auto weights = ReadCheckpoint(checkpoint);
  const std::size_t batch_size =
      std::min(TrainingOptions{}.batch_size, inputs.size());
  Mlp model(batch_size);
  model.SetParameters(weights);
  const auto device_inputs = AllocateDevice(inputs.size() * sizeof(float));
  CUDA_CHECK(cudaMemcpy(device_inputs.get(), inputs.data(),
                        inputs.size() * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<float> predictions(inputs.size());
  for (std::size_t offset = 0; offset < inputs.size(); offset += batch_size) {
    const std::size_t current = std::min(batch_size, inputs.size() - offset);
    const float *batch_predictions =
        model.Forward(device_inputs.get() + offset, current);
    CUDA_CHECK(cudaMemcpy(predictions.data() + offset, batch_predictions,
                          current * sizeof(float), cudaMemcpyDeviceToHost));
  }
  WritePredictions(output, predictions);
}

}  // namespace lab4
