#include <array>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "cuda_utils.h"
#include "io/io.h"
#include "kernels/kernels.h"
#include "model/mlp.h"

namespace {

constexpr std::array<float, 5> kInputs{-2.1f, -0.8f, 0.1f, 0.9f, 2.4f};
constexpr std::array<float, 5> kTargets{-0.3f, 0.2f, -0.5f, 0.8f, 0.4f};
constexpr float kLearningRate = 0.05f;
constexpr float kDifferenceStep = 1e-3f;
constexpr std::size_t kBatchBytes = kInputs.size() * sizeof(float);

template <typename Range>
void PrintValues(std::string_view label, const Range &values) {
  std::cout << label;
  for (float value : values) {
    std::cout << ' ' << value;
  }
  std::cout << '\n';
}

void PrintParameters(std::string_view label,
                     const lab4::ModelParameters &values) {
  std::cout << label;
  for (const auto *group : {&values.w1, &values.b1, &values.w2}) {
    for (float value : *group) {
      std::cout << ' ' << value;
    }
  }
  std::cout << ' ' << values.b2 << '\n';
}

float ReadScalar(const float *device) {
  float result;
  CUDA_CHECK(
      cudaMemcpy(&result, device, sizeof(result), cudaMemcpyDeviceToHost));
  return result;
}

struct StepBatch {
  lab4::DeviceBuffer inputs = lab4::AllocateDevice(kBatchBytes);
  lab4::DeviceBuffer targets = lab4::AllocateDevice(kBatchBytes);
  lab4::DeviceBuffer squared_errors = lab4::AllocateDevice(kBatchBytes);
  lab4::DeviceBuffer gradient = lab4::AllocateDevice(kBatchBytes);
  lab4::DeviceBuffer mean = lab4::AllocateDevice(sizeof(float));

  StepBatch() {
    CUDA_CHECK(cudaMemcpy(inputs.get(), kInputs.data(), kBatchBytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(targets.get(), kTargets.data(), kBatchBytes,
                          cudaMemcpyHostToDevice));
  }

  const float *Evaluate(lab4::Mlp &model) const {
    const float *predictions = model.Forward(inputs.get(), kInputs.size());
    lab4::ComputeMseTerms(predictions, targets.get(), kInputs.size(),
                          squared_errors.get(), gradient.get());
    lab4::ReduceMse(squared_errors.get(), kInputs.size(), mean.get());
    return predictions;
  }
};

template <typename SelectParameter>
float FiniteDifference(lab4::Mlp &model, const StepBatch &batch,
                       lab4::ModelParameters initial, SelectParameter select) {
  float &parameter = select(initial);
  const float center = parameter;
  parameter = center + kDifferenceStep;
  model.SetParameters(initial);
  batch.Evaluate(model);
  const float plus = ReadScalar(batch.mean.get());
  parameter = center - kDifferenceStep;
  model.SetParameters(initial);
  batch.Evaluate(model);
  const float minus = ReadScalar(batch.mean.get());
  return (plus - minus) / (2.0f * kDifferenceStep);
}

void RunStep(const char *initial_checkpoint) {
  StepBatch batch;
  lab4::Mlp model(kInputs.size());
  const auto initial = model.GetParameters();
  lab4::WriteCheckpoint(initial_checkpoint, initial);

  const float *device_predictions = batch.Evaluate(model);
  std::array<float, kInputs.size()> predictions;
  CUDA_CHECK(cudaMemcpy(predictions.data(), device_predictions, kBatchBytes,
                        cudaMemcpyDeviceToHost));
  const float loss = ReadScalar(batch.mean.get());
  model.Backward(batch.gradient.get());
  const auto gradients = model.GetGradients();
  model.Step(kLearningRate);

  PrintValues("inputs", kInputs);
  PrintValues("targets", kTargets);
  PrintValues("predictions", predictions);
  PrintValues("loss", std::array{loss});
  PrintValues("learning_rate", std::array{kLearningRate});
  PrintParameters("gradients", gradients);
  PrintParameters("updated", model.GetParameters());
  PrintValues("difference_step", std::array{kDifferenceStep});
  const std::array differences{
      FiniteDifference(model, batch, initial,
                       [](auto &p) -> float & { return p.w1[3]; }),
      FiniteDifference(model, batch, initial,
                       [](auto &p) -> float & { return p.b1[4]; }),
      FiniteDifference(model, batch, initial,
                       [](auto &p) -> float & { return p.w2[5]; }),
      FiniteDifference(model, batch, initial,
                       [](auto &p) -> float & { return p.b2; }),
  };
  PrintValues("finite_differences", differences);
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--init") {
      lab4::Mlp model(1);
      lab4::WriteCheckpoint(argv[2], model.GetParameters());
      return 0;
    }
    if (argc != 2) {
      throw std::invalid_argument(
          "Usage: gradcheck [--init] INITIAL_CHECKPOINT");
    }
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    RunStep(argv[1]);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
