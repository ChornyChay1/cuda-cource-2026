#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "model.h"

namespace {
using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

struct Batch {
  std::vector<float> images_host;
  std::vector<float> labels_host;
  DeviceBuffer images_device;
  DeviceBuffer labels_device;

  void Init(int capacity) {
    images_host.resize(capacity * pixels);
    labels_host.resize(capacity);
    images_device.Allocate(capacity * pixels);
    labels_device.Allocate(capacity);
  }

  void Upload(int count) {
    images_device.Upload(images_host.data(), count * pixels);
    labels_device.Upload(labels_host.data(), count);
  }
};

struct Metrics {
  double loss = 0;
  double accuracy = 0;
  std::vector<int> predictions;
};

struct Epoch {
  DeviceBuffer losses;
  DeviceBuffer predictions;

  void Init(int size) {
    losses.Allocate(size);
    predictions.Allocate(size);
  }

  Metrics Collect(const Samples& samples) {
    const int size = samples.Size();
    const auto losses_host = losses.Download(size);
    const auto predictions_host = predictions.Download(size);
    Metrics result;
    result.predictions.resize(size);
    for (int i = 0; i < size; ++i) {
      result.loss += losses_host[i];
      result.predictions[i] = predictions_host[i];
      result.accuracy += result.predictions[i] == samples.Label(i);
    }
    result.loss /= size;
    result.accuracy /= size;
    if (!std::isfinite(result.loss)) {
      throw std::runtime_error("Non-finite loss");
    }
    return result;
  }
};

// Event boundaries in the default stream. Only --profile waits after each step.
struct Profile {
  enum Stage {
    kBatchReady,
    kUploadDone,
    kForwardDone,
    kLossDone,
    kBackwardDone,
    kUpdateDone,
    kMetricsDone,
    kStageCount,
  };

  cudaEvent_t events[kStageCount] = {};
  double times[kStageCount - 1] = {};
  static constexpr int warmup = 5;
  int steps = 0;
  double prepare_ms = 0;
  double step_ms = 0;
  bool active = false;

  ~Profile() {
    for (auto event : events) {
      if (event) {
        cudaEventDestroy(event);
      }
    }
  }

  Clock::time_point start;

  void Begin() {
    if (active) {
      start = Clock::now();
    }
  }

  void Mark(Stage stage) {
    if (active) {
      if (stage == kBatchReady && steps >= warmup) {
        prepare_ms += Milliseconds(start);
      }
      if (!events[stage]) {
        CheckCuda(cudaEventCreate(&events[stage]));
      }
      CheckCuda(cudaEventRecord(events[stage]));
    }
  }

  void Finish() {
    if (!active) {
      return;
    }
    Mark(kMetricsDone);
    CheckCuda(cudaEventSynchronize(events[kMetricsDone]));
    if (steps >= warmup) {
      step_ms += Milliseconds(start);
      for (int i = 0; i < kMetricsDone; ++i) {
        float ms = 0;
        CheckCuda(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
        times[i] += ms;
      }
    }
    ++steps;
  }

  void Print() const {
    if (steps <= warmup) {
      return;
    }
    const int measured = steps - warmup;
    std::cout << "steps=" << measured << " prepare_ms=" << prepare_ms / measured
              << " h2d_ms=" << times[kBatchReady] / measured
              << " forward_ms=" << times[kUploadDone] / measured
              << " loss_ms=" << times[kForwardDone] / measured
              << " backward_ms=" << times[kLossDone] / measured
              << " update_ms=" << times[kBackwardDone] / measured
              << " metrics_ms=" << times[kUpdateDone] / measured
              << " step_ms=" << step_ms / measured << '\n';
  }
};

struct Runner {
  Batch batch;
  Epoch epoch;
  Profile profile;
  Model model;

  void Init(int capacity, int size) {
    batch.Init(capacity);
    epoch.Init(size);
  }

  Metrics RunEpoch(const Samples& samples, const Options& options, bool train,
                   float lr = 0, std::mt19937* augmentation_rng = nullptr) {
    profile.active = options.profile && train;
    for (int begin = 0; begin < samples.Size(); begin += options.batch) {
      profile.Begin();
      const int count = std::min(options.batch, samples.Size() - begin);
      samples.Batch(begin, count, batch.images_host.data(),
                    batch.labels_host.data(), augmentation_rng);
      profile.Mark(Profile::kBatchReady);
      batch.Upload(count);
      profile.Mark(Profile::kUploadDone);
      model.Forward(batch.images_device.data, count);
      profile.Mark(Profile::kForwardDone);
      model.loss.Compute(model.linear3.output.data, batch.labels_device.data,
                         count, epoch.losses.data + begin, train);
      profile.Mark(Profile::kLossDone);
      if (train) {
        model.Backward(batch.images_device.data, count,
                       options.optimization == 2);
        profile.Mark(Profile::kBackwardDone);
        model.Update(lr);
        profile.Mark(Profile::kUpdateDone);
      }
      Predict(model.linear3.output.data, count, epoch.predictions.data + begin);
      profile.Finish();
    }
    return epoch.Collect(samples);
  }
};

void MeasureOperations(Runner& training, const Samples& samples,
                       const Options& options) {
  const int count = std::min(options.batch, samples.Size());
  const bool combined = options.optimization == 2;
  Batch& batch = training.batch;
  Model& model = training.model;
  samples.Batch(0, count, batch.images_host.data(), batch.labels_host.data());
  batch.Upload(count);
  model.Forward(batch.images_device.data, count);
  model.loss.Compute(model.linear3.output.data, batch.labels_device.data, count,
                     training.epoch.losses.data);
  model.Backward(batch.images_device.data, count, combined);

  cudaEvent_t start;
  cudaEvent_t middle;
  cudaEvent_t stop;
  CheckCuda(cudaEventCreate(&start));
  CheckCuda(cudaEventCreate(&middle));
  CheckCuda(cudaEventCreate(&stop));
  constexpr int repeats = 1000;
  CheckCuda(cudaEventRecord(start));
  for (int i = 0; i < repeats; ++i) {
    model.loss.Compute(model.linear3.output.data, batch.labels_device.data,
                       count, training.epoch.losses.data);
  }
  CheckCuda(cudaEventRecord(middle));
  for (int i = 0; i < repeats; ++i) {
    model.norm.ParameterGradients(model.norm_grad.data, count,
                                  model.gradients.data + model.gamma,
                                  model.gradients.data + model.beta, combined);
  }
  CheckCuda(cudaEventRecord(stop));
  CheckCuda(cudaEventSynchronize(stop));
  float loss_ms = 0;
  float norm_ms = 0;
  CheckCuda(cudaEventElapsedTime(&loss_ms, start, middle));
  CheckCuda(cudaEventElapsedTime(&norm_ms, middle, stop));
  std::cout << "operation_batch=" << count
            << " ce_us=" << loss_ms * 1000 / repeats
            << " norm_grad_us=" << norm_ms * 1000 / repeats << '\n';
  cudaEventDestroy(start);
  cudaEventDestroy(middle);
  cudaEventDestroy(stop);
}

void RunTrain(const Options& options, Samples& samples) {
  Samples validation;
  if (!options.validation.empty()) {
    validation = ReadSamples(options.validation);
  }
  const int size = std::max(samples.Size(), validation.Size());
  Runner training;
  const int capacity = std::min(options.batch, size);
  training.Init(capacity, size);
  training.model.InitForTraining(capacity, options.seed,
                                 options.optimization >= 1, options.fp16);
  const int batches = 1 + (samples.Size() - 1) / options.batch;
  constexpr int min_updates = 1500;
  const int epochs =
      options.epochs ? options.epochs : 1 + (min_updates - 1) / batches;
  std::mt19937 rng(options.seed);
  std::mt19937 augmentation_rng(options.seed);
  const auto start = Clock::now();
  for (int epoch = 0; epoch < epochs; ++epoch) {
    std::shuffle(samples.order.begin(), samples.order.end(), rng);
    float lr = options.lr;
    if (epoch >= 0.6 * epochs) {
      lr *= 0.2f;
    }
    if (epoch >= 0.85 * epochs) {
      lr *= 0.2f;
    }
    const Metrics train =
        training.RunEpoch(samples, options, true, lr,
                          options.augment ? &augmentation_rng : nullptr);
    std::cout << "epoch=" << epoch + 1 << " lr=" << lr
              << " train_loss=" << train.loss
              << " train_acc=" << train.accuracy;
    if (validation.Size()) {
      const Metrics val = training.RunEpoch(validation, options, false);
      std::cout << " val_loss=" << val.loss << " val_acc=" << val.accuracy;
    }
    std::cout << '\n';
  }
  std::cout << "training_ms=" << Milliseconds(start) << '\n';
  Model& model = training.model;
  SaveWeights(options.output, model.parameters.Download(model.parameter_count));
  if (options.profile) {
    training.profile.Print();
    MeasureOperations(training, samples, options);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CheckCuda(cudaMemGetInfo(&free_bytes, &total_bytes));
    std::cout << "device_used_mib=" << (total_bytes - free_bytes) / 1048576.0
              << '\n';
  }
}

void RunEval(const Options& options, const Samples& samples) {
  const auto weights = LoadWeights(options.input);
  const int capacity = std::min(options.batch, samples.Size());
  Runner evaluation;
  evaluation.Init(capacity, samples.Size());
  evaluation.model.Init(capacity, options.fp16);
  evaluation.model.parameters.Upload(weights.data(), weights.size());
  const Metrics metrics = evaluation.RunEpoch(samples, options, false);
  std::vector<int> mask(samples.Size());
  for (int i = 0; i < samples.Size(); ++i) {
    mask[i] = metrics.predictions[i] != samples.Label(i);
  }
  Compact(mask);
  std::cout << "eval_loss=" << metrics.loss << " eval_acc=" << metrics.accuracy
            << '\n';
  WriteIndices(options.output, metrics.predictions);
}

void RunScan(const Options& options) {
  std::ifstream input(options.input);
  std::vector<int> mask;
  std::string token;
  while (input >> token) {
    if (token != "0" && token != "1") {
      throw InputError("Expected 0 or 1");
    }
    mask.push_back(token == "1");
  }
  if (!input.eof()) {
    throw InputError("Cannot read mask");
  }
  WriteIndices(options.output, Compact(mask));
}

void WriteArray(std::ofstream& file, const std::vector<float>& values) {
  file.write(reinterpret_cast<const char*>(values.data()),
             values.size() * sizeof(float));
}

void RunStep(const Options& options, const Samples& samples) {
  const int count = std::min(options.batch, samples.Size());
  Model model;
  const auto initial = model.InitForTraining(
      count, options.seed, options.optimization >= 1, options.fp16);
  DeviceBuffer losses;
  losses.Allocate(count);
  Batch batch;
  batch.Init(count);
  samples.Batch(0, count, batch.images_host.data(), batch.labels_host.data());
  batch.Upload(count);
  model.Forward(batch.images_device.data, count);
  model.loss.Compute(model.linear3.output.data, batch.labels_device.data, count,
                     losses.data);
  model.Backward(batch.images_device.data, count, options.optimization == 2);
  model.Update(options.lr);
  std::ofstream file(options.output, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  WriteArray(file, initial);
  WriteArray(file, model.conv[4].pooled.Download(count * flattened));
  WriteArray(file, model.norm.output.Download(count * features));
  WriteArray(file, model.linear3.output.Download(count * classes));
  WriteArray(file, losses.Download(count));
  WriteArray(file, model.gradients.Download(model.parameter_count));
  WriteArray(file, model.parameters.Download(model.parameter_count));
  file.close();
}

void ReadArray(std::ifstream& input, DeviceBuffer& buffer, int size,
               bool labels = false) {
  std::vector<float> host(size);
  if (!input.read(reinterpret_cast<char*>(host.data()), size * sizeof(float))) {
    throw InputError("Incomplete test array");
  }
  for (float value : host) {
    if (labels &&
        (value < 0 || value >= classes || value != std::floor(value))) {
      throw InputError("Invalid class");
    }
    if (!std::isfinite(value)) {
      throw InputError("Invalid test array");
    }
  }
  buffer.Allocate(size);
  buffer.Upload(host.data(), size);
}

void RunOps(const Options& options) {
  const int count = options.batch;
  const int size = count * features;
  DeviceBuffer x, gamma, beta, grad, logits, labels;
  DeviceBuffer dx, dgamma, dbeta;
  std::ifstream input(options.input, std::ios::binary);
  ReadArray(input, x, size);
  ReadArray(input, gamma, features);
  ReadArray(input, beta, features);
  ReadArray(input, grad, size);
  ReadArray(input, logits, count * classes);
  ReadArray(input, labels, count, true);
  dx.Allocate(size);
  dgamma.Allocate(features);
  dbeta.Allocate(features);
  LayerNorm norm;
  norm.Init(count);
  norm.Forward(x.data, gamma.data, beta.data, count);
  norm.InputGradient(grad.data, gamma.data, count, dx.data);
  norm.ParameterGradients(grad.data, count, dgamma.data, dbeta.data,
                          options.optimization == 2);
  CrossEntropy loss;
  DeviceBuffer losses;
  losses.Allocate(count);
  loss.Init(count, options.optimization >= 1);
  loss.Compute(logits.data, labels.data, count, losses.data);
  std::ofstream file(options.output, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  WriteArray(file, norm.output.Download(size));
  WriteArray(file, dx.Download(size));
  WriteArray(file, dgamma.Download(features));
  WriteArray(file, dbeta.Download(features));
  WriteArray(file, losses.Download(count));
  WriteArray(file, loss.gradient.Download(count * classes));
  file.close();
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      PrintHelp();
      return 0;
    }
    const Options options = ParseOptions(argc, argv);
    if (options.mode == "scan") {
      RunScan(options);
    } else if (options.mode == "ops") {
      RunOps(options);
    } else {
      Samples samples = ReadSamples(options.input);
      if (options.mode == "train") {
        RunTrain(options, samples);
      } else if (options.mode == "step") {
        RunStep(options, samples);
      } else {
        RunEval(options, samples);
      }
    }
    return 0;
  } catch (const InputError& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
