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

  void Record(Model& model, int begin, int count) {
    Predict(model.linear3.output.data, count, predictions.data + begin);
    CheckCuda(cudaMemcpyAsync(losses.data + begin, model.loss.losses.data,
                              count * sizeof(float), cudaMemcpyDeviceToDevice));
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
  cudaEvent_t events[7] = {};
  double times[6] = {};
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

  void Mark(int index) {
    if (active) {
      if (!events[index]) {
        CheckCuda(cudaEventCreate(&events[index]));
      }
      CheckCuda(cudaEventRecord(events[index]));
    }
  }

  void Finish(Clock::time_point start) {
    CheckCuda(cudaEventSynchronize(events[6]));
    if (steps >= 5) {
      step_ms += Milliseconds(start);
      for (int i = 0; i < 6; ++i) {
        float ms = 0;
        CheckCuda(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
        times[i] += ms;
      }
    }
    ++steps;
  }

  void Print() const {
    if (steps <= 5) {
      return;
    }
    const int measured = steps - 5;
    std::cout << "steps=" << measured << " prepare_ms=" << prepare_ms / measured
              << " h2d_ms=" << times[0] / measured
              << " forward_ms=" << times[1] / measured
              << " loss_ms=" << times[2] / measured
              << " backward_ms=" << times[3] / measured
              << " update_ms=" << times[4] / measured
              << " metrics_ms=" << times[5] / measured
              << " step_ms=" << step_ms / measured << '\n';
  }
};

struct Training {
  Batch batch;
  Epoch epoch;
  Profile profile;
  Model model;

  void Init(int capacity, int size, int seed) {
    batch.Init(capacity);
    epoch.Init(size);
    model.Init(capacity, seed);
  }

  Metrics RunEpoch(const Samples& samples, const Options& options, float lr) {
    const bool train = lr > 0;
    profile.active = options.profile && train;
    for (int begin = 0; begin < samples.Size(); begin += options.batch) {
      const auto start = Clock::now();
      const int count = std::min(options.batch, samples.Size() - begin);
      samples.Batch(begin, count, batch.images_host.data(),
                    batch.labels_host.data());
      if (profile.active && profile.steps >= 5) {
        profile.prepare_ms += Milliseconds(start);
      }
      profile.Mark(0);
      batch.Upload(count);
      profile.Mark(1);
      model.Forward(batch.images_device.data, count);
      profile.Mark(2);
      model.loss.Compute(model.linear3.output.data, batch.labels_device.data,
                         count, options.optimization >= 1);
      profile.Mark(3);
      if (train) {
        model.Backward(batch.images_device.data, count,
                       options.optimization == 2);
        profile.Mark(4);
        model.Update(lr);
        profile.Mark(5);
      }
      epoch.Record(model, begin, count);
      if (profile.active) {
        profile.Mark(6);
        profile.Finish(start);
      }
    }
    return epoch.Collect(samples);
  }
};

void MeasureOperations(Training& training, const Samples& samples,
                       const Options& options) {
  const int count = std::min(options.batch, samples.Size());
  const int optimization = options.optimization;
  Batch& batch = training.batch;
  Model& model = training.model;
  samples.Batch(0, count, batch.images_host.data(), batch.labels_host.data());
  batch.Upload(count);
  model.Forward(batch.images_device.data, count);
  model.loss.Compute(model.linear3.output.data, batch.labels_device.data, count,
                     optimization >= 1);
  model.Backward(batch.images_device.data, count, optimization == 2);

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
                       count, optimization >= 1);
  }
  CheckCuda(cudaEventRecord(middle));
  for (int i = 0; i < repeats; ++i) {
    model.norm.ParameterGradients(
        model.norm_grad.data, count, model.gradients.data + model.gamma,
        model.gradients.data + model.beta, optimization == 2);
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
  Training training;
  training.Init(std::min(options.batch, size), size, options.seed);
  const int batches = 1 + (samples.Size() - 1) / options.batch;
  const int epochs = options.epochs ? options.epochs : 1 + 1499 / batches;
  std::mt19937 rng(options.seed);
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
    const Metrics train = training.RunEpoch(samples, options, lr);
    std::cout << "epoch=" << epoch + 1 << " lr=" << lr
              << " train_loss=" << train.loss
              << " train_acc=" << train.accuracy;
    if (validation.Size()) {
      const Metrics val = training.RunEpoch(validation, options, 0);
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
  Training training;
  training.Init(std::min(options.batch, samples.Size()), samples.Size(),
                options.seed);
  training.model.parameters.Upload(weights.data(), weights.size());
  const Metrics metrics = training.RunEpoch(samples, options, 0);
  std::vector<int> mask(samples.Size());
  for (int i = 0; i < samples.Size(); ++i) {
    mask[i] = metrics.predictions[i] != samples.Label(i);
  }
  const auto errors = Compact(mask);
  int next = 0;
  for (int i = 0; i < samples.Size(); ++i) {
    if (mask[i] && (next >= int(errors.size()) || errors[next++] != i)) {
      throw std::runtime_error("Invalid scan result");
    }
  }
  if (next != int(errors.size())) {
    throw std::runtime_error("Invalid error count");
  }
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
  const auto initial = model.Init(count, options.seed);
  Batch batch;
  batch.Init(count);
  samples.Batch(0, count, batch.images_host.data(), batch.labels_host.data());
  batch.Upload(count);
  model.Forward(batch.images_device.data, count);
  model.loss.Compute(model.linear3.output.data, batch.labels_device.data, count,
                     options.optimization >= 1);
  model.Backward(batch.images_device.data, count, options.optimization == 2);
  model.Update(options.lr);
  std::ofstream file(options.output, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  WriteArray(file, initial);
  WriteArray(file, model.conv[4].pooled.Download(count * flattened));
  WriteArray(file, model.norm.output.Download(count * features));
  WriteArray(file, model.linear3.output.Download(count * classes));
  WriteArray(file, model.loss.losses.Download(count));
  WriteArray(file, model.gradients.Download(model.parameter_count));
  WriteArray(file, model.parameters.Download(model.parameter_count));
  file.close();
}

void ReadArray(std::ifstream& input, DeviceBuffer& buffer, int size) {
  std::vector<float> host(size);
  if (!input.read(reinterpret_cast<char*>(host.data()), size * sizeof(float))) {
    throw InputError("Incomplete test array");
  }
  for (float value : host) {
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
  ReadArray(input, labels, count);
  for (float label : labels.Download(count)) {
    if (label < 0 || label >= classes || label != std::floor(label)) {
      throw InputError("Invalid class");
    }
  }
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
  loss.Init(count);
  loss.Compute(logits.data, labels.data, count, options.optimization >= 1);
  std::ofstream file(options.output, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  WriteArray(file, norm.output.Download(size));
  WriteArray(file, dx.Download(size));
  WriteArray(file, dgamma.Download(features));
  WriteArray(file, dbeta.Download(features));
  WriteArray(file, loss.losses.Download(count));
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
