#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LAB4_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#include "model.h"

namespace {

struct InputError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class Mode { kEval, kTrain, kStep, kReduce };

constexpr int max_batch_size = std::numeric_limits<int>::max() / hidden_size;

struct Options {
  std::string input;
  std::string output;
  std::string validation;
  Mode mode = Mode::kEval;
  int epochs = 600;
  int batch = 32;
  int seed = 42;
  float lr = 0.1f;
  bool copy_each_loss = false;
  bool profile = false;
};

struct Samples {
  std::vector<float> x;
  std::vector<float> y;
};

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

void PrintHelp() {
  std::cout
      << "Usage: submission --input FILE --output FILE [--mode eval|train]\n"
         "  train reads x y per line and saves one checkpoint.\n"
         "  eval reads x per line, loads model.ckpt beside the input, and "
         "writes one prediction per line.\n"
         "  --epochs N (600), --batch N (32), --lr RATE (0.1), --seed N (42)\n"
         "  --val FILE: optional x y pairs for validation during training.\n"
         "  --loss-copy epoch|batch: when to read training loss (epoch).\n"
         "  --profile 0|1: mark training stages in a profiler (0).\n"
         "  --mode step: one training batch, writing an inspectable trace.\n"
         "  --mode reduce: read one number per line and write their GPU sum.\n";
}

Mode ParseMode(const std::string& value) {
  if (value == "eval") {
    return Mode::kEval;
  }
  if (value == "train") {
    return Mode::kTrain;
  }
  if (value == "step") {
    return Mode::kStep;
  }
  if (value == "reduce") {
    return Mode::kReduce;
  }
  throw InputError("Unknown mode: " + value);
}

void SetOption(Options& options, const std::string& flag,
               const std::string& value) {
  if (flag == "--input") {
    options.input = value;
  } else if (flag == "--output") {
    options.output = value;
  } else if (flag == "--mode") {
    options.mode = ParseMode(value);
  } else if (flag == "--val") {
    options.validation = value;
  } else if (flag == "--epochs") {
    options.epochs = ReadInt(value, 1, flag);
  } else if (flag == "--batch") {
    options.batch = ReadInt(value, 1, flag);
  } else if (flag == "--seed") {
    options.seed = ReadInt(value, 0, flag);
  } else if (flag == "--lr") {
    options.lr = ReadRate(value);
  } else if (flag == "--loss-copy" && (value == "epoch" || value == "batch")) {
    options.copy_each_loss = value == "batch";
  } else if (flag == "--profile" && (value == "0" || value == "1")) {
    options.profile = value == "1";
  } else {
    throw InputError("Unsupported option or value: " + flag);
  }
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
  if (options.batch > max_batch_size) {
    throw InputError("Batch is too large");
  }
  return options;
}

Samples ReadSamples(const std::string& path, bool has_targets) {
  std::ifstream file(path);
  if (!file) {
    throw InputError("Cannot open " + path);
  }
  Samples samples;
  std::string line;
  int line_number = 0;
  while (std::getline(file, line)) {
    if (line_number == std::numeric_limits<int>::max()) {
      throw InputError("Too many input rows: " + path);
    }
    ++line_number;
    std::istringstream row(line);
    float x = 0;
    float y = 0;
    std::string extra;
    if (!(row >> x) || !std::isfinite(x) ||
        (has_targets && (!(row >> y) || !std::isfinite(y))) || (row >> extra)) {
      throw InputError(path + ": invalid line " + std::to_string(line_number));
    }
    samples.x.push_back(x);
    if (has_targets) {
      samples.y.push_back(y);
    }
  }
  if (!file.eof() || samples.x.empty()) {
    throw InputError("Cannot read samples from " + path);
  }
  return samples;
}

std::string CheckpointPath(const std::string& input) {
  const std::size_t slash = input.find_last_of("/\\");
  return slash == std::string::npos ? "model.ckpt"
                                    : input.substr(0, slash + 1) + "model.ckpt";
}

std::vector<float> ReadCheckpoint(const std::string& path) {
  std::ifstream file(path);
  std::vector<float> weights(parameter_count);
  for (float& value : weights) {
    if (!(file >> value) || !std::isfinite(value)) {
      throw InputError("Invalid checkpoint: " + path);
    }
  }
  std::string extra;
  if (file >> extra) {
    throw InputError("Unexpected data in checkpoint: " + path);
  }
  return weights;
}

void CheckOutput(const std::ofstream& file, const std::string& path) {
  if (!file) {
    throw std::runtime_error("Cannot write " + path);
  }
}

void WriteValues(const std::string& path, const std::vector<float>& values) {
  std::ofstream file(path);
  CheckOutput(file, path);
  file << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (float value : values) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Output contains a non-finite number");
    }
    file << value << '\n';
  }
  file.close();
  CheckOutput(file, path);
}

std::vector<float> InitWeights(int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> initial(-1.0f, 1.0f);
  std::vector<float> weights(parameter_count, 0.0f);
  for (int i = 0; i < hidden_size; ++i) {
    weights[w1 + i] = initial(rng);
    weights[w2 + i] = 0.5f * initial(rng);
  }
  return weights;
}

void ScaleInput(std::vector<float>& x) {
  for (float& value : x) {
    value /= pi;
  }
}

Samples ShuffleOnce(const Samples& samples, int seed) {
  std::vector<int> order(samples.x.size());
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(order.begin(), order.end(), rng);
  Samples result;
  result.x.reserve(order.size());
  result.y.reserve(order.size());
  for (int i : order) {
    result.x.push_back(samples.x[i]);
    result.y.push_back(samples.y[i]);
  }
  return result;
}

struct GpuData {
  void Upload(const Samples& samples);

  DeviceBuffer x;
  DeviceBuffer y;
  int count = 0;
};

void GpuData::Upload(const Samples& samples) {
  count = samples.x.size();
  x.Allocate(count);
  x.Upload(samples.x.data(), count);
  if (!samples.y.empty()) {
    y.Allocate(count);
    y.Upload(samples.y.data(), count);
  }
}

std::vector<float> Predict(Model& model, const GpuData& data, int batch) {
  std::vector<float> values(data.count);
  for (int begin = 0; begin < data.count;) {
    const int count = std::min(batch, data.count - begin);
    model.Forward(data.x.data + begin, count);
    model.prediction.Download(values.data() + begin, count);
    begin += count;
  }
  return values;
}

double Mse(const std::vector<float>& predictions,
           const std::vector<float>& targets) {
  double sum = 0;
  for (std::size_t i = 0; i < targets.size(); ++i) {
    const double target = targets[i];
    const double error = predictions[i] - target;
    sum += error * error;
  }
  return sum / targets.size();
}

// NVTX annotates host calls so Nsight Systems can group their GPU work.
struct ProfileRange {
  ProfileRange(bool enabled, const char* label) : active(enabled) {
#ifdef LAB4_NVTX
    if (active) {
      nvtxRangePushA(label);
    }
#else
    (void)label;
#endif
  }

  ~ProfileRange() {
#ifdef LAB4_NVTX
    if (active) {
      nvtxRangePop();
    }
#endif
  }

  bool active;
};

void TrainBatch(Model& model, const float* x, const float* y, int count,
                const Options& options, float* loss) {
  {
    const ProfileRange range(options.profile, "Forward");
    model.Forward(x, count);
  }
  {
    const ProfileRange range(options.profile, "MSE Map and Reduce");
    model.Loss(y, count, loss);
  }
  {
    const ProfileRange range(options.profile, "Backward");
    model.Backward(x, count);
  }
  {
    const ProfileRange range(options.profile, "SGD");
    model.Update(options.lr);
  }
}

int BatchCount(int size, int batch) { return 1 + (size - 1) / batch; }

double TrainEpoch(Model& model, const GpuData& data, const Options& options,
                  DeviceBuffer& losses, std::vector<float>& host_losses) {
  const int batches = host_losses.size();
  for (int i = 0; i < batches; ++i) {
    const int begin = i * options.batch;
    const int count = std::min(options.batch, data.count - begin);
    float* loss = losses.data + i;
    TrainBatch(model, data.x.data + begin, data.y.data + begin, count, options,
               loss);
    if (options.copy_each_loss) {
      const ProfileRange range(options.profile, "Loss D2H");
      CheckCuda(cudaMemcpy(&host_losses[i], loss, sizeof(float),
                           cudaMemcpyDeviceToHost));
    }
  }
  // Copying once per epoch removes the host wait between consecutive batches.
  if (!options.copy_each_loss) {
    const ProfileRange range(options.profile, "Loss D2H");
    losses.Download(host_losses.data(), batches);
  }
  double sum = 0;
  for (int i = 0; i < batches; ++i) {
    const int count = std::min(options.batch, data.count - i * options.batch);
    const double batch_mse = host_losses[i];
    sum += batch_mse * count;
  }
  return sum / data.count;
}

void LogEpoch(int epoch, double batch_mse, Model& model, const GpuData& val,
              const Samples& validation, int batch) {
  std::cout << "epoch=" << epoch << " batch_mse=" << batch_mse;
  if (val.count > 0) {
    std::cout << " val_mse=" << Mse(Predict(model, val, batch), validation.y);
  }
  std::cout << '\n';
}

void Fit(Model& model, const Options& options, const GpuData& train,
         const GpuData& val, const Samples& validation) {
  const int batches = BatchCount(train.count, options.batch);
  const int log_every = std::max(1, options.epochs / 10);
  DeviceBuffer losses;
  losses.Allocate(batches);
  std::vector<float> host_losses(batches);
  double steady_ms = 0;
  for (int epoch = 0; epoch < options.epochs; ++epoch) {
    const auto start = std::chrono::steady_clock::now();
    const double loss = TrainEpoch(model, train, options, losses, host_losses);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    if (epoch > 0) {
      steady_ms += std::chrono::duration<double, std::milli>(elapsed).count();
    }
    if (!std::isfinite(loss)) {
      throw std::runtime_error("Training diverged");
    }
    if (epoch == 0 || (epoch + 1) % log_every == 0 ||
        epoch + 1 == options.epochs) {
      LogEpoch(epoch + 1, loss, model, val, validation, options.batch);
    }
  }
  const long long updates = 1LL * batches * options.epochs;
  std::cout << "updates=" << updates << " steady_updates=" << updates - batches
            << " steady_ms=" << steady_ms << '\n';
}

void RunTrain(const Options& options) {
  Samples train = ShuffleOnce(ReadSamples(options.input, true), options.seed);
  ScaleInput(train.x);
  GpuData gpu_train;
  gpu_train.Upload(train);
  Samples validation;
  GpuData gpu_validation;
  if (!options.validation.empty()) {
    validation = ReadSamples(options.validation, true);
    ScaleInput(validation.x);
    gpu_validation.Upload(validation);
  }

  Model model;
  const int largest_set = std::max(gpu_train.count, gpu_validation.count);
  model.Init(std::min(options.batch, largest_set));
  auto weights = InitWeights(options.seed);
  model.parameters.Upload(weights.data(), parameter_count);
  Fit(model, options, gpu_train, gpu_validation, validation);
  std::cout << "train_mse="
            << Mse(Predict(model, gpu_train, options.batch), train.y) << '\n';
  model.parameters.Download(weights.data(), parameter_count);
  WriteValues(options.output, weights);
}

void RunEval(const Options& options) {
  Samples test = ReadSamples(options.input, false);
  const auto weights = ReadCheckpoint(CheckpointPath(options.input));
  ScaleInput(test.x);
  GpuData gpu_test;
  gpu_test.Upload(test);
  Model model;
  model.Init(std::min(options.batch, gpu_test.count));
  model.parameters.Upload(weights.data(), parameter_count);
  WriteValues(options.output, Predict(model, gpu_test, options.batch));
}

void WriteTraceRow(std::ofstream& file, const std::vector<float>& values) {
  for (float value : values) {
    file << value << ' ';
  }
  file << '\n';
}

void RunStep(const Options& options) {
  Samples samples = ReadSamples(options.input, true);
  if (samples.x.size() > max_batch_size) {
    throw InputError("Step input too large");
  }
  ScaleInput(samples.x);
  GpuData data;
  data.Upload(samples);
  Model model;
  model.Init(data.count);
  const auto initial = InitWeights(options.seed);
  model.parameters.Upload(initial.data(), parameter_count);
  DeviceBuffer loss;
  loss.Allocate(1);
  TrainBatch(model, data.x.data, data.y.data, data.count, options, loss.data);
  std::vector<float> predictions(data.count), gradients(parameter_count);
  std::vector<float> updated(parameter_count), host_loss(1);
  model.prediction.Download(predictions.data(), data.count);
  loss.Download(host_loss.data(), 1);
  model.gradients.Download(gradients.data(), parameter_count);
  model.parameters.Download(updated.data(), parameter_count);
  std::ofstream file(options.output);
  CheckOutput(file, options.output);
  file << std::setprecision(std::numeric_limits<float>::max_digits10);
  WriteTraceRow(file, initial);
  WriteTraceRow(file, predictions);
  WriteTraceRow(file, host_loss);
  WriteTraceRow(file, gradients);
  WriteTraceRow(file, updated);
  file.close();
  CheckOutput(file, options.output);
}

void RunReduce(const Options& options) {
  const auto input = ReadSamples(options.input, false).x;
  const int count = input.size();
  DeviceBuffer values, sum;
  values.Allocate(count);
  values.Upload(input.data(), count);
  sum.Allocate(1);
  GpuReduce reduce;
  reduce.Init(count);
  reduce.Sum(values.data, count, sum.data);
  std::vector<float> result(1);
  sum.Download(result.data(), 1);
  WriteValues(options.output, result);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      PrintHelp();
      return 0;
    }
    const Options options = ParseOptions(argc, argv);
    if (options.mode == Mode::kTrain) {
      RunTrain(options);
    } else if (options.mode == Mode::kStep) {
      RunStep(options);
    } else if (options.mode == Mode::kReduce) {
      RunReduce(options);
    } else {
      RunEval(options);
    }
  } catch (const InputError& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
