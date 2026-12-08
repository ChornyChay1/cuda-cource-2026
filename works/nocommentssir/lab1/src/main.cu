#include <getopt.h>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

#include "kernel.cuh"

enum ExitCode { EXIT_OK = 0, EXIT_RUNTIME_ERR = 1, EXIT_BAD_ARGS = 2 };

struct Config {
  std::string input_path;
  std::string output_path;
  std::string work_mode = "coalesced";
  int stride = 2;
};

bool GetData(const std::string &path, int &n, float &k, float *&h_a,
             float *&h_b) {
  std::ifstream in(path);

  if (!in.is_open()) {
    std::cerr << "Error: cannot open input file '" << path << "'\n";
    return false;
  }

  if (!(in >> n >> k) || n < 0) {
    std::cerr << "Error: invalid input header\n";
    return false;
  }

  if (n == 0) {
    std::cerr << "Error: N must be positive\n";
    return false;
  }

  h_a = new float[n];
  h_b = new float[n];

  for (int i = 0; i < n; ++i) {
    if (!(in >> h_a[i] >> h_b[i])) {
      std::cerr << "Error: incomplete input data\n";
      delete[] h_a;
      delete[] h_b;
      h_a = nullptr;
      h_b = nullptr;
      return false;
    }
  }

  in >> std::ws;

  if (!in.eof()) {
    std::cerr << "Error: unexpected data after input arrays\n";
    delete[] h_a;
    delete[] h_b;
    h_a = nullptr;
    h_b = nullptr;
    return false;
  }

  return true;
}

bool SaveData(const std::string &path, float *h_c1, float *h_c2, float *h_c3,
              int n) {
  std::ofstream out(path);

  if (!out.is_open()) {
    std::cerr << "Error: cannot open output file '" << path << "'\n";
    return false;
  }

  out << std::setprecision(9);

  for (int i = 0; i < n; ++i) {
    out << h_c1[i] << " " << h_c2[i] << " " << h_c3[i] << "\n";

    if (!out.good()) {
      std::cerr << "Error: write failed\n";
      return false;
    }
  }

  out.close();

  if (!out) {
    std::cerr << "Error: failed to close output file\n";
    return false;
  }

  return true;
}

void PrintHelp(const char *program_name) {
  std::cout << "Usage: " << program_name << " [options]\n"
            << "Options:\n"
            << "  --input, -i <file>   Input file path\n"
            << "  --output, -o <file>  Output file path\n"
            << "  --mode, -m <mode>  Work mode: coalesced or noncoalesced "
               "(default: coalesced)\n"
            << "  --stride, -s <N>   Stride value (default: 2)\n"
            << "  --help, -h       Show this help message\n";
}

bool ValidateConfig(const Config &config) {
  if (config.input_path.empty() || config.output_path.empty()) {
    std::cerr << "Error: both --input and --output are required\n";
    return false;
  }

  if (config.work_mode != "coalesced" && config.work_mode != "noncoalesced") {
    std::cerr << "Error: mode must be 'coalesced' or 'noncoalesced'\n";
    return false;
  }

  if (config.stride < 1) {
    std::cerr << "Error: stride must be >= 1\n";
    return false;
  }

  return true;
}

int ParseCommandLine(int argc, char *argv[], Config &config) {
  static const struct option long_options[] = {
      {"input", required_argument, nullptr, 'i'},
      {"output", required_argument, nullptr, 'o'},
      {"mode", required_argument, nullptr, 'm'},
      {"stride", required_argument, nullptr, 's'},
      {"help", no_argument, nullptr, 'h'},
      {nullptr, 0, nullptr, 0}};

  opterr = 0;
  optind = 1;
  int opt;

  while ((opt = getopt_long(argc, argv, "i:o:m:s:h", long_options, nullptr)) !=
         -1) {
    switch (opt) {
      case 'i':
        config.input_path = optarg;
        break;
      case 'o':
        config.output_path = optarg;
        break;
      case 'm':
        config.work_mode = optarg;
        break;
      case 's': {
        try {
          size_t pos = 0;
          int value = std::stoi(optarg, &pos);

          if (pos != std::string(optarg).size() || value < 1) {
            std::cerr << "Error: invalid stride\n";
            return 2;
          }
          config.stride = value;
        } catch (const std::exception &) {
          std::cerr << "Error: invalid stride\n";
          return 2;
        }
        break;
      }
      case 'h':
        PrintHelp(argv[0]);
        return 0;
      default:
        std::cerr << "Error: invalid command-line argument\n";
        return 2;
    }
  }
  if (optind < argc) {
    std::cerr << "Error: unexpected positional argumen!t\n";
    return 2;
  }
  return ValidateConfig(config) ? 1 : 2;
}

void ExecuteKernels(const Config &config, int n, float k, float *d_a,
                    float *d_b, float *d_c1, float *d_c2, float *d_c3,
                    float *h_c1, float *h_c2, float *h_c3) {
  size_t bytes = n * sizeof(float);
  int threads = 256;

  int blocks;

  if (config.work_mode == "coalesced") {
    blocks = (n + threads - 1) / threads;
  } else {
    int total_threads = (n + config.stride - 1) / config.stride;
    blocks = (total_threads + threads - 1) / threads;
  }

  if (config.work_mode == "coalesced") {
    VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));

    SAXPY<<<blocks, threads>>>(d_a, d_b, d_c2, n, k);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_c2, d_c2, bytes, cudaMemcpyDeviceToHost));

    ReLU<<<blocks, threads>>>(d_a, d_c3, n);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_c3, d_c3, bytes, cudaMemcpyDeviceToHost));
  } else {
    VecAddNcl<<<blocks, threads>>>(d_a, d_b, d_c1, n, config.stride);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));

    SaxpyNcl<<<blocks, threads>>>(d_a, d_b, d_c2, n, k, config.stride);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_c2, d_c2, bytes, cudaMemcpyDeviceToHost));

    ReluNcl<<<blocks, threads>>>(d_a, d_c3, n, config.stride);
    Check(cudaGetLastError());
    Check(cudaMemcpy(h_c3, d_c3, bytes, cudaMemcpyDeviceToHost));
  }
  Check(cudaDeviceSynchronize());
}

void CleanupMemory(float *h_a, float *h_b, float *h_c1, float *h_c2,
                   float *h_c3, float *d_a, float *d_b, float *d_c1,
                   float *d_c2, float *d_c3) {
  delete[] h_a;
  delete[] h_b;
  delete[] h_c1;
  delete[] h_c2;
  delete[] h_c3;
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c1);
  cudaFree(d_c2);
  cudaFree(d_c3);
}

int main(int argc, char *argv[]) {
  Config config;
  int parse_result = ParseCommandLine(argc, argv, config);

  if (parse_result == 0) {
    return EXIT_OK;
  }

  if (parse_result == 2) {
    return EXIT_BAD_ARGS;
  }

  int n = 0;
  float k = 0.0f;
  float *h_a = nullptr;
  float *h_b = nullptr;

  if (!GetData(config.input_path, n, k, h_a, h_b)) {
    return EXIT_BAD_ARGS;
  }

  float *h_c1 = new float[n]();
  float *h_c2 = new float[n]();
  float *h_c3 = new float[n]();

  float *d_a, *d_b, *d_c1, *d_c2, *d_c3;
  size_t bytes = n * sizeof(float);

  Check(cudaMalloc(&d_a, bytes));
  Check(cudaMalloc(&d_b, bytes));
  Check(cudaMalloc(&d_c1, bytes));
  Check(cudaMalloc(&d_c2, bytes));
  Check(cudaMalloc(&d_c3, bytes));

  Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

  ExecuteKernels(config, n, k, d_a, d_b, d_c1, d_c2, d_c3, h_c1, h_c2, h_c3);

  bool is_saved = SaveData(config.output_path, h_c1, h_c2, h_c3, n);
  CleanupMemory(h_a, h_b, h_c1, h_c2, h_c3, d_a, d_b, d_c1, d_c2, d_c3);

  return is_saved ? EXIT_OK : EXIT_RUNTIME_ERR;
}