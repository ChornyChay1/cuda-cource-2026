#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

void cudaCheck(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << cudaGetErrorString(status) << '\n';
    std::exit(1);
  }
}

void blasCheck(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "cuBLAS error: " << static_cast<int>(status) << '\n';
    std::exit(1);
  }
}

struct Options {
  std::string input, output, mode = "tiled";
  int tile = 16, repeat = 30, bankIterations = 4096;
  bool bankTest = false, help = false;
};

int number(const char *text) {
  try {
    std::size_t used = 0;
    int value = std::stoi(text, &used);
    if (text[used] != '\0') {
      throw std::invalid_argument("number");
    }
    return value;
  } catch (...) {
    std::cerr << "Invalid number: " << text << '\n';
    std::exit(2);
  }
}

Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help") {
      o.help = true;
    } else if (arg == "--bank-test") {
      o.bankTest = true;
    } else if (arg == "--input" || arg == "--output" || arg == "--mode" ||
               arg == "--tile" || arg == "--repeat" ||
               arg == "--bank-iterations") {
      if (++i == argc) {
        std::cerr << "Missing value for " << arg << '\n';
        std::exit(2);
      }
      if (arg == "--input") {
        o.input = argv[i];
      } else if (arg == "--output") {
        o.output = argv[i];
      } else if (arg == "--mode") {
        o.mode = argv[i];
      } else if (arg == "--tile") {
        o.tile = number(argv[i]);
      } else if (arg == "--repeat") {
        o.repeat = number(argv[i]);
      } else {
        o.bankIterations = number(argv[i]);
      }
    } else {
      std::cerr << "Unknown argument: " << arg << '\n';
      std::exit(2);
    }
  }
  return o;
}

void help() {
  std::cout
      << "Usage: submission --input FILE --output FILE [--mode naive|tiled] "
         "[--tile 8|16|32] [--repeat N]\n"
      << "       submission --bank-test [--repeat N] [--bank-iterations N]\n"
      << "Input: M K N, then row-major FP32 matrices A and B.\n"
      << "Output: M N, then row-major matrix C.\n"
      << "Warmup: exactly 1 launch; timed launches: 30 by default.\n";
}

void readInput(const std::string &path, int &m, int &k, int &n,
               std::vector<float> &a, std::vector<float> &b) {
  std::ifstream file(path);
  if (!(file >> m >> k >> n) || m <= 0 || k <= 0 || n <= 0) {
    std::cerr << "Input must start with positive M K N.\n";
    std::exit(2);
  }
  const std::size_t as = static_cast<std::size_t>(m) * k;
  const std::size_t bs = static_cast<std::size_t>(k) * n;
  const std::size_t cs = static_cast<std::size_t>(m) * n;
  if (as > INT_MAX || bs > INT_MAX || cs > INT_MAX) {
    std::cerr << "Matrix is too large.\n";
    std::exit(2);
  }
  a.resize(as);
  b.resize(bs);
  for (float &x : a) {
    if (!(file >> x) || !std::isfinite(x)) {
      std::cerr << "Invalid value in A.\n";
      std::exit(2);
    }
  }
  for (float &x : b) {
    if (!(file >> x) || !std::isfinite(x)) {
      std::cerr << "Invalid value in B.\n";
      std::exit(2);
    }
  }
}

__global__ void naive(const float *a, const float *b, float *c, int m, int k,
                      int n) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= m * n) {
    return;
  }
  int row = index / n, col = index % n;
  float sum = 0.0f;
  for (int i = 0; i < k; ++i) {
    sum = fmaf(a[row * k + i], b[i * n + col], sum);
  }
  c[index] = sum;
}

template <int T>
__global__ void tiled(const float *a, const float *b, float *c, int m, int k,
                      int n) {
  // B is stored transposed in shared memory. The extra column (T + 1)
  // avoids shared-memory bank conflicts for the transposed access pattern.
  __shared__ float as[T][T];
  __shared__ float bs[T][T + 1];

  int row = blockIdx.y * T + threadIdx.y;
  int col = blockIdx.x * T + threadIdx.x;
  float sum = 0.0f;

  for (int base = 0; base < k; base += T) {
    int a_col = base + threadIdx.x;
    int b_row = base + threadIdx.y;

    // Threads with adjacent threadIdx.x read adjacent columns of each B row.
    // Store the tile transposed: [column][k].
    as[threadIdx.y][threadIdx.x] =
        (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
    bs[threadIdx.x][threadIdx.y] =
        (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;

    __syncthreads();

    for (int i = 0; i < T; ++i) {
      sum = fmaf(as[threadIdx.y][i], bs[threadIdx.x][i], sum);
    }

    __syncthreads();
  }

  if (row < m && col < n) {
    c[row * n + col] = sum;
  }
}

void launchTiled(const float *a, const float *b, float *c, int m, int k, int n,
                 int tile) {
  dim3 block(tile, tile);
  dim3 grid((n - 1) / tile + 1, (m - 1) / tile + 1);

  if (tile == 8) {
    tiled<8><<<grid, block>>>(a, b, c, m, k, n);
  } else if (tile == 16) {
    tiled<16><<<grid, block>>>(a, b, c, m, k, n);
  } else {
    tiled<32><<<grid, block>>>(a, b, c, m, k, n);
  }

  cudaCheck(cudaGetLastError());
}

__global__ void bankKernel(float *out, int stride, int iterations) {
  extern __shared__ float shared[];
  int lane = threadIdx.x;
  volatile float *values = shared;
  values[lane * stride] = static_cast<float>(lane + 1);
  __syncthreads();
  float sum = 0.0f;
  for (int i = 0; i < iterations; ++i) {
    sum += values[lane * stride];
  }
  out[lane] = sum;
}

double median(std::vector<float> &times) {
  std::sort(times.begin(), times.end());
  std::size_t mid = times.size() / 2;
  return times.size() % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2.0;
}

template <class F>
double measure(F launch, int repeat) {
  launch();
  cudaCheck(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  cudaCheck(cudaEventCreate(&start));
  cudaCheck(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int i = 0; i < repeat; ++i) {
    cudaCheck(cudaEventRecord(start));
    launch();
    cudaCheck(cudaEventRecord(stop));
    cudaCheck(cudaEventSynchronize(stop));
    float ms;
    cudaCheck(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  cudaCheck(cudaEventDestroy(start));
  cudaCheck(cudaEventDestroy(stop));
  return median(times);
}

void runBankTest(const Options &o) {
  float *out;
  cudaCheck(cudaMalloc(&out, 32 * sizeof(float)));
  double conflict = measure(
      [&] {
        bankKernel<<<1, 32, 32 * 32 * sizeof(float)>>>(out, 32,
                                                       o.bankIterations);
        cudaCheck(cudaGetLastError());
      },
      o.repeat);
  double padded = measure(
      [&] {
        bankKernel<<<1, 32, 32 * 33 * sizeof(float)>>>(out, 33,
                                                       o.bankIterations);
        cudaCheck(cudaGetLastError());
      },
      o.repeat);
  std::cout << "Bank conflict test, iterations/thread: " << o.bankIterations
            << '\n'
            << "Stride 32: " << conflict << " ms\n"
            << "Stride 33: " << padded << " ms\n";
  cudaCheck(cudaFree(out));
}

int main(int argc, char **argv) {
  Options o = parse(argc, argv);
  if (o.help) {
    help();
    return 0;
  }
  if (o.repeat < 1 || o.bankIterations < 1 ||
      (o.tile != 8 && o.tile != 16 && o.tile != 32)) {
    std::cerr << "repeat and bank-iterations must be positive; tile must be "
                 "8, 16 or 32.\n";
    return 2;
  }
  if (o.bankTest) {
    runBankTest(o);
    return 0;
  }
  if (o.input.empty() || o.output.empty() ||
      (o.mode != "naive" && o.mode != "tiled")) {
    std::cerr << "Use --input, --output and --mode naive|tiled.\n";
    return 2;
  }

  int m, k, n;
  std::vector<float> a, b;
  readInput(o.input, m, k, n, a, b);
  std::size_t count = static_cast<std::size_t>(m) * n;

  float *da, *db, *dn, *dt, *dc;
  double *da64, *db64, *daa64, *dab64, *reference, *sumAbs;
  cudaCheck(cudaMalloc(&da, a.size() * sizeof(float)));
  cudaCheck(cudaMalloc(&db, b.size() * sizeof(float)));
  cudaCheck(cudaMalloc(&dn, count * sizeof(float)));
  cudaCheck(cudaMalloc(&dt, count * sizeof(float)));
  cudaCheck(cudaMalloc(&dc, count * sizeof(float)));

  std::vector<double> a64(a.begin(), a.end()), b64(b.begin(), b.end());
  std::vector<double> aa64(a.size()), ab64(b.size());
  std::transform(a64.begin(), a64.end(), aa64.begin(),
                 [](double x) { return std::abs(x); });
  std::transform(b64.begin(), b64.end(), ab64.begin(),
                 [](double x) { return std::abs(x); });
  cudaCheck(cudaMalloc(&da64, a64.size() * sizeof(double)));
  cudaCheck(cudaMalloc(&db64, b64.size() * sizeof(double)));
  cudaCheck(cudaMalloc(&daa64, aa64.size() * sizeof(double)));
  cudaCheck(cudaMalloc(&dab64, ab64.size() * sizeof(double)));
  cudaCheck(cudaMalloc(&reference, count * sizeof(double)));
  cudaCheck(cudaMalloc(&sumAbs, count * sizeof(double)));

  cudaEvent_t transferStart, transferStop;
  cudaCheck(cudaEventCreate(&transferStart));
  cudaCheck(cudaEventCreate(&transferStop));
  cudaCheck(cudaEventRecord(transferStart));
  cudaCheck(cudaMemcpy(da, a.data(), a.size() * sizeof(float),
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(db, b.data(), b.size() * sizeof(float),
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaEventRecord(transferStop));
  cudaCheck(cudaEventSynchronize(transferStop));
  float h2d;
  cudaCheck(cudaEventElapsedTime(&h2d, transferStart, transferStop));

  cudaCheck(cudaMemcpy(da64, a64.data(), a64.size() * sizeof(double),
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(db64, b64.data(), b64.size() * sizeof(double),
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(daa64, aa64.data(), aa64.size() * sizeof(double),
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(dab64, ab64.data(), ab64.size() * sizeof(double),
                       cudaMemcpyHostToDevice));

  cublasHandle_t handle;
  blasCheck(cublasCreate(&handle));
  blasCheck(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
  const double oneD = 1.0, zeroD = 0.0;
  blasCheck(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &oneD, db64,
                        n, da64, k, &zeroD, reference, n));
  blasCheck(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &oneD, dab64,
                        n, daa64, k, &zeroD, sumAbs, n));

  int naiveBlocks = static_cast<int>((count + 255) / 256);
  double naiveMs = measure(
      [&] {
        naive<<<naiveBlocks, 256>>>(da, db, dn, m, k, n);
        cudaCheck(cudaGetLastError());
      },
      o.repeat);

  double tiledMs =
      measure([&] { launchTiled(da, db, dt, m, k, n, o.tile); }, o.repeat);

  const float oneF = 1.0f, zeroF = 0.0f;
  double cublasMs = measure(
      [&] {
        blasCheck(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &oneF,
                              db, n, da, k, &zeroF, dc, n));
      },
      o.repeat);

  std::vector<double> ref(count), scale(count);
  std::vector<float> naiveResult(count), tiledResult(count), blasResult(count);
  cudaCheck(cudaMemcpy(ref.data(), reference, count * sizeof(double),
                       cudaMemcpyDeviceToHost));
  cudaCheck(cudaMemcpy(scale.data(), sumAbs, count * sizeof(double),
                       cudaMemcpyDeviceToHost));
  cudaCheck(cudaMemcpy(naiveResult.data(), dn, count * sizeof(float),
                       cudaMemcpyDeviceToHost));
  cudaCheck(cudaMemcpy(tiledResult.data(), dt, count * sizeof(float),
                       cudaMemcpyDeviceToHost));
  cudaCheck(cudaMemcpy(blasResult.data(), dc, count * sizeof(float),
                       cudaMemcpyDeviceToHost));

  double q = 2.0 * k * std::ldexp(1.0, -24);
  double gamma =
      q < 1.0 ? q / (1.0 - q) : std::numeric_limits<double>::infinity();
  double errors[3] = {0.0, 0.0, 0.0};
  const std::vector<float> *results[] = {&naiveResult, &tiledResult,
                                         &blasResult};
  for (std::size_t i = 0; i < count; ++i) {
    double tolerance =
        gamma * scale[i] + 8.0 * std::numeric_limits<double>::epsilon() *
                               std::max({1.0, std::abs(ref[i]), scale[i]});
    for (int v = 0; v < 3; ++v) {
      double error = std::abs(static_cast<double>((*results[v])[i]) - ref[i]);
      if (!std::isfinite((*results[v])[i]) || error > tolerance) {
        std::cerr << "Validation failed at element " << i << '\n';
        return 1;
      }
      errors[v] = std::max(errors[v], error);
    }
  }

  float *selected = o.mode == "naive" ? dn : dt;
  std::vector<float> output(count);
  cudaCheck(cudaEventRecord(transferStart));
  cudaCheck(cudaMemcpy(output.data(), selected, count * sizeof(float),
                       cudaMemcpyDeviceToHost));
  cudaCheck(cudaEventRecord(transferStop));
  cudaCheck(cudaEventSynchronize(transferStop));
  float d2h;
  cudaCheck(cudaEventElapsedTime(&d2h, transferStart, transferStop));

  std::ofstream file(o.output);
  if (!file) {
    std::cerr << "Cannot open output file.\n";
    return 1;
  }
  file << m << ' ' << n << '\n' << std::setprecision(9);
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      if (col) {
        file << ' ';
      }
      file << output[static_cast<std::size_t>(row) * n + col];
    }
    file << '\n';
  }
  if (!file) {
    std::cerr << "Cannot write output file.\n";
    return 1;
  }

  double operations = 2.0 * m * k * n;
  auto gflops = [operations](double ms) { return operations / (ms * 1.0e6); };
  std::cout << std::fixed << std::setprecision(4) << "M: " << m << ", K: " << k
            << ", N: " << n << '\n'
            << "Tile: " << o.tile << " x " << o.tile
            << ", warmup: 1, repeat: " << o.repeat << '\n'
            << "Naive: " << naiveMs << " ms, " << gflops(naiveMs)
            << " GFLOP/s\n"
            << "Tiled: " << tiledMs << " ms, " << gflops(tiledMs)
            << " GFLOP/s\n"
            << "cuBLAS SGEMM: " << cublasMs << " ms, " << gflops(cublasMs)
            << " GFLOP/s\n"
            << "H2D (A and B): " << h2d << " ms\n"
            << "D2H (selected C): " << d2h << " ms\n"
            << "Shared memory: "
            << (o.tile * o.tile + o.tile * (o.tile + 1)) * sizeof(float)
            << " bytes/block\n"
            << "Max abs error (naive/tiled/cuBLAS): " << errors[0] << "/"
            << errors[1] << "/" << errors[2] << '\n'
            << "Validation: OK\n";

  blasCheck(cublasDestroy(handle));
  cudaCheck(cudaEventDestroy(transferStart));
  cudaCheck(cudaEventDestroy(transferStop));
  cudaCheck(cudaFree(da));
  cudaCheck(cudaFree(db));
  cudaCheck(cudaFree(dn));
  cudaCheck(cudaFree(dt));
  cudaCheck(cudaFree(dc));
  cudaCheck(cudaFree(da64));
  cudaCheck(cudaFree(db64));
  cudaCheck(cudaFree(daa64));
  cudaCheck(cudaFree(dab64));
  cudaCheck(cudaFree(reference));
  cudaCheck(cudaFree(sumAbs));
  return 0;
}
