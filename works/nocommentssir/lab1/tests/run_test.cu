#include <iostream>
#include <limits>
#include <vector>

#include "kernel.cuh"
#include "test.cuh"
#include "timer.cuh"

constexpr int warmup_iters = 5;
constexpr int measure_iters = 5;
constexpr int test_stride = 2;
constexpr float tolerance = 1e-5f;

struct PerformanceStats {
  double h2d = 0.0;
  double d2h = 0.0;
  double kernel = 0.0;
  double kernel_ncl = 0.0;
  double total = 0.0;
  double total_ncl = 0.0;
};

void PrepareReference(float *a, float *b, float *c1, float *c2, float *c3,
                      int n) {
  VecAddCpu(a, b, c1, n);
  SaxpyCpu(a, b, c2, n, 2.5f);
  ReluCpu(a, c3, n);
}

void InitializeOutputs(float *c1, float *c2, float *c3, int n) {
  std::vector<float> initial(n, std::numeric_limits<float>::max());

  size_t bytes = static_cast<size_t>(n) * sizeof(float);

  Check(cudaMemcpy(c1, initial.data(), bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(c2, initial.data(), bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(c3, initial.data(), bytes, cudaMemcpyHostToDevice));
}

void ExecuteCoalesced(float *a, float *b, float *c1, float *c2, float *c3,
                      int n, int blocks, int threads) {
  VecAdd<<<blocks, threads>>>(a, b, c1, n);
  Check(cudaGetLastError());

  SAXPY<<<blocks, threads>>>(a, b, c2, n, 2.5f);
  Check(cudaGetLastError());

  ReLU<<<blocks, threads>>>(a, c3, n);
  Check(cudaGetLastError());

  Check(cudaDeviceSynchronize());
}

void ExecuteNonCoalesced(float *a, float *b, float *c1, float *c2, float *c3,
                         = int threads) {
  VecAddNcl<<<blocks, threads>>>(a, b, c1, n, test_stride);
  Check(cudaGetLastError());

  SaxpyNcl<<<blocks, threads>>>(a, b, c2, n, 2.5f, test_stride);
  Check(cudaGetLastError());

  ReluNcl<<<blocks, threads>>>(a, c3, n, test_stride);
  Check(cudaGetLastError());

  Check(cudaDeviceSynchronize());
}

void CopyResults(float *h_c1, float *h_c2, float *h_c3, float *d_c1,
                 float *d_c2, float *d_c3, size_t bytes) {
  Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));
  Check(cudaMemcpy(h_c2, d_c2, bytes, cudaMemcpyDeviceToHost));
  Check(cudaMemcpy(h_c3, d_c3, bytes, cudaMemcpyDeviceToHost));
}

bool CompareResults(const char *mode, float *h_c1, float *h_c2, float *h_c3,
                    float *cpu_c1, float *cpu_c2, float *cpu_c3, int n,
                    float tol) {
  auto res1 = CompareVectors(h_c1, cpu_c1, n, tol);
  auto res2 = CompareVectors(h_c2, cpu_c2, n, tol);
  auto res3 = CompareVectors(h_c3, cpu_c3, n, tol);

  std::cout << "  [" << mode << "]\n"
            << "  VecAdd: " << res1.message << "\n"
            << "  SAXPY:  " << res2.message << "\n"
            << "  ReLU:   " << res3.message << "\n";

  // CompareVectors must provide a reliable success indicator.
  // Here the message is assumed to contain PASS on success.
  return res1.message.find("PASS") != std::string::npos &&
         res2.message.find("PASS") != std::string::npos &&
         res3.message.find("PASS") != std::string::npos;
}

void FreeCorrectnessMemory(float *h_c1, float *h_c2, float *h_c3, float *cpu_c1,
                           float *cpu_c2, float *cpu_c3, float *d_a, float *d_b,
                           float *d_c1, float *d_c2, float *d_c3) {
  delete[] h_c1;
  delete[] h_c2;
  delete[] h_c3;

  delete[] cpu_c1;
  delete[] cpu_c2;
  delete[] cpu_c3;

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c1);
  cudaFree(d_c2);
  cudaFree(d_c3);
}

bool RunSingleCorrectnessTest(float *h_a, float *h_b, int n, float tol) {
  std::cout << "Size n = " << n << ":\n";

  float *h_c1 = new float[n];
  float *h_c2 = new float[n];
  float *h_c3 = new float[n];

  float *cpu_c1 = new float[n];
  float *cpu_c2 = new float[n];
  float *cpu_c3 = new float[n];

  PrepareReference(h_a, h_b, cpu_c1, cpu_c2, cpu_c3, n);

  float *d_a, *d_b, *d_c1, *d_c2, *d_c3;
  size_t bytes = static_cast<size_t>(n) * sizeof(float);

  Check(cudaMalloc(&d_a, bytes));
  Check(cudaMalloc(&d_b, bytes));
  Check(cudaMalloc(&d_c1, bytes));
  Check(cudaMalloc(&d_c2, bytes));
  Check(cudaMalloc(&d_c3, bytes));

  Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

  constexpr int threads = 256;
  int blocks = (n + threads - 1) / threads;
  int blocks_ncl = (n + test_stride * threads - 1) / (test_stride * threads);

  bool success = true;

  InitializeOutputs(d_c1, d_c2, d_c3, n);
  ExecuteCoalesced(d_a, d_b, d_c1, d_c2, d_c3, n, blocks, threads);
  CopyResults(h_c1, h_c2, h_c3, d_c1, d_c2, d_c3, bytes);

  success &= CompareResults("Coalesced", h_c1, h_c2, h_c3, cpu_c1, cpu_c2,
                            cpu_c3, n, tol);

  InitializeOutputs(d_c1, d_c2, d_c3, n);
  ExecuteNonCoalesced(d_a, d_b, d_c1, d_c2, d_c3, n, blocks_ncl, threads);
  CopyResults(h_c1, h_c2, h_c3, d_c1, d_c2, d_c3, bytes);
  int untouched = 0;

  for (int i = 0; i < n; ++i) {
    if (h_c1[i] == std::numeric_limits<float>::max()) {
      untouched++;
    }
  }

  std::cout << "  Untouched elements: " << untouched << " / " << n << "\n";

  success &= CompareResults("Noncoalesced", h_c1, h_c2, h_c3, cpu_c1, cpu_c2,
                            cpu_c3, n, tol);

  FreeCorrectnessMemory(h_c1, h_c2, h_c3, cpu_c1, cpu_c2, cpu_c3, d_a, d_b,
                        d_c1, d_c2, d_c3);

  return success;
}

bool RunGeneratedTest(int n, float tol, bool mixed = false) {
  float *h_a = mixed ? GenerateMixedSigns(n) : GenerateTestData(n, 42);

  float *h_b = mixed ? GenerateMixedSigns(n) : GenerateTestData(n, 123);

  bool success = RunSingleCorrectnessTest(h_a, h_b, n, tol);

  delete[] h_a;
  delete[] h_b;

  return success;
}

bool RunZeroTest(int n, float tol) {
  float *h_a = new float[n]();
  float *h_b = new float[n]();

  bool success = RunSingleCorrectnessTest(h_a, h_b, n, tol);

  delete[] h_a;
  delete[] h_b;

  return success;
}

bool RunCorrectnessTests() {
  constexpr int sizes[] = {255, 256, 257, 1000, 10000};

  bool success = true;

  std::cout << "=== CORRECTNESS TESTS ===\n\n";
  std::cout << "1) Non-zeros test.\n";

  for (int n : sizes) {
    success &= RunGeneratedTest(n, tolerance);
  }

  std::cout << "\n2) Zeros test.\n";
  success &= RunZeroTest(1000, tolerance);

  std::cout << "\n3) Mixed signs test.\n";
  success &= RunGeneratedTest(1000, tolerance, true);

  std::cout << "\nCorrectness result: " << (success ? "PASS" : "FAIL") << "\n";

  return success;
}

void WarmupKernels(float *a, float *b, float *c1, float *c1_ncl, int n,
                   int blocks, int blocks_ncl, int threads, int stride) {
  for (int i = 0; i < warmup_iters; ++i) {
    VecAdd<<<blocks, threads>>>(a, b, c1, n);
    Check(cudaGetLastError());

    VecAddNcl<<<blocks_ncl, threads>>>(a, b, c1_ncl, n, stride);
    Check(cudaGetLastError());

    Check(cudaDeviceSynchronize());
  }
}

void MeasureIteration(float *h_a, float *h_b, float *h_c1, float *h_c1_ncl,
                      float *d_a, float *d_b, float *d_c1, float *d_c1_ncl,
                      int n, int blocks, int blocks_ncl, int threads,
                      int stride, PerformanceStats &stats) {
  size_t bytes = static_cast<size_t>(n) * sizeof(float);
  Timer timer;

  timer.StartTimer();
  Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());
  stats.h2d += timer.StopTimer();

  timer.StartTimer();
  VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
  Check(cudaGetLastError());
  Check(cudaDeviceSynchronize());
  stats.kernel += timer.StopTimer();

  timer.StartTimer();
  VecAddNcl<<<blocks_ncl, threads>>>(d_a, d_b, d_c1_ncl, n, stride);
  Check(cudaGetLastError());
  Check(cudaDeviceSynchronize());
  stats.kernel_ncl += timer.StopTimer();

  timer.StartTimer();
  Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));
  Check(cudaDeviceSynchronize());
  stats.d2h += timer.StopTimer();

  timer.StartTimer();
  Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
  VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
  Check(cudaGetLastError());
  Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));
  Check(cudaDeviceSynchronize());
  stats.total += timer.StopTimer();

  timer.StartTimer();
  Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
  VecAddNcl<<<blocks_ncl, threads>>>(d_a, d_b, d_c1_ncl, n, stride);
  Check(cudaGetLastError());
  Check(cudaMemcpy(h_c1_ncl, d_c1_ncl, bytes, cudaMemcpyDeviceToHost));
  Check(cudaDeviceSynchronize());
  stats.total_ncl += timer.StopTimer();
}

void PrintPerformanceStats(const PerformanceStats &stats, int threads) {
  const double count = measure_iters;

  std::cout << "  Block size " << threads << ": "
            << "H2D = " << stats.h2d / count << "ms, "
            << "Kernel (cl) = " << stats.kernel / count << "ms, "
            << "Kernel (ncl) = " << stats.kernel_ncl / count << "ms, "
            << "D2H = " << stats.d2h / count << "ms, "
            << "Total(avg cl) = " << stats.total / count << "ms, "
            << "Total(avg ncl) = " << stats.total_ncl / count << "ms\n";
}

void RunBlockPerformanceTest(float *h_a, float *h_b, float *h_c1,
                             float *h_c1_ncl, float *d_a, float *d_b,
                             float *d_c1, float *d_c1_ncl, int n, int threads,
                             int stride) {
  int blocks = (n + threads - 1) / threads;
  int blocks_ncl = (n + stride * threads - 1) / (stride * threads);

  WarmupKernels(d_a, d_b, d_c1, d_c1_ncl, n, blocks, blocks_ncl, threads,
                stride);

  PerformanceStats stats;

  for (int i = 0; i < measure_iters; ++i) {
    MeasureIteration(h_a, h_b, h_c1, h_c1_ncl, d_a, d_b, d_c1, d_c1_ncl, n,
                     blocks, blocks_ncl, threads, stride, stats);
  }

  PrintPerformanceStats(stats, threads);
}

void RunSizePerformanceTest(int n, const int *block_sizes, int block_count,
                            int stride) {
  std::cout << "Size: " << n << "\n";

  float *h_a = GenerateTestData(n, 42);
  float *h_b = GenerateTestData(n, 123);
  float *h_c1 = new float[n]();
  float *h_c1_ncl = new float[n]();

  float *d_a, *d_b, *d_c1, *d_c1_ncl;
  size_t bytes = static_cast<size_t>(n) * sizeof(float);

  Check(cudaMalloc(&d_a, bytes));
  Check(cudaMalloc(&d_b, bytes));
  Check(cudaMalloc(&d_c1, bytes));
  Check(cudaMalloc(&d_c1_ncl, bytes));

  Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

  for (int i = 0; i < block_count; ++i) {
    RunBlockPerformanceTest(h_a, h_b, h_c1, h_c1_ncl, d_a, d_b, d_c1, d_c1_ncl,
                            n, block_sizes[i], stride);
  }

  delete[] h_a;
  delete[] h_b;
  delete[] h_c1;
  delete[] h_c1_ncl;

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c1);
  cudaFree(d_c1_ncl);

  std::cout << "\n";
}

void RunPerformanceTests() {
  constexpr int sizes[] = {1000,    10000,   100000,   500000,
                           1000000, 5000000, 10000000, 20000000};

  constexpr int block_sizes[] = {32, 64, 128, 256, 512, 1024};
  constexpr int stride = 8;

  std::cout << "\n=== PERFORMANCE TESTS ===\n\n";

  for (int n : sizes) {
    RunSizePerformanceTest(
        n, block_sizes, sizeof(block_sizes) / sizeof(block_sizes[0]), stride);
  }
}

int main() {
  if (!RunCorrectnessTests()) {
    std::cerr << "Correctness tests failed\n";
    return 1;
  }

  RunPerformanceTests();

  return 0;
}
