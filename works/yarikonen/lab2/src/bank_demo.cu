#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void Check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

// Микро-тест bank conflicts на тайле 32x32: каждый блок грузит свой тайл, затем
// поток lane суммирует либо столбец lane (подряд идущие адреса), либо строку
// lane (шаг stride). stride=32 кладёт все 32 lane варпа в один банк, stride=33
// разводит банки ценой паддинга тайла до 33 float.
__global__ void SumTile(const float *input, float *output, unsigned stride,
                        bool columns) {
  __shared__ float tile[32][33];
  float *flat = &tile[0][0];
  const unsigned lane = threadIdx.x;
  const unsigned base = blockIdx.x * 1024u;
  for (unsigned r = 0; r < 32u; ++r) {
    flat[r * stride + lane] = input[base + r * 32u + lane];
  }
  __syncthreads();
  float sum = 0.0f;
  for (unsigned rep = 0; rep < 64u; ++rep) {
    if (columns) {
      for (unsigned r = 0; r < 32u; ++r) {
        sum += flat[((r + rep) & 31u) * stride + lane];
      }
    } else {
      for (unsigned r = 0; r < 32u; ++r) {
        sum += flat[lane * stride + ((r + rep) & 31u)];
      }
    }
  }
  output[blockIdx.x * 32u + lane] = sum;
}

struct Config {
  const char *name;
  unsigned stride;
  bool columns;
};

float Expected(const std::vector<float> &input, unsigned tile, unsigned lane,
               bool columns) {
  float sum = 0.0f;
  for (unsigned r = 0; r < 32u; ++r) {
    sum += columns ? input[tile * 1024u + r * 32u + lane]
                   : input[tile * 1024u + lane * 32u + r];
  }
  return sum * 64.0f;
}

bool MeasureConfig(const Config &config, float *d_input, float *d_output,
                   std::vector<float> &output, const std::vector<float> &input,
                   cudaEvent_t start, cudaEvent_t stop, int launches) {
  const auto out_bytes = output.size() * sizeof(float);
  Check(cudaMemset(d_output, 0xff, out_bytes));
  Check(cudaEventRecord(start));
  for (int i = 0; i < launches; ++i) {
    SumTile<<<8192, 32u>>>(d_input, d_output, config.stride, config.columns);
  }
  Check(cudaGetLastError());
  Check(cudaEventRecord(stop));
  Check(cudaEventSynchronize(stop));
  float ms = 0;
  Check(cudaEventElapsedTime(&ms, start, stop));

  Check(cudaMemcpy(output.data(), d_output, out_bytes, cudaMemcpyDeviceToHost));
  bool correct = true;
  for (int tile = 0; tile < 8192 && correct; ++tile) {
    for (unsigned lane = 0; lane < 32u; ++lane) {
      if (output[tile * 32u + lane] !=
          Expected(input, tile, lane, config.columns)) {
        correct = false;
        break;
      }
    }
  }
  std::printf("%s: %.2f us/launch; %s\n", config.name, ms * 1000 / launches,
              correct ? "PASS" : "FAIL");
  return correct;
}

}  // namespace

int main() {
  constexpr int tiles = 8192;
  constexpr int launches = 100;
  constexpr unsigned lanes = 32u;

  std::vector<float> input(static_cast<std::size_t>(tiles) * 1024);
  std::vector<float> output(static_cast<std::size_t>(tiles) * lanes);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(i % 1024) * 0.25f;
  }

  const auto in_bytes = input.size() * sizeof(float);
  const auto out_bytes = output.size() * sizeof(float);
  float *d_input = nullptr;
  float *d_output = nullptr;
  Check(cudaMalloc(&d_input, in_bytes));
  Check(cudaMalloc(&d_output, out_bytes));
  Check(cudaMemcpy(d_input, input.data(), in_bytes, cudaMemcpyHostToDevice));

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));

  const Config configs[] = {
      {"stride=32 columns", 32, true},
      {"stride=32 rows", 32, false},
      {"stride=33 columns", 33, true},
      {"stride=33 rows", 33, false},
  };
  for (const auto &config : configs) {
    SumTile<<<tiles, lanes>>>(d_input, d_output, config.stride, config.columns);
  }
  Check(cudaGetLastError());

  bool all_correct = true;
  for (const auto &config : configs) {
    all_correct = MeasureConfig(config, d_input, d_output, output, input, start,
                                stop, launches) &&
                  all_correct;
  }

  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  Check(cudaFree(d_output));
  Check(cudaFree(d_input));
  return all_correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
