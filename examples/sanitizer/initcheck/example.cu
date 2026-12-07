#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int kCount = 256;
constexpr int kMissing = 137;

void CheckCuda(cudaError_t error, const char* call, int line) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA, строка %d, %s: %s\n", line, call,
                     cudaGetErrorString(error));
        std::exit(1);
    }
}
#define CUDA_CHECK(call) CheckCuda((call), #call, __LINE__)

__global__ void Transform(const float* input, float* output) {
    const int i = threadIdx.x;
    output[i] = 3.0f * input[i] - 2.0f;
}
}  // namespace

int main(int argc, char** argv) {
    const bool broken = argc == 2 && std::strcmp(argv[1], "--broken") == 0;
    if (argc != 1 && !broken) {
        std::fprintf(stderr, "Запуск: %s [--broken]\n", argv[0]);
        return 2;
    }

    float input[kCount];
    float result[kCount];
    for (int i = 0; i < kCount; ++i) {
        input[i] = i % 17 - 8;
    }
    std::printf("initcheck: %s, элементов %d, пропущено при копировании %d\n",
                broken ? "--broken" : "исправлен", kCount, broken ? 1 : 0);

    float* device_input = nullptr;
    float* device_output = nullptr;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_input), sizeof(input)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_output), sizeof(result)));
    // BROKEN: ДВЕ КОПИИ ПРОПУСКАЮТ INPUT[137].
    const size_t prefix_bytes =
        (broken ? kMissing : kCount) * sizeof(float);
    CUDA_CHECK(cudaMemcpy(
        device_input, input, prefix_bytes,
        cudaMemcpyHostToDevice));
    if (broken) {
        CUDA_CHECK(cudaMemcpy(
            device_input + kMissing + 1, input + kMissing + 1,
            (kCount - kMissing - 1) * sizeof(float),
            cudaMemcpyHostToDevice));
    }

    Transform<<<1, kCount>>>(device_input, device_output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(
        result, device_output, sizeof(result),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_input));

    int mismatches = 0;
    for (int i = 0; i < kCount; ++i) {
        const float expected = input[i] + input[i] + input[i] - 2.0f;
        if (result[i] != expected) {
            if (mismatches == 0) {
                std::fprintf(stderr, "i=%d: получено %g, ожидалось %g\n",
                             i, result[i], expected);
            }
            ++mismatches;
        }
    }
    std::printf("CPU: проверено %d элементов, несовпадений %d — %s\n",
                kCount, mismatches, mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0 ? 0 : 1;
}
