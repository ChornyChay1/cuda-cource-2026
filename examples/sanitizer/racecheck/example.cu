#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int kCount = 64;

void CheckCuda(cudaError_t error, const char* call, int line) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA, строка %d, %s: %s\n", line, call,
                     cudaGetErrorString(error));
        std::exit(1);
    }
}
#define CUDA_CHECK(call) CheckCuda((call), #call, __LINE__)

__global__ void Exchange(const float* input, float* output, bool broken) {
    __shared__ float shared[kCount];
    const int t = threadIdx.x;
    shared[t] = input[t];
    // BROKEN: НЕТ ОБЩЕГО БАРЬЕРА МЕЖДУ ЗАПИСЬЮ И ЧТЕНИЕМ.
    if (!broken) {
        __syncthreads();  // Другой warp должен закончить запись.
    }
    output[t] = input[t] + shared[t ^ 32];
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
        input[i] = i + 1;
    }
    std::printf("racecheck: %s, один блок, два warp, %d элементов\n",
                broken ? "--broken" : "исправлен", kCount);

    float* device_input = nullptr;
    float* device_output = nullptr;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_input), sizeof(input)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_output), sizeof(result)));
    CUDA_CHECK(cudaMemcpy(
        device_input, input, sizeof(input),
        cudaMemcpyHostToDevice));

    Exchange<<<1, kCount>>>(device_input, device_output, broken);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(
        result, device_output, sizeof(result),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_input));

    int mismatches = 0;
    for (int i = 0; i < kCount; ++i) {
        // Эталон обходит две половины без битовой операции из ядра.
        const int partner = i < 32 ? i + 32 : i - 32;
        const float expected = input[i] + input[partner];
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
