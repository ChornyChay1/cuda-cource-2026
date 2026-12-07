#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int kCount = 1024;
constexpr int kThreads = 256;

void CheckCuda(cudaError_t error, const char* call, int line) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA, строка %d, %s: %s\n", line, call,
                     cudaGetErrorString(error));
        std::exit(1);
    }
}
#define CUDA_CHECK(call) CheckCuda((call), #call, __LINE__)

__global__ void Transform(const float* input, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kCount) {
        output[i] = 2.0f * input[i] + 1.0f;
    }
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
        input[i] = static_cast<float>(i % 31 - 15);
    }
    // BROKEN: ВЫХОД ВМЕЩАЕТ 256 FLOAT ВМЕСТО 1024.
    const size_t output_bytes = broken ? kCount : sizeof(result);
    std::printf("memcheck: %s, элементов %d, под выход выделено %zu байт\n",
                broken ? "--broken" : "исправлен", kCount, output_bytes);

    float* device_input = nullptr;
    float* device_output = nullptr;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_input), sizeof(input)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_output), output_bytes));
    CUDA_CHECK(cudaMemcpy(
        device_input, input, sizeof(input),
        cudaMemcpyHostToDevice));

    Transform<<<(kCount + kThreads - 1) / kThreads, kThreads>>>(
        device_input, device_output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    if (broken) {
        // Не добавляем вторую ошибку: копирование за пределами буфера.
        std::fprintf(stderr, "CPU: полная сверка невозможна — выход слишком мал\n");
        CUDA_CHECK(cudaFree(device_output));
        CUDA_CHECK(cudaFree(device_input));
        return 2;
    }
    CUDA_CHECK(cudaMemcpy(
        result, device_output, sizeof(result),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_input));

    int mismatches = 0;
    for (int i = 0; i < kCount; ++i) {
        // CPU считает по входу; все эти целые точно представимы в FP32.
        const float expected = input[i] + input[i] + 1.0f;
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
