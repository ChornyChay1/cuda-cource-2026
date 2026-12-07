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

__global__ void Transform(const int* input, int* output, bool broken) {
    const int t = threadIdx.x;
    // BROKEN: К ПЕРВОМУ БАРЬЕРУ ПРИХОДЯТ ТОЛЬКО ЧЁТНЫЕ ПОТОКИ.
    if (!broken || (t % 2 == 0)) {
        __syncthreads();
    }
    output[t] = 2 * input[t] + 1;
    // Все потоки продолжают работу: пропустившие первый барьер не выходят.
    __syncthreads();
}
}  // namespace

int main(int argc, char** argv) {
    const bool broken = argc == 2 && std::strcmp(argv[1], "--broken") == 0;
    if (argc != 1 && !broken) {
        std::fprintf(stderr, "Запуск: %s [--broken]\n", argv[0]);
        return 2;
    }

    int input[kCount];
    int result[kCount];
    for (int i = 0; i < kCount; ++i) {
        input[i] = i - 32;
    }
    std::printf("synccheck: %s, один блок, %d потоков\n",
                broken ? "--broken" : "исправлен", kCount);

    int* device_input = nullptr;
    int* device_output = nullptr;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_input), sizeof(input)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&device_output), sizeof(result)));
    CUDA_CHECK(cudaMemcpy(
        device_input, input, sizeof(input),
        cudaMemcpyHostToDevice));

    Transform<<<1, kCount>>>(device_input, device_output, broken);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(
        result, device_output, sizeof(result),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_input));

    int mismatches = 0;
    for (int i = 0; i < kCount; ++i) {
        const int expected = input[i] + input[i] + 1;
        if (result[i] != expected) {
            if (mismatches == 0) {
                std::fprintf(stderr, "i=%d: получено %d, ожидалось %d\n",
                             i, result[i], expected);
            }
            ++mismatches;
        }
    }
    std::printf("CPU: проверено %d элементов, несовпадений %d — %s\n",
                kCount, mismatches, mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0 ? 0 : 1;
}
