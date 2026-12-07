#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

void CheckCuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
        std::exit(2);
    }
}

#define CUDA_CHECK(call) CheckCuda((call), #call)

__global__ void sumAdd(const float* a, const float* b, float* c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    constexpr int count = 1'000'003;
    constexpr int threads = 256;
    constexpr int blocks = (count + threads - 1) / threads;
    const auto bytes = count * sizeof(float);

    std::vector<float> a(count), b(count), c(count);
    for (int i = 0; i < count; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(2 * i);
    }

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    sumAdd<<<blocks, threads>>>(d_a, d_b, d_c, count);
    CUDA_CHECK(cudaGetLastError());
    // Явно ждём завершения ядра и проверяем ошибки выполнения.
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a));

    for (int i = 0; i < count; ++i) {
        const float expected = a[i] + b[i];
        if (c[i] != expected) {
            std::printf("FAIL: c[%d] = %.0f, expected %.0f\n", i, c[i], expected);
            return 1;
        }
    }
    std::printf("PASS: checked %d elements, c[0] = %.0f, c[%d] = %.0f\n",
                count, c.front(), count - 1, c.back());
    return 0;
}
