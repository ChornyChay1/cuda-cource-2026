#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

constexpr int kBlocks = 3;
constexpr int kThreads = 64;
constexpr int kCount = kBlocks * kThreads;

void CheckCuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
        std::exit(2);
    }
}

#define CUDA_CHECK(call) CheckCuda((call), #call)

__global__ void Halve(const int* input, float* output, bool trace) {
    const int block = blockIdx.x;
    const int thread = threadIdx.x;
    const int i = block * blockDim.x + thread;
    const int x = input[i];

    // НАМЕРЕННАЯ ОШИБКА: дробная часть теряется при делении двух int.
    const float result = x / 2;
    output[i] = result;

    if (trace && (thread == 1 || (block == 1 && (thread == 32 || thread == 33)))) {
        printf("block=%d thread=%d i=%d input=%d result=%.1f\n",
               block, thread, i, x, result);
    }
}

int main(int argc, char** argv) {
    const bool trace = argc == 2 && std::strcmp(argv[1], "--trace") == 0;
    if (argc != 1 && !trace) {
        std::fprintf(stderr, "Usage: %s [--trace]\n", argv[0]);
        return 2;
    }

    int input[kCount];
    float output[kCount];
    for (int i = 0; i < kCount; ++i) {
        input[i] = i;
    }

    int* d_input = nullptr;
    float* d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, sizeof(input)));
    CUDA_CHECK(cudaMalloc(&d_output, sizeof(output)));
    CUDA_CHECK(cudaMemcpy(d_input, input, sizeof(input), cudaMemcpyHostToDevice));

    Halve<<<kBlocks, kThreads>>>(d_input, d_output, trace);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output, d_output, sizeof(output), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_input));

    int mismatches = 0;
    for (int i = 0; i < kCount; ++i) {
        const float expected = 0.5f * input[i];
        if (output[i] != expected) {
            if (mismatches == 0) {
                std::printf("First mismatch: i=%d block=%d thread=%d input=%d "
                            "got=%.1f expected=%.1f\n",
                            i, i / kThreads, i % kThreads, input[i], output[i], expected);
            }
            ++mismatches;
        }
    }
    std::printf("Checked %d elements: %d mismatches - %s\n",
                kCount, mismatches, mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0 ? 0 : 1;
}
