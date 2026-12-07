#include <cstdint>

#include "../bench.cuh"

namespace {
constexpr int kThreads = 128;
constexpr int kCount = 32 * 1024;
constexpr int kAccumulators = 48;
constexpr int kIterations = 128;
constexpr uint32_t kMultiplier = 1664525u;
constexpr uint32_t kBias = 1013904223u;

// Начальные значения зависят от позиции во входном буфере, поэтому
// разные аккумуляторы и потоки получают разные данные. Как в Pattern
// из global_memory.cu, XOR со сдвигом смешивает биты индекса, нечётная
// константа разносит значения по диапазону, а +1 сдвигает их все на один.
// Все операции обратимы по модулю 2^32, так что значения уникальны.
uint32_t Seed(uint32_t i) { return (i ^ (i >> 13)) * 0x9e3779b9u + 1u; }

__global__ void KeepLive(const uint32_t* input, uint32_t* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc[kAccumulators];
    // После развёртки индексы acc известны при компиляции: ptxas может
    // держать каждый элемент в отдельном регистре, а не в локальном
    // массиве. Вход уложен как input[аккумулятор][поток]: j * kCount
    // пропускает j групп по kCount элементов, index выбирает поток.
    // При одном j соседние потоки варпа читают соседние адреса.
    // Обе сборки используют одинаковые коалесцированные загрузки.
#pragma unroll
    for (int j = 0; j < kAccumulators; ++j) {
        acc[j] = input[j * kCount + index];
    }

    // Все 48 значений нужны на следующей итерации и при финальном XOR.
    // Лимит в 32 регистра на поток заставляет ptxas часть значений
    // выгрузить в local memory и загружать обратно. Здесь spill вызван
    // давлением на регистры: индексы j уже известны после развёртки.
#pragma unroll 1
    for (int i = 0; i < kIterations; ++i) {
#pragma unroll
        for (int j = 0; j < kAccumulators; ++j) {
            acc[j] = kMultiplier * acc[j] + (kBias + j);
        }
    }

    uint32_t result = 0;
#pragma unroll
    for (int j = 0; j < kAccumulators; ++j) {
        result ^= acc[j];
    }
    output[index] = result;
}
}  // namespace

int main(int argc, char** argv) {
    const bool profiling = bench::ProfileVariant(argc, argv, {}) >= 0;
    constexpr int input_count = kCount * kAccumulators;
    bench::DeviceBuffer<uint32_t> input(input_count), output(kCount);
    std::vector<uint32_t> host(input_count), result(kCount);
    for (int i = 0; i < input_count; ++i) {
        host[i] = Seed(i);
    }
    input.Upload(host.data());

    const float ms = bench::KernelMs(profiling, [&] {
        KeepLive<<<kCount / kThreads, kThreads>>>(input.Data(), output.Data());
    });
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, KeepLive));
    output.Download(result.data());

    // Один шаг - преобразование x -> kMultiplier * x + kBias + j.
    // После всех шагов оно остаётся линейным со сдвигом: общий
    // множитель scale и отдельный сдвиг offsets[j]. Считаем их один
    // раз для CPU-эталона. Переполнение uint32_t задано по модулю 2^32.
    uint32_t scale = 1;
    uint32_t offsets[kAccumulators]{};
    for (int i = 0; i < kIterations; ++i) {
        scale *= kMultiplier;
        for (int j = 0; j < kAccumulators; ++j) {
            offsets[j] = kMultiplier * offsets[j] + kBias + j;
        }
    }
    bench::Verify("KeepLive", result, [&](size_t i) {
        uint32_t value = 0;
        for (int j = 0; j < kAccumulators; ++j) {
            value ^= scale * host[j * kCount + i] + offsets[j];
        }
        return value;
    });

    std::printf("%d registers/thread, %zu local bytes/thread",
                attributes.numRegs, attributes.localSizeBytes);
    if (!profiling) {
        std::printf(", %.3f ms", ms);
    }
    std::printf("   PASS\n");
}
