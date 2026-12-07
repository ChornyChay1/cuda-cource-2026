#include "../bench.cuh"

namespace {
constexpr int kThreads = 128;
constexpr int kFmasPerIteration = 128;
constexpr int kIterations = 1024;
constexpr int kMaxChains = 8;
constexpr int kManyBlockFactor = 8;
constexpr float kIncrement = 0x1p-10f;

// FMA вычисляет x * scale + increment с одним округлением. При Chains=1
// следующая FMA ждёт результат предыдущей. При Chains>1 обновляем
// разные аккумуляторы по очереди: можно выдать следующую инструкцию,
// не дожидаясь результата для другого аккумулятора. В горячем цикле
// нет обращений к global memory: туда пишется только итоговая сумма.
template <int Chains>
__global__ void Fp32Fma(float* output, int iterations, float scale,
                        float increment) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    // 1023 = 2^10 - 1: маска даёт index % 1024. Прибавляем 1,
    // чтобы начальные значения лежали в диапазоне [1, 1024].
    // Такой диапазон и шаг 2^-10 сохраняют сумму точной в FP32.
    const float seed = static_cast<float>((index & 1023) + 1);
    float accum[Chains];
    // Разные начальные значения не дают компилятору слить цепочки.
#pragma unroll
    for (int j = 0; j < Chains; ++j) {
        accum[j] = seed + j;
    }

#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
        // После развёртки j % Chains - константа в каждой инструкции.
        // Это позволяет держать элементы accum в отдельных регистрах.
#pragma unroll
        for (int j = 0; j < kFmasPerIteration; ++j) {
            float& x = accum[j % Chains];
            x = __fmaf_rn(x, scale, increment);
        }
    }

    // Суммируем все восемь начальных значений, в том числе те, которые
    // не участвовали в цикле. При scale=1 каждая FMA добавляет один
    // и тот же точный шаг, поэтому CPU-эталон общий для всех вариантов.
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < Chains; ++j) {
        sum += accum[j];
    }
#pragma unroll
    for (int j = Chains; j < kMaxChains; ++j) {
        sum += seed + j;
    }
    output[index] = sum;
}
}  // namespace

int main(int argc, char** argv) {
    const int profile = bench::ProfileVariant(
        argc, argv, {"dependent", "ilp4", "ilp8", "many"});
    int device;
    int sms;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));

    const char* names[] = {"dependent", "ilp4", "ilp8", "many"};
    if (profile < 0) {
        std::printf("FP32: %d FMA/thread; CUDA device has %d SMs\n",
                    kIterations * kFmasPerIteration, sms);
    }
    for (int variant = 0; variant < 4; ++variant) {
        if (profile >= 0 && profile != variant) {
            continue;
        }
        // Для dependent, ilp4 и ilp8 размер сетки одинаков: по одному
        // блоку на SM. В many то же ядро ilp8 получает в 8 раз больше
        // блоков, чтобы готовые варпы конкурировали за конвейер FMA.
        // Сравниваем many с ilp8 по GFLOP/s, а не по времени запуска.
        const int blocks = sms * (variant == 3 ? kManyBlockFactor : 1);
        const int count = blocks * kThreads;
        bench::DeviceBuffer<float> output(count);
        const float ms = bench::KernelMs(profile >= 0, [&] {
            if (variant == 0) {
                Fp32Fma<1><<<blocks, kThreads>>>(output.Data(), kIterations,
                                                 1.0f, kIncrement);
            } else if (variant == 1) {
                Fp32Fma<4><<<blocks, kThreads>>>(output.Data(), kIterations,
                                                 1.0f, kIncrement);
            } else {
                Fp32Fma<kMaxChains><<<blocks, kThreads>>>(
                    output.Data(), kIterations, 1.0f, kIncrement);
            }
        });
        std::vector<float> result(count);
        output.Download(result.data());
        bench::Verify(names[variant], result, [](size_t i) {
            const float seed = static_cast<float>((i & 1023) + 1);
            float sum = kIterations * kFmasPerIteration * kIncrement;
            for (int j = 0; j < kMaxChains; ++j) {
                sum += seed + j;
            }
            return sum;
        });
        if (profile < 0) {
            const double gflops =
                2.0 * count * kIterations * kFmasPerIteration / (ms * 1.0e6);
            std::printf("%-9s %4d blocks   %7.3f ms   %7.1f GFLOP/s   PASS\n",
                        names[variant], blocks, ms, gflops);
        } else {
            std::printf("%s: PASS\n", names[variant]);
        }
    }
}
