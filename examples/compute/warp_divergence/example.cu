#include "../bench.cuh"

namespace {
constexpr int kThreads = 256;
constexpr int kCount = 256 * 1024;
constexpr int kHeavyIterations = 256;
constexpr int kFmasPerIteration = 16;
constexpr int kHeavyFmas = kHeavyIterations * kFmasPerIteration;

__global__ void WarpRoute(float* output, int route_bit, int iterations,
                          float scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    // Берём младшие 10 бит индекса (index % 1024) и прибавляем 1.
    // Обе раскладки начинают с одинаковых значений. Малые целые
    // остаются точными в FP32 даже после 4096 прибавлений.
    float x = static_cast<float>((index & 1023) + 1);

    // В варпе 32 потока. Бит 5 одинаков внутри варпа и чередуется
    // между варпами; бит 0 чередуется между соседними потоками внутри
    // каждого варпа. В обоих случаях тяжёлую ветвь выбирает ровно
    // половина всех потоков. Меняется только их группировка.
    // Сдвиг переносит выбранный бит на место младшего, & 1 его выделяет.
    const bool heavy = ((index >> route_bit) & 1) != 0;
    if (heavy) {
        // Тяжёлая ветвь повторяет одну FMA: x = x * scale + 1.
        // В uniform цикл выполняет половина варпов с 32 активными
        // потоками. В divergent цикл выполняет каждый варп, но маска
        // тяжёлой ветви оставляет в нём только 16 активных потоков.
#pragma unroll 1
        for (int i = 0; i < iterations; ++i) {
#pragma unroll
            for (int j = 0; j < kFmasPerIteration; ++j) {
                x = __fmaf_rn(x, scale, 1.0f);
            }
        }
    } else {
        x += 2.0f;  // Лёгкая ветвь: всего одно сложение.
    }
    output[index] = x;
}
}  // namespace

int main(int argc, char** argv) {
    const int profile =
        bench::ProfileVariant(argc, argv, {"uniform", "divergent"});
    const char* names[] = {"uniform", "divergent"};
    bench::DeviceBuffer<float> output(kCount);
    std::vector<float> result(kCount);
    if (profile < 0) {
        std::printf(
            "Heavy: %d FMA; light: one addition; half the threads take each "
            "path\n",
            kHeavyFmas);
    }
    for (int variant = 0; variant < 2; ++variant) {
        if (profile >= 0 && profile != variant) {
            continue;
        }
        const int route_bit = variant == 0 ? 5 : 0;
        const float ms = bench::KernelMs(profile >= 0, [&] {
            WarpRoute<<<kCount / kThreads, kThreads>>>(output.Data(), route_bit,
                                                       kHeavyIterations, 1.0f);
        });
        output.Download(result.data());
        bench::Verify(names[variant], result, [route_bit](size_t i) {
            const bool heavy = ((i >> route_bit) & 1) != 0;
            return static_cast<float>((i & 1023) + 1 +
                                      (heavy ? kHeavyFmas : 2));
        });
        if (profile < 0) {
            std::printf("%-9s %7.3f ms   PASS\n", names[variant], ms);
        } else {
            std::printf("%s: PASS\n", names[variant]);
        }
    }
}
