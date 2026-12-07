#include <cstdint>

#include "../bench.cuh"

namespace {
constexpr int kThreads = 256;
// По 64 МиБ на массив
constexpr int kCount = 16 * 1024 * 1024;

// Младшие 10 бит индекса задают позицию в плитке 32x32. Маска 31
// (0b11111) выделяет столбец из битов 0..4, а после сдвига на 5 -
// строку из битов 5..9. Маска ~1023 обнуляет эти 10 бит: получаем
// начало плитки, то есть (i / 1024) * 1024. Смещение column * 32 + row
// меняет строку и столбец местами. Плитка остаётся той же, каждый
// элемент читается ровно один раз.
__host__ __device__ int TransposeIndex(int i) {
    const int row = (i >> 5) & 31;
    const int column = i & 31;
    return (i & ~1023) + column * 32 + row;
}

// По индексу i восстанавливаем эталонное значение при проверке адресации.
// i ^ (i >> 13) подмешивает старшие биты индекса в младшие. Затем
// нечётный множитель 0x9e3779b9 (целая часть 2^32 / phi, где phi - золотое
// сечение) разносит значения соседних индексов по диапазону uint32_t.
// XOR со сдвигом, умножение и сдвиг на +1 обратимы по модулю 2^32.
// Поэтому каждому индексу соответствует уникальное значение.
uint32_t Pattern(uint32_t i) { return (i ^ (i >> 13)) * 0x9e3779b9u + 1u; }

template <bool Strided>
__global__ void GlobalLoad(const uint32_t* input, uint32_t* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Записи одинаковы: варп пишет 32 соседних 4-байтовых слова.
    // При чтении подряд варпу нужны четыре 32-байтовых сектора. После
    // перестановки соседние потоки читают с шагом в 32 слова: каждому
    // нужен свой сектор. Это счётчик запросов L1TEX, не чтений DRAM:
    // соседние варпы могут повторно использовать секторы из кэша.
    output[i] = input[Strided ? TransposeIndex(i) : i];
}
}  // namespace

int main(int argc, char** argv) {
    const int profile =
        bench::ProfileVariant(argc, argv, {"coalesced", "strided"});
    const char* names[] = {"coalesced", "strided"};
    bench::DeviceBuffer<uint32_t> input(kCount), output(kCount);
    std::vector<uint32_t> host(kCount);
    for (int i = 0; i < kCount; ++i) {
        host[i] = Pattern(i);
    }
    input.Upload(host.data());

    for (int variant = 0; variant < 2; ++variant) {
        if (profile >= 0 && profile != variant) {
            continue;
        }
        const bool strided = variant == 1;
        const float ms = bench::KernelMs(profile >= 0, [&] {
            if (strided) {
                GlobalLoad<true><<<kCount / kThreads, kThreads>>>(
                    input.Data(), output.Data());
            } else {
                GlobalLoad<false><<<kCount / kThreads, kThreads>>>(
                    input.Data(), output.Data());
            }
        });
        output.Download(host.data());
        // В strided эталон берём по адресу входа, который должен был
        // прочитать поток i: в результате элементы переставлены.
        bench::Verify(names[variant], host, [strided](size_t i) {
            return Pattern(strided ? TransposeIndex(static_cast<int>(i))
                                   : static_cast<int>(i));
        });
        if (profile < 0) {
            const double gbps = 2.0 * kCount * sizeof(uint32_t) / (ms * 1.0e6);
            std::printf("%-9s %7.3f ms   %7.1f useful GB/s   PASS\n",
                        names[variant], ms, gbps);
        } else {
            std::printf("%s: PASS\n", names[variant]);
        }
    }
}
