#include <cublas_v2.h>

#include <random>

#include "../bench.cuh"

namespace {
constexpr int kTile = 128;
constexpr int kDepth = 16;
constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kVector = 4;
constexpr int kSize = 4096;

// В shared плитку A храним как [k][row]. Одна инструкция записи берёт
// у 32 потоков варпа восемь соседних строк и четыре группы по K. Без
// перестановки четыре группы попали бы в одни и те же восемь банков:
// шаг между срезами k равен 128 словам и кратен числу банков (32).
// XOR с 0, 8, 16 или 24 разводит группы по разным восьмёркам банков.
// k / 4 одинаково для всех четырёх компонентов одного float4.
// XOR меняет только биты 3 и 4 номера строки, так что группы
// из четырёх соседних строк остаются соседними и выровненными.
__device__ __forceinline__ int SwizzledRow(int row, int k) {
    return row ^ ((k / kVector) * 8);
}

// Переход к float4 требует выравнивания на 16 байт. cudaMalloc выравнивает
// начало буфера, а шаги строк и смещения всех векторов кратны 4 float.
// Для произвольного n и неполных плиток это условие пришлось бы проверять.
__device__ __forceinline__ float4 Load4(const float* address) {
    return *reinterpret_cast<const float4*>(address);
}

__device__ __forceinline__ void Store4(float* address, float4 value) {
    *reinterpret_cast<float4*>(address) = value;
}

// Второй параметр launch_bounds задаёт целевое число блоков на SM.
// Для 256 потоков на Turing два блока укладываются в 65 536 регистров
// при бюджете до 128 регистров на поток. Это помогает скрыть задержку
// загрузок, если компилятор укладывается в бюджет без spill.
__global__ __launch_bounds__(kThreads,
                             2) void Matmul(const float* __restrict__ a,
                                            const float* __restrict__ b,
                                            float* __restrict__ c, int n) {
    __shared__ __align__(16) float tile_a[kDepth][kTile];
    __shared__ float4 tile_b[kDepth][kTile / kVector];

    // Целая часть tid / 32 даёт номер варпа внутри блока, остаток -
    // номер потока внутри варпа. Ось x сетки отвечает за столбцы C,
    // ось y - за строки C. Умножение на kTile даёт начало плитки.
    const int tid = threadIdx.x;
    const int warp = tid / kWarp;
    const int lane = tid % kWarp;
    const int block_row = blockIdx.y * kTile;
    const int block_col = blockIdx.x * kTile;

    // Восемь варпов образуют сетку 4x2 плиток по 32x64 элемента C.
    // Внутри варпа lane / 8 выбирает одну из четырёх групп строк, lane % 8 -
    // одну из восьми групп столбцов. Поток считает четыре квадрата 4x4:
    // второй набор строк находится через 16 строк, второй набор столбцов -
    // через 32 столбца. Благодаря этому соседние потоки пишут соседние
    // float4, хотя один поток хранит 8x8 элементов результата.
    const int row = (warp / 2) * 32 + (lane / 8) * kVector;
    const int col = (warp % 2) * 64 + (lane % 8) * kVector;
    float acc[8][8]{};

    // На каждом шаге блока нужны 128x16 элементов A и 16x128 элементов B.
    // Каждый поток переносит два float4 из A и два из B. Размеры кратны
    // плитке, поэтому все потоки участвуют в загрузке без проверок границ.
    for (int base_k = 0; base_k < n; base_k += kDepth) {
#pragma unroll
        for (int batch = 0; batch < kTile * kDepth / (kVector * kThreads);
             ++batch) {
            // i перечисляет float4 в плитке: сначала 0..255, затем
            // 256..511. В строке A четыре вектора (16 / 4):
            // деление даёт строку, остаток * 4 - начало вектора
            // по K в элементах float. В глобальном адресе n -
            // шаг строки, а base_k + a_k - столбец матрицы A.
            const int i = tid + batch * kThreads;
            const int a_row = i / (kDepth / kVector);
            const int a_k = (i % (kDepth / kVector)) * kVector;
            const float4 va = Load4(a + (block_row + a_row) * n + base_k + a_k);
            // В global соседние элементы A лежат вдоль K. Транспонируем
            // при записи в shared, чтобы при фиксированном k один float4
            // чтения содержал четыре разные строки A.
            tile_a[a_k + 0][SwizzledRow(a_row, a_k)] = va.x;
            tile_a[a_k + 1][SwizzledRow(a_row, a_k)] = va.y;
            tile_a[a_k + 2][SwizzledRow(a_row, a_k)] = va.z;
            tile_a[a_k + 3][SwizzledRow(a_row, a_k)] = va.w;

            // У B в строке 32 вектора (128 / 4), ровно на варп.
            // Деление даёт строку по K, остаток - номер соседнего
            // float4. В tile_b индекс уже в векторах; для адреса
            // в B умножаем b_col на 4, так как указатель на float.
            const int b_k = i / (kTile / kVector);
            const int b_col = i % (kTile / kVector);
            tile_b[b_k][b_col] =
                Load4(b + (base_k + b_k) * n + block_col + b_col * kVector);
        }
        // Плитку заполняют все варпы блока: нельзя начинать чтение, пока
        // любой другой варп ещё пишет текущие значения в shared.
        __syncthreads();

        // Для одного k два float4 из A дают 8 строк, а два из B - 8 столбцов.
        // Их внешнее произведение обновляет 64 независимых аккумулятора.
        // Перестановка строк при чтении A та же, что и при записи.
        // col хранится в элементах float; делим на 4 для индекса
        // в tile_b, а +32 переводит во вторую половину плитки варпа.
#pragma unroll 4
        for (int k = 0; k < kDepth; ++k) {
            const float4 a0 = Load4(&tile_a[k][SwizzledRow(row, k)]);
            const float4 a1 = Load4(&tile_a[k][SwizzledRow(row + 16, k)]);
            const float4 b0 = tile_b[k][col / kVector];
            const float4 b1 = tile_b[k][(col + 32) / kVector];
            const float lhs[8] = {a0.x, a0.y, a0.z, a0.w,
                                  a1.x, a1.y, a1.z, a1.w};
            const float rhs[8] = {b0.x, b0.y, b0.z, b0.w,
                                  b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int r = 0; r < 8; ++r) {
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    acc[r][s] = __fmaf_rn(lhs[r], rhs[s], acc[r][s]);
                }
            }
        }
        // Тот же буфер будет перезаписан на следующем шаге. Дожидаемся,
        // пока все варпы закончат читать из него текущую плитку.
        __syncthreads();
    }

    // Когда вся сумма по K готова, записываем C в исходном порядке строк.
    // r % 4 даёт строку внутри группы, (r / 4) * 16 сдвигает во
    // вторую группу. Адрес C: строка * n + столбец; dest + 32
    // пишет вторую группу столбцов в той же строке.
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int c_row = block_row + row + r % 4 + (r / 4) * 16;
        float* dest = c + c_row * n + block_col + col;
        Store4(dest, make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]));
        Store4(dest + 32,
               make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]));
    }
}

void LaunchMatmul(const float* a, const float* b, float* c, int n) {
    const dim3 grid(n / kTile, n / kTile);
    Matmul<<<grid, kThreads>>>(a, b, c, n);
}

void CheckBlas(cublasStatus_t status, const char* call) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: %s\n", call, cublasGetStatusString(status));
        std::exit(EXIT_FAILURE);
    }
}

float BenchmarkBlas(const float* a, const float* b, float* c, int n) {
    cublasHandle_t handle;
    CheckBlas(cublasCreate(&handle), "cublasCreate");
    CheckBlas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH),
              "cublasSetMathMode");
    const float one = 1.0f;
    const float zero = 0.0f;
    const float ms = bench::KernelMs(false, [&] {
        // cuBLAS трактует построчные буферы как транспонированные матрицы
        // в порядке столбцов. Поэтому передаём сначала B, потом A:
        // B^T x A^T = C^T. Физически перекладывать данные не нужно.
        CheckBlas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                              b, n, a, n, &zero, c, n),
                  "cublasSgemm");
    });
    CheckBlas(cublasDestroy(handle), "cublasDestroy");
    return ms;
}

// Произведения по модулю не превышают 16, а сумма - 16 x n. В наших
// размерах все промежуточные целые числа точно представимы в FP32,
// поэтому результат можно сверять с CPU и cuBLAS без допуска.
void FillMatrix(std::vector<float>& matrix, unsigned int seed) {
    std::mt19937 rng(seed);
    for (float& value : matrix) {
        // Маска 7 оставляет три бита (0..7), сдвиг даёт [-4, 3].
        value = static_cast<int>(rng() & 7u) - 4;
    }
}

float Dot(const std::vector<float>& a, const std::vector<float>& b, int n,
          size_t i) {
    // Плоский номер i кодирует строку и столбец C: i = row * n + col.
    // Берём по одному элементу из строки A и столбца B для каждого k.
    const size_t row = i / n;
    const size_t col = i % n;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[row * n + k] * b[k * n + col];
    }
    return sum;
}

void ReportTime(const char* variant, float ms, int n) {
    const double tflops = 2.0 * n * n * n / (ms * 1.0e9);
    std::printf("%-8s %7.3f ms   %5.2f TFLOP/s\n", variant, ms, tflops);
}

void RunMatmul(int n, bool check, bool profile) {
    const size_t count = static_cast<size_t>(n) * n;
    std::vector<float> a(count), b(count), result(count);
    FillMatrix(a, 21);
    FillMatrix(b, 47);
    bench::DeviceBuffer<float> d_a(count), d_b(count), d_c(count);
    d_a.Upload(a.data());
    d_b.Upload(b.data());

    const auto launch = [&] {
        LaunchMatmul(d_a.Data(), d_b.Data(), d_c.Data(), n);
    };
    const float ms = bench::KernelMs(check || profile, launch);
    d_c.Download(result.data());
    const auto reference = [&](size_t i) { return Dot(a, b, n, i); };
    if (check) {
        bench::Verify("CPU reference", result, reference);
        std::printf("%d x %d: CPU reference PASS\n", n, n);
    } else if (profile) {
        // n - 1 заканчивает первую строку, count - n начинает
        // последнюю. Вместе с первым и последним элементом это 4 угла.
        const std::vector<float> corners = {result.front(), result[n - 1],
                                            result[count - n], result.back()};
        const size_t indices[] = {0, static_cast<size_t>(n - 1), count - n,
                                  count - 1};
        bench::Verify("CPU reference (corners)", corners,
                      [&](size_t i) { return reference(indices[i]); });
        std::printf("%d x %d: CPU reference (four corners) PASS\n", n, n);
    } else {
        std::vector<float> expected(count);
        const float blas_ms =
            BenchmarkBlas(d_a.Data(), d_b.Data(), d_c.Data(), n);
        d_c.Download(expected.data());
        bench::Verify("cuBLAS reference", result,
                      [&](size_t i) { return expected[i]; });
        std::printf("%d x %d FP32: cuBLAS reference PASS\n", n, n);
        ReportTime("Matmul", ms, n);
        ReportTime("cuBLAS", blas_ms, n);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        RunMatmul(kSize, false, false);
    } else if (argc == 2 && std::strcmp(argv[1], "--check") == 0) {
        RunMatmul(kTile, true, false);
        RunMatmul(2 * kTile, true, false);
    } else if (argc == 2 && std::strcmp(argv[1], "--profile") == 0) {
        RunMatmul(kSize, false, true);
    } else {
        std::fprintf(stderr, "Usage: %s [--check | --profile]\n", argv[0]);
        return EXIT_FAILURE;
    }
}
