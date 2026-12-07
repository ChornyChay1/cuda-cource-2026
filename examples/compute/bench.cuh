#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace bench {

inline void Check(cudaError_t status, const char* call, int line) {
    if (status == cudaSuccess) {
        return;
    }
    std::fprintf(stderr, "line %d: %s: %s\n", line, call,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

#define CUDA_CHECK(call) ::bench::Check((call), #call, __LINE__)

// Без аргументов возвращаем -1 для замера всех вариантов. При
// профилировании возвращаем индекс одного варианта. Пустой список
// имён означает, что вариант задан при сборке бинарника.
inline int ProfileVariant(int argc, char** argv,
                          std::initializer_list<const char*> names) {
    if (argc == 1) {
        return -1;
    }
    if (std::strcmp(argv[1], "--profile") == 0) {
        if (names.size() == 0 && argc == 2) {
            return 0;
        }
        int i = 0;
        for (const char* name : names) {
            if (argc == 3 && std::strcmp(argv[2], name) == 0) {
                return i;
            }
            ++i;
        }
    }
    std::fprintf(stderr, "Usage: %s [--profile", argv[0]);
    const char* separator = " ";
    for (const char* name : names) {
        std::fprintf(stderr, "%s%s", separator, name);
        separator = "|";
    }
    std::fprintf(stderr, "]\n");
    std::exit(EXIT_FAILURE);
}

template <typename T>
class DeviceBuffer {
   public:
    explicit DeviceBuffer(size_t count) : bytes_(count * sizeof(T)) {
        CUDA_CHECK(cudaMalloc(&ptr_, bytes_));
    }
    ~DeviceBuffer() { CUDA_CHECK(cudaFree(ptr_)); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* Data() const { return ptr_; }
    void Upload(const T* host) const {
        CUDA_CHECK(cudaMemcpy(ptr_, host, bytes_, cudaMemcpyHostToDevice));
    }
    void Download(T* host) const {
        CUDA_CHECK(cudaMemcpy(host, ptr_, bytes_, cudaMemcpyDeviceToHost));
    }

   private:
    T* ptr_ = nullptr;
    size_t bytes_;
};

template <typename Launch>
float KernelMs(bool profiling, const Launch& launch) {
    // Один запуск без прогрева и событий: Nsight Compute снимет
    // счётчики нужного ядра, а не повторов из бенчмарка.
    if (profiling) {
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        return 0.0f;
    }

    // Прогрев не измеряем. Синхронизация ждёт завершения прогрева,
    // поскольку запуск ядра асинхронен относительно CPU.
    constexpr int kLaunches = 10;
    for (int i = 0; i < 5; ++i) {
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    // Оба события и запуски идут в одном CUDA-потоке. После stop
    // делим время серии на число запусков, затем берём медиану
    // пяти серий. Копирование и сверка результата делаются снаружи.
    std::array<float, 5> samples{};
    for (float& sample : samples) {
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < kLaunches; ++i) {
            launch();
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&sample, start, stop));
        sample /= kLaunches;
    }
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T, typename Reference>
void Verify(const char* variant, const std::vector<T>& output,
            const Reference& expected) {
    for (size_t i = 0; i < output.size(); ++i) {
        const T value = expected(i);
        if (output[i] != value) {
            std::fprintf(stderr, "%s: output[%zu] = %.9g, expected %.9g\n",
                         variant, i, static_cast<double>(output[i]),
                         static_cast<double>(value));
            std::exit(EXIT_FAILURE);
        }
    }
}

}  // namespace bench
