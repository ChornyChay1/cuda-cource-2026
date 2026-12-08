#include <cstddef>

#include "kernels.h"

namespace {

__device__ unsigned char SobelMagnitude(const unsigned char* top_left,
                                        std::size_t stride) {
  const int top_middle = top_left[1];
  const int top_right = top_left[2];
  const int middle_left = top_left[stride];
  const int middle_right = top_left[stride + 2];
  const int bottom_left = top_left[2 * stride];
  const int bottom_middle = top_left[2 * stride + 1];
  const int bottom_right = top_left[2 * stride + 2];

  const int gx = top_right - top_left[0] + 2 * (middle_right - middle_left) +
                 bottom_right - bottom_left;
  const int gy = bottom_left + 2 * bottom_middle + bottom_right - top_left[0] -
                 2 * top_middle - top_right;

  // Градиенты и сумма квадратов вычисляются целочисленно.
  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  const int rounded = static_cast<int>(magnitude + 0.5F);
  return static_cast<unsigned char>(min(rounded, 255));
}

}  // namespace

__global__ void SobelGlobal(const unsigned char* d_grayscale,
                            unsigned char* d_edges, unsigned width,
                            unsigned height) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }

  const std::size_t idx = static_cast<std::size_t>(y) * width + x;
  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    d_edges[idx] = 0;
    return;
  }

  // Отступаем на строку и столбец к левому верхнему углу окна 3×3.
  d_edges[idx] = SobelMagnitude(d_grayscale + idx - width - 1, width);
}

__global__ void SobelSharedBaseline(const unsigned char* d_grayscale,
                                    unsigned char* d_edges, unsigned width,
                                    unsigned height) {
  extern __shared__ unsigned char tile[];
  const unsigned tile_width = blockDim.x + 2;
  const unsigned tile_height = blockDim.y + 2;
  const unsigned block_x = blockIdx.x * blockDim.x;
  const unsigned block_y = blockIdx.y * blockDim.y;
  const unsigned thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
  const unsigned block_size = blockDim.x * blockDim.y;

  // Тайл включает halo со всех сторон. Раздаём его элементы всем потокам.
  for (unsigned tile_idx = thread_idx; tile_idx < tile_width * tile_height;
       tile_idx += block_size) {
    const unsigned tile_x = tile_idx % tile_width;
    const unsigned tile_y = tile_idx / tile_width;
    const unsigned image_x = block_x + tile_x;
    const unsigned image_y = block_y + tile_y;

    // Углу тайла соответствует (block_x - 1, block_y - 1).
    if (image_x > 0 && image_x <= width && image_y > 0 && image_y <= height) {
      const std::size_t idx =
          static_cast<std::size_t>(image_y - 1) * width + image_x - 1;
      tile[tile_idx] = d_grayscale[idx];
    } else {
      tile[tile_idx] = 0;
    }
  }

  // Даже потоки без выходного пикселя участвуют в загрузке и барьере.
  __syncthreads();

  const unsigned x = block_x + threadIdx.x;
  const unsigned y = block_y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }

  const std::size_t idx = static_cast<std::size_t>(y) * width + x;
  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    d_edges[idx] = 0;
    return;
  }

  // Из-за halo координаты окна 3×3 в тайле начинаются с threadIdx.
  const unsigned top_left = threadIdx.y * tile_width + threadIdx.x;
  d_edges[idx] = SobelMagnitude(tile + top_left, tile_width);
}
