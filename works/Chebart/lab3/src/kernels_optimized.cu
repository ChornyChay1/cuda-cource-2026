#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels.h"

namespace {

struct SobelRow {
  int left;
  int center;
  int right;
};

__device__ unsigned char Sobel(SobelRow top, SobelRow middle, SobelRow bottom) {
  const int gx = top.right - top.left + 2 * (middle.right - middle.left) +
                 bottom.right - bottom.left;
  const int gy = bottom.left + 2 * bottom.center + bottom.right - top.left -
                 2 * top.center - top.right;

  // Сумма квадратов вычисляется точно в int и помещается в мантиссу FP32.
  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  return static_cast<unsigned char>(
      min(static_cast<int>(magnitude + 0.5F), 255));
}

// Координаты передаются со сдвигом на единицу, чтобы halo слева и сверху
// можно было проверить до вычитания из беззнакового индекса.
__device__ unsigned char ReadPixel(const unsigned char* d_gray, unsigned width,
                                   unsigned height, unsigned image_x,
                                   unsigned image_y) {
  if (image_x == 0 || image_x > width || image_y == 0 || image_y > height) {
    return 0;
  }
  return d_gray[static_cast<std::size_t>(image_y - 1) * width + image_x - 1];
}

__device__ void CopyPixelGroupToTile(const unsigned char* d_gray,
                                     unsigned width, unsigned height,
                                     unsigned image_x, unsigned image_y,
                                     unsigned char* destination) {
  if (image_y > 0 && image_y <= height && image_x > 0 && image_x <= width &&
      width - image_x >= pixels_per_word - 1) {
    const unsigned char* source =
        d_gray + static_cast<std::size_t>(image_y - 1) * width + image_x - 1;
    if (reinterpret_cast<std::uintptr_t>(source) % alignof(uint32_t) == 0) {
      // Начало тела тайла и шаг строки кратны четырём.
      memcpy(__builtin_assume_aligned(destination, 4),
             __builtin_assume_aligned(source, 4), pixels_per_word);
      return;
    }
  }

  // У невыровненного участка записываем байты сразу в тайл.
  for (unsigned byte_offset = 0; byte_offset < pixels_per_word; ++byte_offset) {
    destination[byte_offset] =
        ReadPixel(d_gray, width, height, image_x + byte_offset, image_y);
  }
}

__device__ SobelRow ReadTileRow(const unsigned char* left) {
  return {left[0], left[1], left[2]};
}

__device__ void LoadTile(const unsigned char* d_gray, unsigned width,
                         unsigned height, unsigned char* tile, unsigned block_x,
                         unsigned block_y, unsigned tile_height,
                         unsigned tile_stride) {
  const unsigned tile_body_x = pixels_per_word;
  const unsigned thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
  const unsigned block_size = blockDim.x * blockDim.y;

  const unsigned words_per_row = blockDim.x / pixels_per_word;
  for (unsigned word_idx = thread_idx; word_idx < words_per_row * tile_height;
       word_idx += block_size) {
    const unsigned tile_y = word_idx / words_per_row;
    const unsigned pixel_offset = word_idx % words_per_row * pixels_per_word;
    const unsigned tile_idx = tile_y * tile_stride + tile_body_x + pixel_offset;
    CopyPixelGroupToTile(d_gray, width, height, block_x + pixel_offset + 1,
                         block_y + tile_y, tile + tile_idx);
  }

  // Загружаем левый halo, хвост строки после полных слов и правый halo.
  const unsigned packed_width = words_per_row * pixels_per_word;
  const unsigned remaining_columns = blockDim.x - packed_width + 2;
  for (unsigned byte_idx = thread_idx;
       byte_idx < remaining_columns * tile_height; byte_idx += block_size) {
    const unsigned tile_y = byte_idx % tile_height;
    const unsigned remaining_col = byte_idx / tile_height;
    const unsigned tile_x =
        remaining_col == 0 ? tile_body_x - 1
                           : tile_body_x + packed_width + remaining_col - 1;
    const unsigned image_x = block_x + tile_x - (tile_body_x - 1);
    tile[tile_y * tile_stride + tile_x] =
        ReadPixel(d_gray, width, height, image_x, block_y + tile_y);
  }
}

}  // namespace

__global__ void SobelSharedOptimized(const unsigned char* d_grayscale,
                                     unsigned char* d_edges, unsigned width,
                                     unsigned height, unsigned rows_per_thread,
                                     unsigned tile_stride) {
  extern __shared__ __align__(4) unsigned char tile[];
  const unsigned block_x = blockIdx.x * blockDim.x;
  const unsigned block_y = blockIdx.y * blockDim.y * rows_per_thread;
  const unsigned tile_height = blockDim.y * rows_per_thread + 2;

  LoadTile(d_grayscale, width, height, tile, block_x, block_y, tile_height,
           tile_stride);
  // Потоки неполного блока тоже загружают тайл и доходят до барьера.
  __syncthreads();

  const unsigned x = block_x + threadIdx.x;
  const unsigned first_y = block_y + threadIdx.y * rows_per_thread;
  if (x >= width || first_y >= height) {
    return;
  }

  const unsigned tile_x = pixels_per_word + threadIdx.x;
  const unsigned first_tile_y = 1 + threadIdx.y * rows_per_thread;
  const unsigned char* window_top =
      tile + (first_tile_y - 1) * tile_stride + tile_x - 1;
  SobelRow top = ReadTileRow(window_top);
  SobelRow middle = ReadTileRow(window_top + tile_stride);

  for (unsigned output_row = 0; output_row < rows_per_thread; ++output_row) {
    const unsigned y = first_y + output_row;
    if (y >= height) {
      break;
    }

    const SobelRow bottom =
        ReadTileRow(window_top + (output_row + 2) * tile_stride);
    const std::size_t output_idx = static_cast<std::size_t>(y) * width + x;
    const bool border = x == 0 || y == 0 || x == width - 1 || y == height - 1;
    d_edges[output_idx] = border ? 0 : Sobel(top, middle, bottom);

    top = middle;
    middle = bottom;
  }
}
