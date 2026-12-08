#include "kernels.cuh"

__global__ void Naive(const float *a, const float *b, float *c, std::size_t m,
                      std::size_t k, std::size_t n) {
  const std::size_t col =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row >= m || col >= n) {
    return;
  }
  float sum = 0.0f;
  for (std::size_t t = 0; t < k; ++t) {
    sum += a[row * k + t] * b[t * n + col];
  }
  c[row * n + col] = sum;
}

__device__ void LoadTile(float *tile_a, float *tile_b, const float *a,
                         const float *b, std::size_t m, std::size_t k,
                         std::size_t n, std::size_t base, unsigned tile) {
  const unsigned rt = 2 * tile;
  for (unsigned d = 0; d < 2; ++d) {
    const std::size_t a_row = blockIdx.y * rt + threadIdx.y * 2 + d;
    const std::size_t a_col = base + threadIdx.x;
    tile_a[(threadIdx.y * 2 + d) * tile + threadIdx.x] =
        a_row < m && a_col < k ? a[a_row * k + a_col] : 0.0f;
  }
  for (unsigned d = 0; d < 2; ++d) {
    const std::size_t b_row = base + threadIdx.y;
    const std::size_t b_col = blockIdx.x * rt + threadIdx.x * 2 + d;
    tile_b[threadIdx.y * rt + threadIdx.x * 2 + d] =
        b_row < k && b_col < n ? b[b_row * n + b_col] : 0.0f;
  }
}

__device__ void StoreTile(float *c, std::size_t m, std::size_t n,
                          std::size_t row, std::size_t col, float acc00,
                          float acc01, float acc10, float acc11) {
  if (row < m && col < n) {
    c[row * n + col] = acc00;
  }
  if (row < m && col + 1 < n) {
    c[row * n + col + 1] = acc01;
  }
  if (row + 1 < m && col < n) {
    c[(row + 1) * n + col] = acc10;
  }
  if (row + 1 < m && col + 1 < n) {
    c[(row + 1) * n + col + 1] = acc11;
  }
}

__global__ void Tiled(const float *a, const float *b, float *c, std::size_t m,
                      std::size_t k, std::size_t n, unsigned tile) {
  extern __shared__ float smem[];
  float *tile_a = smem;
  float *tile_b = smem + 2 * tile * tile;

  const unsigned rt = 2 * tile;
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.y) * rt + threadIdx.y * 2;
  const std::size_t col =
      static_cast<std::size_t>(blockIdx.x) * rt + threadIdx.x * 2;
  float acc00 = 0.0f;
  float acc01 = 0.0f;
  float acc10 = 0.0f;
  float acc11 = 0.0f;

  for (std::size_t base = 0; base < k; base += tile) {
    LoadTile(tile_a, tile_b, a, b, m, k, n, base, tile);
    __syncthreads();
    for (unsigned t = 0; t < tile; ++t) {
      const float av0 = tile_a[(threadIdx.y * 2 + 0) * tile + t];
      const float av1 = tile_a[(threadIdx.y * 2 + 1) * tile + t];
      const float bv0 = tile_b[t * rt + threadIdx.x * 2 + 0];
      const float bv1 = tile_b[t * rt + threadIdx.x * 2 + 1];
      acc00 += av0 * bv0;
      acc01 += av0 * bv1;
      acc10 += av1 * bv0;
      acc11 += av1 * bv1;
    }
    __syncthreads();
  }
  StoreTile(c, m, n, row, col, acc00, acc01, acc10, acc11);
}
