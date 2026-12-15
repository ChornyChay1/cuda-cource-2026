#include <iostream>

#include "ops.h"

namespace {

__global__ void ScanBlocks(const int* input, int count, int* prefix,
                           int* sums) {
  __shared__ int tile[block_size];
  const int tx = threadIdx.x;
  const int i = blockIdx.x * block_size + tx;
  const int value = i < count ? input[i] : 0;
  tile[tx] = value;
  __syncthreads();

  // Inclusive sum in shared memory. Read the old row before changing it.
  for (int step = 1; step < block_size; step *= 2) {
    const int left = tx >= step ? tile[tx - step] : 0;
    __syncthreads();
    tile[tx] += left;
    __syncthreads();
  }
  if (i < count) {
    prefix[i] = tile[tx] - value;
  }
  if (tx == block_size - 1) {
    sums[blockIdx.x] = tile[tx];
  }
}

__global__ void AddOffsets(int* prefix, int count, const int* offsets) {
  const int i = blockIdx.x * block_size + threadIdx.x;
  if (i < count) {
    prefix[i] += offsets[blockIdx.x];
  }
}

void Scan(const int* input, int count, int* prefix, int* workspace) {
  const int blocks = Blocks(count);
  int* sums = workspace;
  int* offsets = sums + blocks;
  ScanBlocks<<<blocks, block_size>>>(input, count, prefix, sums);
  CheckCuda(cudaGetLastError());
  if (blocks > 1) {
    Scan(sums, blocks, offsets, offsets + blocks);
    AddOffsets<<<blocks, block_size>>>(prefix, count, offsets);
    CheckCuda(cudaGetLastError());
  }
}

__global__ void Scatter(const int* mask, const int* prefix, int count,
                        int* indices, int* size) {
  const int i = blockIdx.x * block_size + threadIdx.x;
  if (i < count && mask[i]) {
    indices[prefix[i]] = i;
  }
  if (i == count - 1) {
    *size = prefix[i] + mask[i];
  }
}

struct ScanBuffer {
  int* data = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ~ScanBuffer() {
    cudaFree(data);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
};
}  // namespace

std::vector<int> Compact(const std::vector<int>& mask) {
  const int count = mask.size();
  if (count == 0) {
    return {};
  }
  int workspace = 0;
  for (int length = count; length > 1; length = Blocks(length)) {
    workspace += 2 * Blocks(length);
  }
  ScanBuffer buffer;
  CheckCuda(cudaMalloc(&buffer.data,
                       (3 * mask.size() + 2 + workspace) * sizeof(int)));
  int* mask_device = buffer.data;
  int* prefix = mask_device + count;
  int* indices = prefix + count;
  int* size_device = indices + count;
  CheckCuda(cudaMemcpy(mask_device, mask.data(), count * sizeof(int),
                       cudaMemcpyHostToDevice));
  CheckCuda(cudaEventCreate(&buffer.start));
  CheckCuda(cudaEventCreate(&buffer.stop));
  CheckCuda(cudaEventRecord(buffer.start));
  Scan(mask_device, count, prefix, size_device + 1);
  Scatter<<<Blocks(count), block_size>>>(mask_device, prefix, count, indices,
                                         size_device);
  CheckCuda(cudaGetLastError());
  CheckCuda(cudaEventRecord(buffer.stop));
  int size = 0;
  CheckCuda(
      cudaMemcpy(&size, size_device, sizeof(int), cudaMemcpyDeviceToHost));
  float ms = 0;
  CheckCuda(cudaEventElapsedTime(&ms, buffer.start, buffer.stop));
  std::cout << "scan_ms=" << ms << " errors=" << size << '\n';
  std::vector<int> result(size);
  if (size > 0) {
    CheckCuda(cudaMemcpy(result.data(), indices, size * sizeof(int),
                         cudaMemcpyDeviceToHost));
  }
  return result;
}
