#pragma once

#include <cuda_runtime.h>

#include <cstdint>

constexpr unsigned pixels_per_word = sizeof(uint32_t);

__global__ void SobelGlobal(const unsigned char* d_grayscale,
                            unsigned char* d_edges, unsigned width,
                            unsigned height);

__global__ void SobelSharedBaseline(const unsigned char* d_grayscale,
                                    unsigned char* d_edges, unsigned width,
                                    unsigned height);

__global__ void SobelSharedOptimized(const unsigned char* d_grayscale,
                                     unsigned char* d_edges, unsigned width,
                                     unsigned height, unsigned rows_per_thread,
                                     unsigned tile_stride);
