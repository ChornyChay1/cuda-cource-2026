#pragma once

#include <cstddef>

__global__ void Naive(const float *a, const float *b, float *c, std::size_t m,
                      std::size_t k, std::size_t n);
__global__ void Tiled(const float *a, const float *b, float *c, std::size_t m,
                      std::size_t k, std::size_t n, unsigned tile);
