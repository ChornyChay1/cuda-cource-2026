#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "test.cuh"

void VecAddCpu(float *a, float *b, float *c, int n) {
  for (int i = 0; i < n; ++i) {
    c[i] = a[i] + b[i];
  }
}

void SaxpyCpu(float *a, float *b, float *c, int n, float k) {
  for (int i = 0; i < n; ++i) {
    c[i] = std::fma(k, a[i], b[i]);
  }
}

void ReluCpu(float *a, float *c, int n) {
  for (int i = 0; i < n; ++i) {
    c[i] = (a[i] > 0.0f) ? a[i] : 0.0f;
  }
}

ComparisonResult CompareVectors(float *computed, float *reference, int n,
                                float tol) {
  ComparisonResult result;
  result.passed = true;
  result.error = 0.0f;
  result.error_count = 0;
  result.message = "";

  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(computed[i]) || !std::isfinite(reference[i])) {
      result.passed = false;
      result.error_count++;
      result.error = INFINITY;
      continue;
    }

    float err = std::abs(computed[i] - reference[i]);
    if (err > result.error) {
      result.error = err;
    }
    if (err > tol) {
      result.error_count++;
      result.passed = false;
    }
  }

  if (result.passed) {
    result.message = "PASSED (error = " + std::to_string(result.error) + ")";
  } else {
    result.message = "FAILED (errors = " + std::to_string(result.error_count) +
                     ", max_error = " + std::to_string(result.error) + ")";
  }

  return result;
}

float *GenerateTestData(int n, int seed) {
  float *data = new float[n];
  srand(seed);
  for (int i = 0; i < n; ++i) {
    data[i] = static_cast<float>(rand()) / RAND_MAX * 200.0f - 100.0f;
  }
  return data;
}

float *GenerateMixedSigns(int n) {
  float *data = new float[n];
  for (int i = 0; i < n; ++i) {
    data[i] = (i % 2 == 0) ? static_cast<float>(i) : -static_cast<float>(i);
  }
  return data;
}