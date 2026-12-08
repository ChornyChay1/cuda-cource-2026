#ifndef TEST_H
#define TEST_H

#include <string>

struct ComparisonResult {
  bool passed;
  float error;
  int error_count;
  std::string message;
};

void VecAddCpu(float *a, float *b, float *c, int n);
void SaxpyCpu(float *a, float *b, float *c, int n, float k);
void ReluCpu(float *a, float *c, int n);

ComparisonResult CompareVectors(float *computed, float *reference, int n,
                                float tol = 1e-5f);

float *GenerateTestData(int n, int seed = 42);
float *GenerateMixedSigns(int n);

#endif  // TEST_H