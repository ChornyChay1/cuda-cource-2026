#include <iostream>

#include "timer.cuh"

Timer::Timer() {
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
};

Timer::~Timer() {
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
};

void Timer::StartTimer() { cudaEventRecord(start); };

float Timer::StopTimer() {
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float res = 0;
  cudaEventElapsedTime(&res, start, stop);
  return res;
};
