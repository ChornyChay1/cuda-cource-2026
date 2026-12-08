#ifndef TIMER_H
#define TIMER_H

#include <cuda_runtime.h>

class Timer {
 private:
  cudaEvent_t start, stop;

 public:
  Timer();
  ~Timer();

  void StartTimer();
  float StopTimer();
};

#endif  // TIMER_H