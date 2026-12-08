#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

struct Options {
  std::string input;
  std::string output;
  std::string mode = "global";
  std::string experiments;
};

struct Experiment {
  int block_width = 16;
  int block_height = 16;
  int warmups = 0;
  int repeats = 1;
  unsigned rows_per_thread = 1;
};

struct Image {
  unsigned width = 0;
  unsigned height = 0;
  unsigned channels = 0;
  std::vector<unsigned char> h_pixels;
};

struct RunTimes {
  float filter_ms = 0.0F;
};

void PrintHelp();
Options ParseOptions(int argc, char** argv);
std::vector<Experiment> ReadExperiments(const std::string& path);
void PrintStatistics(const char* mode, const Experiment& experiment,
                     const Image& image, std::vector<float>& samples);
Image ReadPng(const std::string& path);
void ConvertToGrayscale(Image& image);
void WritePng(const std::string& path, const Image& image);
void CheckCuda(cudaError_t status, const char* operation);
float ElapsedTime(cudaEvent_t start, cudaEvent_t end);
