#pragma once

#include <cstddef>

namespace lab4 {

// All pointers refer to GPU buffers. The caller owns the output buffers.
void ComputeMseTerms(const float *predictions, const float *targets,
                     std::size_t count, float *squared_errors,
                     float *prediction_gradient);

// The mean output is a separate GPU buffer containing one float.
void ReduceMse(const float *squared_errors, std::size_t count, float *mean);

void LaunchSgdUpdate(float *parameters, const float *gradients,
                     std::size_t count, float learning_rate);

}  // namespace lab4
