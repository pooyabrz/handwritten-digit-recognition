#pragma once

#include <cstddef>
#include <vector>

namespace hdr::activation {

float relu(float x) noexcept;
float reluDerivative(float x) noexcept;

// Operates on logits in place. Subtracting the maximum avoids exp overflow.
void softmax(float* values, std::size_t count);
std::vector<float> softmax(std::vector<float> logits);

// Computes log-sum-exp directly, without clipping small probabilities.
double crossEntropyFromLogits(const float* logits, std::size_t count,
                              std::size_t label);

} // namespace hdr::activation
