#include "Activation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hdr::activation {

float relu(float x) noexcept { return std::max(0.0F, x); }
float reluDerivative(float x) noexcept { return x > 0.0F ? 1.0F : 0.0F; }

namespace {
float maximum(const float* values, std::size_t count) {
    if (values == nullptr || count == 0) {
        throw std::invalid_argument("Softmax requires nonempty logits.");
    }
    float result = values[0];
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            throw std::runtime_error("Non-finite network output; try a smaller learning rate.");
        }
        result = std::max(result, values[i]);
    }
    return result;
}
} // namespace

void softmax(float* values, std::size_t count) {
    const double maxValue = maximum(values, count);
    double sum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(std::exp(static_cast<double>(values[i]) - maxValue));
        sum += values[i];
    }
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(values[i] / sum);
    }
}

std::vector<float> softmax(std::vector<float> logits) {
    softmax(logits.data(), logits.size());
    return logits;
}

double crossEntropyFromLogits(const float* logits, std::size_t count,
                              std::size_t label) {
    const double maxValue = maximum(logits, count);
    if (label >= count) {
        throw std::invalid_argument("Class label is outside the network output range.");
    }
    double sum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        sum += std::exp(static_cast<double>(logits[i]) - maxValue);
    }
    return (maxValue - static_cast<double>(logits[label])) + std::log(sum);
}

} // namespace hdr::activation
