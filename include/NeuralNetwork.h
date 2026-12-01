#pragma once

#include "Dataset.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hdr {

struct Prediction {
    std::size_t label = 0;
    float confidence = 0;
    std::vector<float> probabilities;
};

struct BatchMetrics {
    double loss = 0; // Mean cross entropy before the parameter update.
    std::size_t correct = 0;
};

class NeuralNetwork {
public:
    explicit NeuralNetwork(std::vector<std::size_t> architecture = {784, 128, 64, 10},
                           std::uint32_t seed = 42);

    const std::vector<std::size_t>& architecture() const noexcept { return architecture_; }
    std::size_t parameterCount() const noexcept;

    Prediction predict(const std::vector<float>& input) const;
    Prediction predict(const Input& input) const;
    double loss(const std::vector<float>& input, std::uint8_t label) const;

    // Inputs are flattened rows: labels.size() * architecture.front().
    // Gradients are averaged over the batch, including a partial final batch.
    BatchMetrics trainBatch(const std::vector<float>& inputs,
                            const std::vector<std::uint8_t>& labels,
                            float learningRate = 0.001F);

    // Flat order per layer: all input-major weights, then all biases.
    // These methods also support numerical gradient checking.
    std::vector<float> parameters() const;
    void setParameters(const std::vector<float>& values); // Resets Adam state.
    std::vector<float> gradients(const std::vector<float>& input,
                                 std::uint8_t label) const;
    std::vector<float> gradients(const std::vector<float>& inputs,
                                 const std::vector<std::uint8_t>& labels) const;
    void resetOptimizer();
    std::uint64_t optimizerSteps() const noexcept { return steps_; }

private:
    struct Layer {
        std::size_t in = 0;
        std::size_t out = 0;
        std::vector<float> weights; // weights[input * out + output]
        std::vector<float> biases;
    };
    struct Moments {
        std::vector<float> mw, vw, mb, vb;
    };
    struct Computation {
        BatchMetrics metrics;
        std::vector<std::vector<float>> activations;
        std::vector<std::vector<float>> weightGradients;
        std::vector<std::vector<float>> biasGradients;
    };

    std::vector<std::size_t> architecture_;
    std::vector<Layer> layers_;
    std::vector<Moments> moments_;
    std::uint64_t steps_ = 0;

    Computation compute(const std::vector<float>& inputs,
                        const std::vector<std::uint8_t>& labels,
                        bool backward) const;
    std::vector<float> logits(const std::vector<float>& input) const;
    void validateInputs(const std::vector<float>& inputs, std::size_t batch) const;
};

} // namespace hdr
