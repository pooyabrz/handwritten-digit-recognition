#include "NeuralNetwork.h"
#include "Activation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace hdr {
namespace {

constexpr std::size_t MaxParameters = 10000000;

void updateAdam(std::vector<float>& values, const std::vector<float>& gradients,
                std::vector<float>& first, std::vector<float>& second,
                double correction1, double correction2, float learningRate) {
    constexpr double beta1 = 0.9;
    constexpr double beta2 = 0.999;
    constexpr double epsilon = 1e-8;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double g = gradients[i];
        first[i] = static_cast<float>(beta1 * first[i] + (1 - beta1) * g);
        second[i] = static_cast<float>(beta2 * second[i] + (1 - beta2) * g * g);
        const double m = first[i] / correction1;
        const double v = second[i] / correction2;
        values[i] -= static_cast<float>(static_cast<double>(learningRate) * m / (std::sqrt(v) + epsilon));
        if (!std::isfinite(values[i]) || !std::isfinite(first[i]) || !std::isfinite(second[i])) {
            throw std::runtime_error("Non-finite Adam update; use a smaller learning rate.");
        }
    }
}

} // namespace

NeuralNetwork::NeuralNetwork(std::vector<std::size_t> architecture, std::uint32_t seed)
    : architecture_(std::move(architecture)) {
    if (architecture_.size() < 2 || architecture_.size() > 8) {
        throw std::invalid_argument("A network must have 2..8 layers, including input and output.");
    }
    for (const auto width : architecture_) {
        if (width == 0 || width > 4096) throw std::invalid_argument("Layer widths must be in [1, 4096].");
    }
    if (architecture_.back() < 2 || architecture_.back() > 256) {
        throw std::invalid_argument("Output width must be in [2, 256].");
    }
    std::size_t total = 0;
    for (std::size_t l = 1; l < architecture_.size(); ++l) {
        total += architecture_[l - 1] * architecture_[l] + architecture_[l];
        if (total > MaxParameters) throw std::invalid_argument("Network exceeds the 10-million parameter limit.");
    }

    std::mt19937 random(seed);
    for (std::size_t l = 1; l < architecture_.size(); ++l) {
        Layer layer;
        layer.in = architecture_[l - 1];
        layer.out = architecture_[l];
        layer.weights.resize(layer.in * layer.out);
        layer.biases.assign(layer.out, 0.0F);
        // He initialization for ReLU layers; Xavier-style variance for logits.
        const double variance = l + 1 == architecture_.size() ? 1.0 : 2.0;
        std::normal_distribution<float> distribution(0.0F,
            static_cast<float>(std::sqrt(variance / static_cast<double>(layer.in))));
        for (auto& weight : layer.weights) weight = distribution(random);
        layers_.push_back(std::move(layer));
    }
    resetOptimizer();
}

std::size_t NeuralNetwork::parameterCount() const noexcept {
    std::size_t count = 0;
    for (const auto& layer : layers_) count += layer.weights.size() + layer.biases.size();
    return count;
}

void NeuralNetwork::validateInputs(const std::vector<float>& inputs, std::size_t batch) const {
    if (batch == 0 || batch > 4096 || inputs.size() != batch * architecture_.front()) {
        throw std::invalid_argument("Invalid input size or batch size (valid batch size: 1..4096).");
    }
    for (const auto value : inputs) {
        if (!std::isfinite(value)) throw std::invalid_argument("Network inputs must be finite.");
    }
}

std::vector<float> NeuralNetwork::logits(const std::vector<float>& input) const {
    validateInputs(input, 1);
    auto current = input;
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const auto& layer = layers_[l];
        auto output = layer.biases;
        // Input-major weights keep the inner update contiguous and skip zero
        // pixels/activations. No matrix library or per-neuron allocation needed.
        for (std::size_t i = 0; i < layer.in; ++i) {
            const float a = current[i];
            if (a == 0.0F) continue;
            const auto* row = layer.weights.data() + i * layer.out;
            for (std::size_t o = 0; o < layer.out; ++o) output[o] += a * row[o];
        }
        for (auto& value : output) {
            if (!std::isfinite(value)) throw std::runtime_error("Non-finite network activation.");
            if (l + 1 != layers_.size()) value = activation::relu(value);
        }
        current = std::move(output);
    }
    return current;
}

Prediction NeuralNetwork::predict(const std::vector<float>& input) const {
    Prediction result;
    result.probabilities = activation::softmax(logits(input));
    const auto best = std::max_element(result.probabilities.begin(), result.probabilities.end());
    result.label = static_cast<std::size_t>(std::distance(result.probabilities.begin(), best));
    result.confidence = *best;
    return result;
}

Prediction NeuralNetwork::predict(const Input& input) const {
    return predict(std::vector<float>(input.begin(), input.end()));
}

double NeuralNetwork::loss(const std::vector<float>& input, std::uint8_t label) const {
    const auto output = logits(input);
    return activation::crossEntropyFromLogits(output.data(), output.size(), label);
}

NeuralNetwork::Computation NeuralNetwork::compute(const std::vector<float>& inputs,
                                                 const std::vector<std::uint8_t>& labels,
                                                 bool backward) const {
    const auto batch = labels.size();
    validateInputs(inputs, batch);
    for (const auto label : labels) {
        if (label >= architecture_.back()) throw std::invalid_argument("Class label exceeds the output width.");
    }
    Computation result;
    result.activations.resize(layers_.size() + 1);
    result.activations[0] = inputs;
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const auto& layer = layers_[l];
        const auto& previous = result.activations[l];
        auto& next = result.activations[l + 1];
        next.resize(batch * layer.out);
        for (std::size_t s = 0; s < batch; ++s) {
            float* output = next.data() + s * layer.out;
            std::copy(layer.biases.begin(), layer.biases.end(), output);
            for (std::size_t i = 0; i < layer.in; ++i) {
                const float a = previous[s * layer.in + i];
                if (a == 0.0F) continue;
                const auto* row = layer.weights.data() + i * layer.out;
                for (std::size_t o = 0; o < layer.out; ++o) output[o] += a * row[o];
            }
            if (l + 1 == layers_.size()) {
                result.metrics.loss += activation::crossEntropyFromLogits(output, layer.out, labels[s]);
                const auto best = std::max_element(output, output + layer.out);
                if (static_cast<std::size_t>(best - output) == labels[s]) ++result.metrics.correct;
                activation::softmax(output, layer.out);
            } else {
                for (std::size_t o = 0; o < layer.out; ++o) {
                    if (!std::isfinite(output[o])) throw std::runtime_error("Non-finite hidden activation.");
                    output[o] = activation::relu(output[o]);
                }
            }
        }
    }
    result.metrics.loss /= static_cast<double>(batch);
    if (!backward) return result;

    result.weightGradients.resize(layers_.size());
    result.biasGradients.resize(layers_.size());
    auto delta = result.activations.back();
    for (std::size_t s = 0; s < batch; ++s) delta[s * architecture_.back() + labels[s]] -= 1.0F;

    for (std::size_t l = layers_.size(); l-- > 0;) {
        const auto& layer = layers_[l];
        const auto& previous = result.activations[l];
        auto& wg = result.weightGradients[l];
        auto& bg = result.biasGradients[l];
        wg.assign(layer.weights.size(), 0.0F);
        bg.assign(layer.out, 0.0F);
        std::vector<float> previousDelta(l > 0 ? batch * layer.in : 0, 0.0F);
        for (std::size_t s = 0; s < batch; ++s) {
            const float* d = delta.data() + s * layer.out;
            for (std::size_t o = 0; o < layer.out; ++o) bg[o] += d[o];
            for (std::size_t i = 0; i < layer.in; ++i) {
                const float a = previous[s * layer.in + i];
                if (a == 0.0F) continue; // Also masks the derivative of inactive ReLU.
                auto* gradient = wg.data() + i * layer.out;
                for (std::size_t o = 0; o < layer.out; ++o) gradient[o] += a * d[o];
                if (l > 0) {
                    const auto* weights = layer.weights.data() + i * layer.out;
                    float error = 0;
                    for (std::size_t o = 0; o < layer.out; ++o) error += weights[o] * d[o];
                    previousDelta[s * layer.in + i] = a > 0.0F ? error : 0.0F;
                }
            }
        }
        const float inverseBatch = 1.0F / static_cast<float>(batch);
        for (auto& value : wg) value *= inverseBatch;
        for (auto& value : bg) value *= inverseBatch;
        delta = std::move(previousDelta);
    }
    return result;
}

BatchMetrics NeuralNetwork::trainBatch(const std::vector<float>& inputs,
                                       const std::vector<std::uint8_t>& labels,
                                       float learningRate) {
    if (!std::isfinite(learningRate) || learningRate <= 0) {
        throw std::invalid_argument("Learning rate must be finite and positive.");
    }
    if (steps_ == std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("Adam step counter overflow.");
    const auto computation = compute(inputs, labels, true);
    ++steps_;
    const double correction1 = 1.0 - std::pow(0.9, static_cast<double>(steps_));
    const double correction2 = 1.0 - std::pow(0.999, static_cast<double>(steps_));
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        auto& layer = layers_[l];
        auto& state = moments_[l];
        updateAdam(layer.weights, computation.weightGradients[l], state.mw, state.vw,
                   correction1, correction2, learningRate);
        updateAdam(layer.biases, computation.biasGradients[l], state.mb, state.vb,
                   correction1, correction2, learningRate);
    }
    return computation.metrics;
}

std::vector<float> NeuralNetwork::parameters() const {
    std::vector<float> values;
    values.reserve(parameterCount());
    for (const auto& layer : layers_) {
        values.insert(values.end(), layer.weights.begin(), layer.weights.end());
        values.insert(values.end(), layer.biases.begin(), layer.biases.end());
    }
    return values;
}

void NeuralNetwork::setParameters(const std::vector<float>& values) {
    if (values.size() != parameterCount()) throw std::invalid_argument("Parameter count does not match the architecture.");
    for (const auto value : values) {
        if (!std::isfinite(value)) throw std::invalid_argument("Model parameters must be finite.");
    }
    std::size_t offset = 0;
    for (auto& layer : layers_) {
        std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(offset), layer.weights.size(), layer.weights.begin());
        offset += layer.weights.size();
        std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(offset), layer.biases.size(), layer.biases.begin());
        offset += layer.biases.size();
    }
    resetOptimizer();
}

std::vector<float> NeuralNetwork::gradients(const std::vector<float>& input, std::uint8_t label) const {
    return gradients(input, std::vector<std::uint8_t>{label});
}

std::vector<float> NeuralNetwork::gradients(const std::vector<float>& inputs,
                                           const std::vector<std::uint8_t>& labels) const {
    const auto computation = compute(inputs, labels, true);
    std::vector<float> values;
    values.reserve(parameterCount());
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        values.insert(values.end(), computation.weightGradients[l].begin(), computation.weightGradients[l].end());
        values.insert(values.end(), computation.biasGradients[l].begin(), computation.biasGradients[l].end());
    }
    return values;
}

void NeuralNetwork::resetOptimizer() {
    moments_.clear();
    for (const auto& layer : layers_) {
        Moments state;
        state.mw.assign(layer.weights.size(), 0.0F);
        state.vw = state.mw;
        state.mb.assign(layer.biases.size(), 0.0F);
        state.vb = state.mb;
        moments_.push_back(std::move(state));
    }
    steps_ = 0;
}

} // namespace hdr
