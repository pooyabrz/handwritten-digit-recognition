#include "Activation.h"
#include "NeuralNetwork.h"
#include "TestSupport.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace {

void gradientCheck() {
    hdr::NeuralNetwork network({3, 4, 3, 2}, 17);
    auto params = network.parameters();
    for (std::size_t i = 0; i < params.size(); ++i) params[i] = 0.08F * std::sin(static_cast<float>(i) * 1.7F);
    std::size_t offset = 0;
    const auto widths = network.architecture();
    for (std::size_t l = 1; l < widths.size(); ++l) {
        offset += widths[l - 1] * widths[l];
        for (std::size_t o = 0; o < widths[l]; ++o) params[offset + o] = o + 1 == widths[l] ? -0.3F : 0.3F;
        offset += widths[l];
    }
    network.setParameters(params);
    const std::vector<float> input{0.2F, -0.4F, 0.7F};
    const auto analytical = network.gradients(input, std::uint8_t{1});
    constexpr float epsilon = 0.001F;
    for (std::size_t i = 0; i < params.size(); ++i) {
        auto perturbed = params;
        perturbed[i] += epsilon;
        network.setParameters(perturbed);
        const double plus = network.loss(input, 1);
        perturbed[i] -= 2 * epsilon;
        network.setParameters(perturbed);
        const double minus = network.loss(input, 1);
        const double numerical = (plus - minus) / (2 * static_cast<double>(epsilon));
        NEAR(analytical[i], numerical, 0.00015);
    }
    network.setParameters(params);
    const std::vector<float> second{-0.3F, 0.6F, 0.1F};
    const auto other = network.gradients(second, std::uint8_t{0});
    auto combined = input;
    combined.insert(combined.end(), second.begin(), second.end());
    const auto average = network.gradients(combined, std::vector<std::uint8_t>{1, 0});
    for (std::size_t i = 0; i < average.size(); ++i) NEAR(average[i], (analytical[i] + other[i]) / 2.0, 1e-6);
}

void adamCheck() {
    hdr::NeuralNetwork network({2, 2}, 7);
    auto expected = network.parameters();
    std::vector<double> first(expected.size(), 0), second(expected.size(), 0);
    for (unsigned step = 1; step <= 3; ++step) {
        const std::vector<float> input{0.25F * static_cast<float>(step), -0.5F};
        const auto label = static_cast<std::uint8_t>(step % 2);
        const auto gradients = network.gradients(input, label);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            first[i] = 0.9 * first[i] + 0.1 * gradients[i];
            second[i] = 0.999 * second[i] + 0.001 * gradients[i] * gradients[i];
            const double m = first[i] / (1 - std::pow(0.9, step));
            const double v = second[i] / (1 - std::pow(0.999, step));
            expected[i] -= static_cast<float>(0.01 * m / (std::sqrt(v) + 1e-8));
        }
        network.trainBatch(input, {label}, 0.01F);
        const auto actual = network.parameters();
        for (std::size_t i = 0; i < actual.size(); ++i) NEAR(actual[i], expected[i], 1e-6);
        CHECK(network.optimizerSteps() == step);
    }
    network.resetOptimizer();
    CHECK(network.optimizerSteps() == 0);
}

void learnXor() {
    hdr::NeuralNetwork network({2, 12, 2}, 9);
    const std::vector<float> inputs{0, 0, 0, 1, 1, 0, 1, 1};
    const std::vector<std::uint8_t> labels{0, 1, 1, 0};
    double loss = 0;
    for (unsigned step = 0; step < 1000; ++step) loss = network.trainBatch(inputs, labels, 0.02F).loss;
    CHECK(loss < 0.03);
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const auto result = network.predict(std::vector<float>{inputs[2 * i], inputs[2 * i + 1]});
        CHECK(result.label == labels[i]);
        CHECK(result.confidence > 0.95F);
    }
}

void run() {
    NEAR(hdr::activation::relu(-2), 0, 0);
    NEAR(hdr::activation::relu(3), 3, 0);
    NEAR(hdr::activation::reluDerivative(0), 0, 0);
    NEAR(hdr::activation::reluDerivative(2), 1, 0);
    const auto probabilities = hdr::activation::softmax({10000, 10001, 9999});
    NEAR(std::accumulate(probabilities.begin(), probabilities.end(), 0.0), 1, 1e-6);
    CHECK(probabilities[1] > probabilities[0]);
    const float extreme[]{10000, -10000};
    NEAR(hdr::activation::crossEntropyFromLogits(extreme, 2, 1), 20000, 1e-6);
    THROWS(hdr::activation::softmax(std::vector<float>{}));
    THROWS(hdr::activation::softmax({std::numeric_limits<float>::infinity(), 0}));

    hdr::NeuralNetwork known({2, 2, 2});
    known.setParameters({1, -1, 2, 1, 0, 0, 1, 0, 0, 1, 0, 0});
    const auto prediction = known.predict(std::vector<float>{1, 2});
    CHECK(prediction.label == 0);
    NEAR(prediction.confidence, 1.0 / (1 + std::exp(-4.0)), 1e-6);
    THROWS(known.predict(std::vector<float>{1}));
    THROWS(known.predict(std::vector<float>{1, std::numeric_limits<float>::quiet_NaN()}));
    THROWS(known.trainBatch({1, 2}, {2}, 0.001F));
    THROWS(known.trainBatch({1, 2}, {0}, 0));
    THROWS(known.trainBatch({}, {}, 0.001F));
    THROWS(known.setParameters({1}));
    THROWS(hdr::NeuralNetwork({0, 2}));
    THROWS(hdr::NeuralNetwork({4096, 4096, 10}));
    gradientCheck();
    adamCheck();
    learnXor();
}
} // namespace

TEST_MAIN(run)
