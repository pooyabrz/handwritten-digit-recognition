#include "Evaluation.h"

#include <fstream>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <stdexcept>

namespace hdr {

void requireDigitArchitecture(const NeuralNetwork& network) {
    if (network.architecture().front() != InputSize || network.architecture().back() != ClassCount) {
        throw std::invalid_argument("Digit recognition requires 784 input neurons and 10 output neurons.");
    }
}

double EvaluationResult::accuracy() const noexcept {
    return samples == 0 ? 0.0 : static_cast<double>(correct) / static_cast<double>(samples);
}

EvaluationResult evaluate(const NeuralNetwork& network, const Dataset& data,
                          const std::vector<std::size_t>& indices) {
    requireDigitArchitecture(network);
    if (indices.empty()) throw std::invalid_argument("Evaluation requires at least one sample.");
    EvaluationResult result;
    result.samples = indices.size();
    for (const auto index : indices) {
        const auto image = data.input(index);
        const std::vector<float> input(image.begin(), image.end());
        const auto label = data.label(index);
        const auto prediction = network.predict(input);
        ++result.confusion[label][prediction.label];
        if (prediction.label == label) ++result.correct;
        result.loss += network.loss(input, label);
    }
    result.loss /= static_cast<double>(result.samples);
    return result;
}

EvaluationResult evaluate(const NeuralNetwork& network, const Dataset& data) {
    std::vector<std::size_t> indices(data.size());
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    return evaluate(network, data, indices);
}

void EvaluationResult::print(std::ostream& out) const {
    const auto flags = out.flags();
    const auto precision = out.precision();
    out << "Samples:   " << samples << '\n'
        << "Correct:   " << correct << '\n'
        << "Incorrect: " << samples - correct << '\n'
        << std::fixed << std::setprecision(2)
        << "Accuracy:  " << accuracy() * 100.0 << "%\n"
        << std::setprecision(6) << "Mean cross entropy: " << loss << "\n\n"
        << "Confusion matrix (rows = actual, columns = predicted)\n"
        << "actual/pred";
    for (std::size_t digit = 0; digit < ClassCount; ++digit) out << std::setw(7) << digit;
    out << '\n';
    for (std::size_t digit = 0; digit < ClassCount; ++digit) {
        out << std::setw(11) << digit;
        for (const auto count : confusion[digit]) out << std::setw(7) << count;
        out << '\n';
    }
    out.flags(flags);
    out.precision(precision);
}

void EvaluationResult::saveCsv(const std::filesystem::path& path) const {
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot create confusion matrix CSV: " + path.string());
    out << "actual/predicted";
    for (std::size_t i = 0; i < ClassCount; ++i) out << ',' << i;
    out << '\n';
    for (std::size_t i = 0; i < ClassCount; ++i) {
        out << i;
        for (const auto count : confusion[i]) out << ',' << count;
        out << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("Failed to write confusion matrix CSV.");
}

} // namespace hdr
