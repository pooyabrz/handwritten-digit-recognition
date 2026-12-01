#pragma once

#include "Dataset.h"
#include "NeuralNetwork.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <vector>

namespace hdr {

struct EvaluationResult {
    std::size_t samples = 0;
    std::size_t correct = 0;
    double loss = 0;
    // Rows: actual labels; columns: predicted labels.
    std::array<std::array<std::uint64_t, ClassCount>, ClassCount> confusion{};

    double accuracy() const noexcept;
    void print(std::ostream& out) const;
    void saveCsv(const std::filesystem::path& path) const;
};

EvaluationResult evaluate(const NeuralNetwork& network, const Dataset& data);
EvaluationResult evaluate(const NeuralNetwork& network, const Dataset& data,
                          const std::vector<std::size_t>& indices);
void requireDigitArchitecture(const NeuralNetwork& network);

} // namespace hdr
