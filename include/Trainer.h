#pragma once

#include "Dataset.h"
#include "NeuralNetwork.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <vector>

namespace hdr {

struct TrainingOptions {
    std::size_t epochs = 10;
    std::size_t batchSize = 32;
    float learningRate = 0.001F;
    std::uint32_t seed = 42;
    double validationSplit = 0.1;
};

struct EpochMetrics {
    std::size_t epoch = 0;
    double trainingLoss = 0;
    double trainingAccuracy = 0;
    double validationLoss = 0;
    double validationAccuracy = 0;
    double seconds = 0;
};

struct TrainingResult {
    std::vector<EpochMetrics> history;
    std::size_t trainingSamples = 0;
    std::size_t validationSamples = 0;
    std::size_t selectedEpoch = 0;
};

// Validation samples are held out of training. With a validation split, the
// best validation-accuracy epoch (then lowest loss) is restored before returning.
TrainingResult train(NeuralNetwork& network, const Dataset& data,
                     const TrainingOptions& options, std::ostream& progress,
                     const std::filesystem::path& csvPath = {});

} // namespace hdr
