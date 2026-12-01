#include "Trainer.h"
#include "Evaluation.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <ostream>
#include <random>
#include <stdexcept>

namespace hdr {

TrainingResult train(NeuralNetwork& network, const Dataset& data,
                     const TrainingOptions& options, std::ostream& progress,
                     const std::filesystem::path& csvPath) {
    requireDigitArchitecture(network);
    if (options.epochs == 0 || options.epochs > 10000 || options.batchSize == 0 || options.batchSize > 4096 ||
        !std::isfinite(options.learningRate) || options.learningRate <= 0 ||
        !std::isfinite(options.validationSplit) || options.validationSplit < 0 || options.validationSplit >= 1) {
        throw std::invalid_argument("Invalid epochs, batch size, learning rate, or validation split.");
    }
    if (options.validationSplit > 0 && data.size() < 2) {
        throw std::invalid_argument("A validation split requires at least two samples.");
    }
    std::mt19937 random(options.seed);
    std::vector<std::size_t> indices(data.size());
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    std::shuffle(indices.begin(), indices.end(), random);
    const std::size_t validationCount = options.validationSplit == 0 ? 0 :
        std::min(data.size() - 1, std::max<std::size_t>(1, static_cast<std::size_t>(
            static_cast<double>(data.size()) * options.validationSplit)));
    const auto split = indices.end() - static_cast<std::ptrdiff_t>(validationCount);
    std::vector<std::size_t> trainingIndices(indices.begin(), split);
    const std::vector<std::size_t> validationIndices(split, indices.end());

    std::ofstream csv;
    if (!csvPath.empty()) {
        if (!csvPath.parent_path().empty()) std::filesystem::create_directories(csvPath.parent_path());
        csv.open(csvPath);
        if (!csv) throw std::runtime_error("Cannot create training CSV: " + csvPath.string());
        csv << "epoch,training_loss,training_accuracy,validation_loss,validation_accuracy,seconds\n";
        csv << std::setprecision(10);
    }
    progress << "Training samples: " << trainingIndices.size()
             << "; validation samples: " << validationIndices.size() << '\n'
             << "Training metrics are accumulated before each mini-batch update.\n";
    TrainingResult result;
    result.trainingSamples = trainingIndices.size();
    result.validationSamples = validationCount;
    double bestAccuracy = -1;
    double bestLoss = std::numeric_limits<double>::infinity();
    std::vector<float> bestParameters;
    std::vector<float> batchInputs;
    std::vector<std::uint8_t> batchLabels;
    batchInputs.reserve(options.batchSize * InputSize);
    batchLabels.reserve(options.batchSize);

    for (std::size_t epoch = 1; epoch <= options.epochs; ++epoch) {
        const auto start = std::chrono::steady_clock::now();
        std::shuffle(trainingIndices.begin(), trainingIndices.end(), random);
        double lossSum = 0;
        std::size_t correct = 0;
        for (std::size_t first = 0; first < trainingIndices.size(); first += options.batchSize) {
            const auto last = std::min(first + options.batchSize, trainingIndices.size());
            batchInputs.clear();
            batchLabels.clear();
            for (std::size_t s = first; s < last; ++s) {
                const auto index = trainingIndices[s];
                const auto image = data.input(index);
                batchInputs.insert(batchInputs.end(), image.begin(), image.end());
                batchLabels.push_back(data.label(index));
            }
            const auto metrics = network.trainBatch(batchInputs, batchLabels, options.learningRate);
            lossSum += metrics.loss * static_cast<double>(batchLabels.size());
            correct += metrics.correct;
        }
        EpochMetrics metrics;
        metrics.epoch = epoch;
        metrics.trainingLoss = lossSum / static_cast<double>(trainingIndices.size());
        metrics.trainingAccuracy = static_cast<double>(correct) / static_cast<double>(trainingIndices.size());
        if (validationCount != 0) {
            const auto validation = evaluate(network, data, validationIndices);
            metrics.validationLoss = validation.loss;
            metrics.validationAccuracy = validation.accuracy();
            if (validation.accuracy() > bestAccuracy ||
                (validation.accuracy() == bestAccuracy && validation.loss < bestLoss)) {
                bestAccuracy = validation.accuracy();
                bestLoss = validation.loss;
                bestParameters = network.parameters();
                result.selectedEpoch = epoch;
            }
        } else {
            result.selectedEpoch = epoch;
        }
        metrics.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        result.history.push_back(metrics);
        progress << std::fixed << std::setprecision(4)
                 << "Epoch " << epoch << '/' << options.epochs
                 << " | loss " << metrics.trainingLoss
                 << " | accuracy " << metrics.trainingAccuracy * 100.0 << '%';
        if (validationCount != 0) progress << " | val_loss " << metrics.validationLoss
                                          << " | val_accuracy " << metrics.validationAccuracy * 100.0 << '%';
        progress << std::setprecision(2) << " | " << metrics.seconds << " s\n" << std::flush;
        if (csv.is_open()) {
            csv << epoch << ',' << metrics.trainingLoss << ',' << metrics.trainingAccuracy << ',';
            if (validationCount != 0) csv << metrics.validationLoss << ',' << metrics.validationAccuracy;
            else csv << ',';
            csv << ',' << metrics.seconds << '\n' << std::flush;
            if (!csv) throw std::runtime_error("Failed to write training CSV.");
        }
    }
    if (validationCount != 0) {
        network.setParameters(bestParameters);
        progress << "Restored epoch " << result.selectedEpoch << " with the best validation accuracy.\n";
    }
    if (csv.is_open()) {
        csv.close();
        if (!csv) throw std::runtime_error("Failed to close training CSV.");
    }
    return result;
}

} // namespace hdr
