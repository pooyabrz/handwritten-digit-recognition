#include "Evaluation.h"
#include "ModelManager.h"
#include "Trainer.h"
#include "TestSupport.h"

#include <algorithm>
#include <sstream>

namespace {

void run() {
    // Distinct synthetic patterns test the whole training pipeline, not MNIST accuracy.
    std::vector<std::uint8_t> pixels(100 * hdr::InputSize, 0), labels;
    for (std::size_t sample = 0; sample < 100; ++sample) {
        const auto digit = static_cast<std::uint8_t>(sample % 10);
        labels.push_back(digit);
        for (std::size_t offset = 0; offset < 8; ++offset) {
            pixels[sample * hdr::InputSize + static_cast<std::size_t>(digit) * 28 + offset + 5] = 255;
        }
    }
    const hdr::Dataset data(pixels, labels);
    hdr::NeuralNetwork model({784, 20, 10}, 19);
    hdr::TrainingOptions options;
    options.epochs = 20;
    options.batchSize = 13; // 80 training samples -> partial final batch.
    options.learningRate = 0.01F;
    options.validationSplit = 0.2;
    options.seed = 19;
    test::TemporaryDirectory temporary;
    std::ostringstream progress;
    const auto trained = hdr::train(model, data, options, progress, temporary.path / "training.csv");
    CHECK(trained.history.size() == options.epochs);
    CHECK(trained.trainingSamples == 80 && trained.validationSamples == 20);
    CHECK(trained.selectedEpoch >= 1 && trained.selectedEpoch <= options.epochs);
    CHECK(hdr::evaluate(model, data).accuracy() > 0.95);
    CHECK(trained.history.back().trainingLoss < trained.history.front().trainingLoss);
    const auto selected = trained.history[trained.selectedEpoch - 1].validationAccuracy;
    for (const auto& epoch : trained.history) CHECK(selected >= epoch.validationAccuracy);
    CHECK(std::filesystem::file_size(temporary.path / "training.csv") > 100);
    hdr::ModelManager::save(model, temporary.path / "trained.hdr");
    CHECK(hdr::evaluate(hdr::ModelManager::load(temporary.path / "trained.hdr"), data).correct == 100);

    // The final-epoch policy and a one-sample batch are both supported.
    options.validationSplit = 0;
    options.epochs = 1;
    options.batchSize = 1;
    const auto finalEpoch = hdr::train(model, data, options, progress);
    CHECK(finalEpoch.validationSamples == 0 && finalEpoch.selectedEpoch == 1);
    options.validationSplit = 1;
    THROWS(hdr::train(model, data, options, progress));
    options.validationSplit = 0.1;
    options.epochs = 0;
    THROWS(hdr::train(model, data, options, progress));
}
} // namespace

TEST_MAIN(run)
