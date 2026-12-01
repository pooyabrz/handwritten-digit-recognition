#include "Dataset.h"
#include "Evaluation.h"
#include "ImageProcessor.h"
#include "ModelManager.h"
#include "NeuralNetwork.h"
#include "Trainer.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

class UsageError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void help() {
    std::cout << R"(Handwritten Digit Recognition 1.0.0 (C++17, standard library only)

Usage:
  digit_recognizer                         Interactive menu
  digit_recognizer train [options]         Train and save a model
  digit_recognizer predict --image FILE [options]
  digit_recognizer evaluate [options]      Evaluate a saved model
  digit_recognizer export [options]        Export an IDX sample as PGM
  digit_recognizer --help | --version

train:
  --images FILE          Default: data/train-images-idx3-ubyte
  --labels FILE          Default: data/train-labels-idx1-ubyte
  --model FILE           Default: models/trained_model.hdr
  --epochs N             Default: 10 (1..10000)
  --batch-size N         Default: 32 (1..4096)
  --learning-rate X      Default: 0.001 (finite, positive)
  --hidden N,N           Default: 128,64 (1..6 hidden layers)
  --seed N               Default: 42 (unsigned 32-bit integer)
  --validation-split X   Default: 0.1 (0 <= X < 1; 0 saves final epoch)
  --limit N              Default: 0 (all samples; positive N loads a prefix)
  --csv FILE             Default: reports/training.csv

predict:
  --image FILE           Required: single-digit P2/P5 PGM image
  --model FILE           Default: models/trained_model.hdr
  --polarity MODE        auto (default), light-on-dark, dark-on-light
  --fit                  Crop, fit in 20x20, and center; for custom drawings

evaluate:
  --images FILE          Default: data/t10k-images-idx3-ubyte
  --labels FILE          Default: data/t10k-labels-idx1-ubyte
  --model FILE           Default: models/trained_model.hdr
  --limit N              Default: 0 (all samples)
  --csv FILE             Default: reports/confusion_matrix.csv
  --report FILE          Default: reports/evaluation.txt

export:
  --images FILE          Default: data/t10k-images-idx3-ubyte
  --labels FILE          Default: data/t10k-labels-idx1-ubyte
  --index N              Default: 0 (zero-based sample index)
  --output FILE          Default: examples/mnist_sample.pgm

IDX files must be decompressed before use. Paths are relative to the current
working directory. Use an optimized Release build for training.
Exit codes: 0 = success, 1 = input/runtime failure, 2 = invalid command/options.
)";
}

class Options {
public:
    Options(const std::vector<std::string>& args, const std::set<std::string>& valued,
            const std::set<std::string>& flags = {}) {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto& key = args[i];
            if (values_.count(key) != 0) throw UsageError("Duplicate option: " + key);
            if (flags.count(key) != 0) {
                values_[key] = "true";
            } else if (valued.count(key) != 0) {
                if (i + 1 == args.size() || args[i + 1].rfind("--", 0) == 0) {
                    throw UsageError("Missing value for " + key);
                }
                values_[key] = args[++i];
                if (values_[key].empty()) throw UsageError("Empty value for " + key);
            } else {
                throw UsageError("Unknown option or extra argument: " + key);
            }
        }
    }
    std::string get(const std::string& key, const std::string& fallback) const {
        const auto value = values_.find(key);
        return value == values_.end() ? fallback : value->second;
    }
    bool has(const std::string& key) const { return values_.count(key) != 0; }
private:
    std::map<std::string, std::string> values_;
};

std::uint64_t integer(const std::string& text, const std::string& name, std::uint64_t maximum) {
    std::uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value > maximum) {
        throw UsageError("Invalid unsigned integer for " + name + ": " + text);
    }
    return value;
}

double real(const std::string& text, const std::string& name) {
    // Use the classic locale for portable CLI decimal parsing on all platforms.
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    double value = 0;
    input >> std::noskipws >> value;
    if (!input || input.peek() != std::char_traits<char>::eof() || !std::isfinite(value)) {
        throw UsageError("Invalid finite number for " + name + ": " + text);
    }
    return value;
}

std::vector<std::size_t> architecture(const std::string& hidden) {
    std::vector<std::size_t> widths{hdr::InputSize};
    std::size_t start = 0;
    while (true) {
        const auto end = hidden.find(',', start);
        const auto token = hidden.substr(start, end == std::string::npos ? end : end - start);
        const auto width = integer(token, "--hidden", 4096);
        if (width == 0 || widths.size() > 6) throw UsageError("Use 1..6 hidden layers with widths in [1, 4096].");
        widths.push_back(static_cast<std::size_t>(width));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    widths.push_back(hdr::ClassCount);
    return widths;
}

int run(const std::string& command, const std::vector<std::string>& args) {
    for (const auto& arg : args) {
        if (arg == "--help") { help(); return 0; }
    }
    if (command == "train") {
        const Options options(args, {"--images", "--labels", "--model", "--epochs", "--batch-size",
            "--learning-rate", "--hidden", "--seed", "--validation-split", "--limit", "--csv"});
        hdr::TrainingOptions training;
        training.epochs = static_cast<std::size_t>(integer(options.get("--epochs", "10"), "--epochs", 10000));
        training.batchSize = static_cast<std::size_t>(integer(options.get("--batch-size", "32"), "--batch-size", 4096));
        const double rate = real(options.get("--learning-rate", "0.001"), "--learning-rate");
        if (rate <= 0 || rate > std::numeric_limits<float>::max() || static_cast<float>(rate) == 0) {
            throw UsageError("Learning rate must be a finite positive float.");
        }
        training.learningRate = static_cast<float>(rate);
        training.seed = static_cast<std::uint32_t>(integer(options.get("--seed", "42"), "--seed",
                                                           std::numeric_limits<std::uint32_t>::max()));
        training.validationSplit = real(options.get("--validation-split", "0.1"), "--validation-split");
        if (training.epochs == 0 || training.batchSize == 0 || training.validationSplit < 0 || training.validationSplit >= 1) {
            throw UsageError("Epochs/batch size must be positive; validation split must be in [0, 1).");
        }
        hdr::NeuralNetwork network(architecture(options.get("--hidden", "128,64")), training.seed);
        const auto limit = static_cast<std::size_t>(integer(options.get("--limit", "0"), "--limit", 1000000));
        const auto data = hdr::Dataset::loadIdx(options.get("--images", "data/train-images-idx3-ubyte"),
                                               options.get("--labels", "data/train-labels-idx1-ubyte"), limit);
        std::cout << "Architecture:";
        for (const auto width : network.architecture()) std::cout << ' ' << width;
        std::cout << "\nParameters: " << network.parameterCount() << '\n';
        hdr::train(network, data, training, std::cout, options.get("--csv", "reports/training.csv"));
        const auto path = options.get("--model", "models/trained_model.hdr");
        hdr::ModelManager::save(network, path);
        std::cout << "Saved model: " << path << '\n';
        return 0;
    }
    if (command == "predict") {
        const Options options(args, {"--image", "--model", "--polarity"}, {"--fit"});
        if (!options.has("--image")) throw UsageError("predict requires --image FILE.");
        hdr::PreprocessOptions preprocessing;
        preprocessing.fit = options.has("--fit");
        const auto polarity = options.get("--polarity", "auto");
        if (polarity == "auto") preprocessing.polarity = hdr::Polarity::Auto;
        else if (polarity == "light-on-dark") preprocessing.polarity = hdr::Polarity::LightOnDark;
        else if (polarity == "dark-on-light") preprocessing.polarity = hdr::Polarity::DarkOnLight;
        else throw UsageError("--polarity must be auto, light-on-dark, or dark-on-light.");
        const auto network = hdr::ModelManager::load(options.get("--model", "models/trained_model.hdr"));
        hdr::requireDigitArchitecture(network);
        const auto imagePath = options.get("--image", "");
        const auto prediction = network.predict(hdr::ImageProcessor::loadInput(imagePath, preprocessing));
        std::cout << "Input image: " << imagePath << "\nPredicted digit: " << prediction.label
                  << std::fixed << std::setprecision(2) << "\nConfidence: " << prediction.confidence * 100.0F
                  << "%\n\nClass probabilities:\n";
        for (std::size_t digit = 0; digit < prediction.probabilities.size(); ++digit) {
            std::cout << digit << ": " << std::setw(6) << prediction.probabilities[digit] * 100.0F << "%\n";
        }
        return 0;
    }
    if (command == "evaluate") {
        const Options options(args, {"--images", "--labels", "--model", "--limit", "--csv", "--report"});
        const auto network = hdr::ModelManager::load(options.get("--model", "models/trained_model.hdr"));
        hdr::requireDigitArchitecture(network);
        const auto limit = static_cast<std::size_t>(integer(options.get("--limit", "0"), "--limit", 1000000));
        const auto data = hdr::Dataset::loadIdx(options.get("--images", "data/t10k-images-idx3-ubyte"),
                                               options.get("--labels", "data/t10k-labels-idx1-ubyte"), limit);
        const auto result = hdr::evaluate(network, data);
        result.print(std::cout);
        const auto csvPath = options.get("--csv", "reports/confusion_matrix.csv");
        result.saveCsv(csvPath);
        const std::filesystem::path reportPath = options.get("--report", "reports/evaluation.txt");
        if (!reportPath.parent_path().empty()) std::filesystem::create_directories(reportPath.parent_path());
        std::ofstream report(reportPath);
        if (!report) throw std::runtime_error("Cannot create evaluation report: " + reportPath.string());
        result.print(report);
        report.close();
        if (!report) throw std::runtime_error("Failed to write evaluation report.");
        std::cout << "\nSaved confusion matrix: " << csvPath << "\nSaved evaluation report: " << reportPath.string() << '\n';
        return 0;
    }
    if (command == "export") {
        const Options options(args, {"--images", "--labels", "--index", "--output"});
        const auto index = static_cast<std::size_t>(integer(options.get("--index", "0"), "--index", 999999));
        const auto data = hdr::Dataset::loadIdx(options.get("--images", "data/t10k-images-idx3-ubyte"),
                                               options.get("--labels", "data/t10k-labels-idx1-ubyte"), index + 1);
        if (index >= data.size()) throw UsageError("--index is outside this dataset.");
        const auto output = options.get("--output", "examples/mnist_sample.pgm");
        hdr::ImageProcessor::savePgm(data.input(index), output);
        std::cout << "Exported sample " << index << " (actual digit " << static_cast<unsigned>(data.label(index))
                  << ") to " << output << '\n';
        return 0;
    }
    throw UsageError("Unknown command: " + command);
}

std::string prompt(const std::string& label, const std::string& fallback) {
    std::cout << label << " [" << fallback << "]: " << std::flush;
    std::string value;
    if (!std::getline(std::cin, value)) throw std::runtime_error("Input closed.");
    return value.empty() ? fallback : value;
}

int menu() {
    while (std::cin) {
        std::cout << "\n=====================================\n"
                     " HANDWRITTEN DIGIT RECOGNITION\n"
                     "=====================================\n"
                     "1. Train Neural Network\n2. Predict Digit\n3. Evaluate Model\n4. Exit\n\nSelect an option: " << std::flush;
        std::string choice;
        if (!std::getline(std::cin, choice) || choice == "4") return 0;
        try {
            if (choice == "1") {
                std::vector<std::string> args;
                const auto add = [&](const std::string& key, const std::string& label, const std::string& fallback) {
                    args.push_back(key); args.push_back(prompt(label, fallback));
                };
                add("--images", "Training images", "data/train-images-idx3-ubyte");
                add("--labels", "Training labels", "data/train-labels-idx1-ubyte");
                add("--model", "Output model", "models/trained_model.hdr");
                add("--epochs", "Epochs", "10");
                add("--batch-size", "Batch size", "32");
                add("--learning-rate", "Learning rate", "0.001");
                run("train", args);
            } else if (choice == "2") {
                const auto model = prompt("Model", "models/trained_model.hdr");
                const auto image = prompt("PGM image", "examples/seven.pgm");
                std::vector<std::string> args{"--model", model, "--image", image};
                const auto fit = prompt("Fit/crop a custom drawing? y/N", "N");
                if (fit == "y" || fit == "Y") args.push_back("--fit");
                run("predict", args);
            } else if (choice == "3") {
                const auto model = prompt("Model", "models/trained_model.hdr");
                const auto images = prompt("Test images", "data/t10k-images-idx3-ubyte");
                const auto labels = prompt("Test labels", "data/t10k-labels-idx1-ubyte");
                run("evaluate", {"--model", model, "--images", images, "--labels", labels});
            } else {
                std::cout << "Enter 1, 2, 3, or 4.\n";
            }
        } catch (const std::exception& error) {
            std::cerr << "Error: " << error.what() << '\n';
        }
    }
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc == 1) return menu();
        const std::string command = argv[1];
        if (command == "--help" || command == "help") { help(); return 0; }
        if (command == "--version") { std::cout << "1.0.0\n"; return 0; }
        std::vector<std::string> args;
        for (int i = 2; i < argc; ++i) args.emplace_back(argv[i]);
        return run(command, args);
    } catch (const UsageError& error) {
        std::cerr << "Error: " << error.what() << "\nRun digit_recognizer --help for usage.\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
