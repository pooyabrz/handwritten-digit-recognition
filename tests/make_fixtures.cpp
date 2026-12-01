#include "ModelManager.h"
#include "TestSupport.h"

int main(int argc, char* argv[]) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: make_fixtures DIRECTORY");
        const std::filesystem::path path(argv[1]);
        std::filesystem::create_directories(path);
        std::vector<std::uint8_t> pixels(30 * hdr::InputSize, 0), labels;
        for (std::size_t sample = 0; sample < 30; ++sample) {
            const auto digit = static_cast<std::uint8_t>(sample % 10);
            labels.push_back(digit);
            pixels[sample * hdr::InputSize + 200 + digit] = 255;
        }
        test::idx(path / "images.idx", path / "labels.idx", pixels, labels);
        hdr::NeuralNetwork model({784, 10});
        std::vector<float> parameters(model.parameterCount(), 0);
        parameters[784 * 10 + 7] = 5;
        model.setParameters(parameters);
        hdr::ModelManager::save(model, path / "fixture.hdr");
        test::writeText(path / "exit.txt", "4\n");
        test::writeText(path / "bad.pgm", "P2\n1 1\n255\n999\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
