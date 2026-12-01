#include "Evaluation.h"
#include "ImageProcessor.h"
#include "NeuralNetwork.h"
#include "TestSupport.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <sstream>

namespace {

void binaryPgm(const std::filesystem::path& path, const std::string& header,
                const std::vector<unsigned char>& raster) {
    std::vector<unsigned char> bytes(header.begin(), header.end());
    bytes.insert(bytes.end(), raster.begin(), raster.end());
    test::write(path, bytes);
}

void run() {
    test::TemporaryDirectory temporary;
    const auto path = temporary.path / "digit.pgm";
    test::writeText(path, "P2\n# test comment\n2 2\n15\n0 15 # inline\n7 3\n");
    const auto image = hdr::ImageProcessor::loadPgm(path);
    CHECK(image.width == 2 && image.height == 2);
    NEAR(image.pixels[1], 1, 0);
    NEAR(image.pixels[2], 7.0 / 15.0, 1e-7);
    const auto resized = hdr::ImageProcessor::preprocess(image, {hdr::Polarity::LightOnDark, false});
    CHECK(resized.size() == 784);
    NEAR(resized.front(), 0, 0);
    NEAR(resized[27], 1, 0);
    NEAR(resized.back(), 3.0 / 15.0, 1e-7);

    binaryPgm(path, "P5\n3 2\n255\n", {10, 32, 35, 0, 255, 1});
    const auto binary = hdr::ImageProcessor::loadPgm(path);
    NEAR(binary.pixels[0], 10.0 / 255.0, 1e-7);
    NEAR(binary.pixels[1], 32.0 / 255.0, 1e-7);
    NEAR(binary.pixels[2], 35.0 / 255.0, 1e-7);
    binaryPgm(path, "P5\r\n2 1\r\n255\r\n", {10, 11});
    NEAR(hdr::ImageProcessor::loadPgm(path).pixels[0], 10.0 / 255.0, 1e-7);
    binaryPgm(path, "P5\n2 1\n255\r", {10, 11});
    NEAR(hdr::ImageProcessor::loadPgm(path).pixels[0], 10.0 / 255.0, 1e-7);
    binaryPgm(path, "P5\n2 1\n1023\n", {0x03, 0xFF, 0x02, 0x00});
    const auto deep = hdr::ImageProcessor::loadPgm(path);
    NEAR(deep.pixels[0], 1, 0);
    NEAR(deep.pixels[1], 512.0 / 1023.0, 1e-7);

    hdr::Input values{};
    values[100] = 1;
    values[101] = 128.0F / 255.0F;
    hdr::ImageProcessor::savePgm(values, path);
    const auto roundtrip = hdr::ImageProcessor::loadInput(path, {hdr::Polarity::LightOnDark, false});
    for (std::size_t i = 0; i < values.size(); ++i) NEAR(roundtrip[i], values[i], 1e-7);

    hdr::GrayImage custom{48, 64, std::vector<float>(48 * 64, 1)};
    for (std::size_t y = 8; y < 48; ++y) {
        for (std::size_t x = 5; x < 13; ++x) custom.pixels[y * 48 + x] = 0;
    }
    const auto fitted = hdr::ImageProcessor::preprocess(custom, {hdr::Polarity::Auto, true});
    double mass = 0, mx = 0, my = 0;
    for (std::size_t y = 0; y < 28; ++y) {
        for (std::size_t x = 0; x < 28; ++x) {
            const auto v = fitted[y * 28 + x];
            CHECK(v >= 0 && v <= 1);
            mass += v; mx += static_cast<double>(x) * v; my += static_cast<double>(y) * v;
        }
    }
    CHECK(mass > 0);
    NEAR(mx / mass, 13.5, 0.05);
    NEAR(my / mass, 13.5, 0.05);
    const auto explicitPolarity = hdr::ImageProcessor::preprocess(custom, {hdr::Polarity::DarkOnLight, true});
    CHECK(fitted == explicitPolarity);

    hdr::NeuralNetwork network({784, 10});
    auto params = std::vector<float>(network.parameterCount(), 0);
    params[784 * 10 + 7] = 5;
    network.setParameters(params);
    const auto prediction = network.predict(fitted);
    CHECK(prediction.label == 7);
    NEAR(prediction.confidence, std::exp(5.0) / (std::exp(5.0) + 9), 1e-6);
    const hdr::Dataset dataset(std::vector<std::uint8_t>(2 * 784, 0), {7, 2});
    const auto evaluation = hdr::evaluate(network, dataset);
    CHECK(evaluation.samples == 2 && evaluation.correct == 1);
    NEAR(evaluation.accuracy(), 0.5, 0);
    CHECK(evaluation.confusion[7][7] == 1 && evaluation.confusion[2][7] == 1);
    std::ostringstream printed;
    evaluation.print(printed);
    CHECK(printed.str().find("50.00%") != std::string::npos);
    evaluation.saveCsv(temporary.path / "confusion.csv");
    THROWS(hdr::evaluate(network, dataset, {}));

    THROWS(hdr::ImageProcessor::preprocess({28, 28, std::vector<float>(784, 0)}));
    THROWS(hdr::ImageProcessor::preprocess({28, 28, std::vector<float>(784, 1)}));
    THROWS(hdr::ImageProcessor::preprocess({0, 1, {}}));
    THROWS(hdr::ImageProcessor::preprocess({1, 1, {std::numeric_limits<float>::quiet_NaN()}}));
    for (const char* malformed : {
        "P6\n1 1\n255\n0", "P2\n0 1\n255\n0", "P2\n1 1\n0\n0",
        "P2\n1 1\n65536\n0", "P2\n1 1\n255\n256", "P2\n1 1\n255\n-1",
        "P2\n1 1\n255\n0 0", "P2\n1 1\n255\n", "P5\n2 2\n255\nx",
        "P2\n999999999999999999999999999999999999 1\n255\n0"}) {
        test::writeText(path, malformed);
        THROWS(hdr::ImageProcessor::loadPgm(path));
    }
}
} // namespace

TEST_MAIN(run)
