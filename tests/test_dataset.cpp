#include "Dataset.h"
#include "TestSupport.h"

#include <algorithm>

namespace {
void run() {
    test::TemporaryDirectory temporary;
    const auto images = temporary.path / "images.idx";
    const auto labels = temporary.path / "labels.idx";
    std::vector<std::uint8_t> pixels(2 * hdr::InputSize, 0);
    pixels[0] = 255;
    pixels[783] = 128;
    pixels[784] = 64;
    test::idx(images, labels, pixels, {7, 2});
    const auto data = hdr::Dataset::loadIdx(images, labels);
    CHECK(data.size() == 2);
    CHECK(data.label(0) == 7);
    CHECK(data.label(1) == 2);
    CHECK(data.input(0).size() == 784);
    NEAR(data.input(0)[0], 1.0, 0);
    NEAR(data.input(0)[783], 128.0 / 255.0, 1e-7);
    NEAR(data.input(1)[0], 64.0 / 255.0, 1e-7);
    CHECK(hdr::Dataset::loadIdx(images, labels, 1).size() == 1);
    CHECK(hdr::Dataset::loadIdx(images, labels, 100).size() == 2);
    THROWS(data.input(2));
    THROWS(data.label(2));
    THROWS(hdr::Dataset({}, {}));
    THROWS(hdr::Dataset(std::vector<std::uint8_t>(784), {10}));
    THROWS(hdr::Dataset::loadIdx(temporary.path / "missing", labels));

    test::idx(images, labels, pixels, {7, 10});
    THROWS(hdr::Dataset::loadIdx(images, labels, 1)); // Invalid label outside loaded prefix.
    test::idx(images, labels, pixels, {7, 2});
    std::filesystem::resize_file(images, std::filesystem::file_size(images) - 1);
    THROWS(hdr::Dataset::loadIdx(images, labels));
    test::idx(images, labels, pixels, {7, 2});
    { std::ofstream out(labels, std::ios::binary | std::ios::app); out.put('x'); }
    THROWS(hdr::Dataset::loadIdx(images, labels));
    test::idx(images, labels, pixels, {7, 2});
    { std::fstream out(images, std::ios::binary | std::ios::in | std::ios::out); out.seekp(11); out.put(27); }
    THROWS(hdr::Dataset::loadIdx(images, labels));
    test::idx(images, labels, pixels, {7, 2});
    { std::fstream out(labels, std::ios::binary | std::ios::in | std::ios::out); out.seekp(7); out.put(1); }
    THROWS(hdr::Dataset::loadIdx(images, labels));
    test::writeText(images, "bad");
    THROWS(hdr::Dataset::loadIdx(images, labels));
}
} // namespace

TEST_MAIN(run)
