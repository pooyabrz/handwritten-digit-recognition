#include "ModelManager.h"
#include "TestSupport.h"

#include <cstring>
#include <iterator>
#include <limits>

namespace {
using Bytes = std::vector<unsigned char>;

Bytes read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return Bytes(std::istreambuf_iterator<char>(in), {});
}

void put32(Bytes& bytes, std::size_t offset, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) bytes.at(offset + i) = static_cast<unsigned char>(value >> (8U * i));
}

void checksum(Bytes& bytes) {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 24; i < bytes.size(); ++i) {
        crc ^= bytes[i];
        for (unsigned j = 0; j < 8; ++j) crc = (crc >> 1U) ^ ((crc & 1U) != 0 ? 0xEDB88320U : 0U);
    }
    put32(bytes, 20, ~crc);
}

void run() {
    test::TemporaryDirectory temporary;
    const auto path = temporary.path / "model.hdr";
    hdr::NeuralNetwork network({3, 5, 2}, 10);
    network.trainBatch({1, 0, 0.5F}, {1}, 0.001F);
    hdr::ModelManager::save(network, path);
    const auto loaded = hdr::ModelManager::load(path);
    CHECK(loaded.architecture() == network.architecture());
    CHECK(loaded.parameters() == network.parameters());
    CHECK(loaded.optimizerSteps() == 0);
    CHECK(loaded.predict(std::vector<float>{1, 0, 0.5F}).probabilities ==
          network.predict(std::vector<float>{1, 0, 0.5F}).probabilities);
    hdr::ModelManager::save(network, path); // Replacing an existing model must work.
    const auto valid = read(path);
    CHECK(valid.size() == 24 + 4 + 3 * 4 + 8 + network.parameterCount() * 4);
    auto broken = valid;
    broken.back() ^= 1U;
    test::write(path, broken);
    THROWS(hdr::ModelManager::load(path));
    broken = valid; broken.resize(broken.size() - 1);
    test::write(path, broken); THROWS(hdr::ModelManager::load(path));
    broken = valid; broken.push_back(0);
    test::write(path, broken); THROWS(hdr::ModelManager::load(path));
    broken = valid; broken[0] = 'X';
    test::write(path, broken); THROWS(hdr::ModelManager::load(path));
    broken = valid; put32(broken, 8, 999);
    test::write(path, broken); THROWS(hdr::ModelManager::load(path));

    // Recompute CRC so these exercise structural checks beyond corruption detection.
    broken = valid; put32(broken, 24, 999); checksum(broken);
    test::write(path, broken); THROWS(hdr::ModelManager::load(path));
    broken = valid; put32(broken, 28, 0); checksum(broken);
    test::write(path, broken); THROWS(hdr::ModelManager::load(path));
    broken = valid; put32(broken, 24 + 4 + 3 * 4, 1); checksum(broken);
    test::write(path, broken); THROWS(hdr::ModelManager::load(path));
    broken = valid; put32(broken, 24 + 4 + 3 * 4 + 8, 0x7FC00000U); checksum(broken);
    test::write(path, broken); THROWS(hdr::ModelManager::load(path));
    test::writeText(path, "HDR"); THROWS(hdr::ModelManager::load(path));
    THROWS(hdr::ModelManager::save(network, temporary.path));
}
} // namespace

TEST_MAIN(run)
