#include "Dataset.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace hdr {
namespace {

std::uint32_t readBigEndian32(std::istream& in) {
    unsigned char bytes[4]{};
    if (!in.read(reinterpret_cast<char*>(bytes), 4)) {
        throw std::runtime_error("Truncated IDX header.");
    }
    return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
           (static_cast<std::uint32_t>(bytes[1]) << 16U) |
           (static_cast<std::uint32_t>(bytes[2]) << 8U) |
           static_cast<std::uint32_t>(bytes[3]);
}

void requireFileSize(const std::filesystem::path& path, std::uintmax_t expected) {
    if (std::filesystem::file_size(path) != expected) {
        throw std::runtime_error("IDX length does not match its header: " + path.string());
    }
}

} // namespace

Dataset Dataset::loadIdx(const std::filesystem::path& imagesPath,
                         const std::filesystem::path& labelsPath,
                         std::size_t limit) {
    std::ifstream images(imagesPath, std::ios::binary);
    std::ifstream labels(labelsPath, std::ios::binary);
    if (!images) throw std::runtime_error("Cannot open IDX images: " + imagesPath.string());
    if (!labels) throw std::runtime_error("Cannot open IDX labels: " + labelsPath.string());

    if (readBigEndian32(images) != 2051 || readBigEndian32(labels) != 2049) {
        throw std::runtime_error("Invalid IDX magic number. Use uncompressed MNIST IDX files, not .gz archives.");
    }
    const std::uint32_t count = readBigEndian32(images);
    const std::uint32_t labelCount = readBigEndian32(labels);
    const auto rows = readBigEndian32(images);
    const auto columns = readBigEndian32(images);
    if (count == 0 || count > 1000000 || count != labelCount) {
        throw std::runtime_error("IDX sample counts must match and be in [1, 1000000].");
    }
    if (rows != ImageHeight || columns != ImageWidth) {
        throw std::runtime_error("IDX images must be exactly 28 x 28 pixels.");
    }
    requireFileSize(imagesPath, 16 + static_cast<std::uintmax_t>(count) * InputSize);
    requireFileSize(labelsPath, 8 + static_cast<std::uintmax_t>(count));

    // Validate every label, even when only a prefix is requested.
    std::vector<std::uint8_t> labelData(count);
    if (!labels.read(reinterpret_cast<char*>(labelData.data()),
                     static_cast<std::streamsize>(labelData.size()))) {
        throw std::runtime_error("Truncated IDX labels.");
    }
    if (std::any_of(labelData.begin(), labelData.end(),
                    [](std::uint8_t value) { return value >= ClassCount; })) {
        throw std::runtime_error("IDX labels must be digits 0 through 9.");
    }
    const std::size_t loaded = limit == 0 ? count : std::min<std::size_t>(limit, count);
    std::vector<std::uint8_t> pixelData(loaded * InputSize);
    if (!images.read(reinterpret_cast<char*>(pixelData.data()),
                     static_cast<std::streamsize>(pixelData.size()))) {
        throw std::runtime_error("Truncated IDX pixels.");
    }
    labelData.resize(loaded);
    return Dataset(std::move(pixelData), std::move(labelData));
}

Dataset::Dataset(std::vector<std::uint8_t> pixels, std::vector<std::uint8_t> labels)
    : pixels_(std::move(pixels)), labels_(std::move(labels)) {
    if (labels_.empty() || labels_.size() > 1000000 ||
        pixels_.size() != labels_.size() * InputSize) {
        throw std::invalid_argument("Dataset requires one 784-byte image per label.");
    }
    for (const auto value : labels_) {
        if (value >= ClassCount) throw std::invalid_argument("Dataset label must be in [0, 9].");
    }
}

Input Dataset::input(std::size_t index) const {
    if (index >= size()) throw std::out_of_range("Dataset image index is out of range.");
    Input result{};
    const auto offset = index * InputSize;
    for (std::size_t i = 0; i < InputSize; ++i) {
        result[i] = static_cast<float>(pixels_[offset + i]) / 255.0F;
    }
    return result;
}

std::uint8_t Dataset::label(std::size_t index) const { return labels_.at(index); }

} // namespace hdr
