#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace hdr {

inline constexpr std::size_t ImageWidth = 28;
inline constexpr std::size_t ImageHeight = 28;
inline constexpr std::size_t InputSize = ImageWidth * ImageHeight;
inline constexpr std::size_t ClassCount = 10;
using Input = std::array<float, InputSize>;

class Dataset {
public:
    // Files must be uncompressed IDX. limit == 0 loads every sample.
    static Dataset loadIdx(const std::filesystem::path& images,
                           const std::filesystem::path& labels,
                           std::size_t limit = 0);

    // Useful for small experiments and tests. Pixels are row-major bytes.
    Dataset(std::vector<std::uint8_t> pixels, std::vector<std::uint8_t> labels);

    std::size_t size() const noexcept { return labels_.size(); }
    Input input(std::size_t index) const;
    std::uint8_t label(std::size_t index) const;

private:
    std::vector<std::uint8_t> pixels_;
    std::vector<std::uint8_t> labels_;
};

} // namespace hdr
