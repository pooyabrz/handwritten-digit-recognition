#pragma once

#include "Dataset.h"

#include <filesystem>
#include <vector>

namespace hdr {

struct GrayImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<float> pixels; // Row-major intensities in [0, 1].
};

enum class Polarity { Auto, LightOnDark, DarkOnLight };

struct PreprocessOptions {
    Polarity polarity = Polarity::Auto;
    bool fit = false;
};

class ImageProcessor {
public:
    // P2 (ASCII) and P5 (binary), including big-endian 16-bit P5 samples.
    static GrayImage loadPgm(const std::filesystem::path& path);
    // Resize to 28x28. fit additionally crops, preserves aspect ratio within
    // a 20x20 box, and centers the digit's intensity center of mass.
    static Input preprocess(const GrayImage& image,
                            const PreprocessOptions& options = {});
    static Input loadInput(const std::filesystem::path& path,
                           const PreprocessOptions& options = {});
    static void savePgm(const Input& pixels, const std::filesystem::path& path);
};

} // namespace hdr
