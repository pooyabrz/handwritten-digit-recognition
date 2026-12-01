#include "ImageProcessor.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace hdr {
namespace {

constexpr std::size_t MaxPixels = 16U * 1024U * 1024U;
constexpr std::uintmax_t MaxFileBytes = 128U * 1024U * 1024U;

class PgmReader {
public:
    explicit PgmReader(const std::filesystem::path& path) {
        if (std::filesystem::file_size(path) > MaxFileBytes) {
            throw std::runtime_error("PGM file exceeds the 128 MiB input limit.");
        }
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open PGM image: " + path.string());
        bytes = std::vector<unsigned char>(std::istreambuf_iterator<char>(in), {});
        if (in.bad()) throw std::runtime_error("Failed to read PGM image.");
    }

    void skip() {
        while (position < bytes.size()) {
            if (std::isspace(bytes[position])) {
                ++position;
            } else if (bytes[position] == '#') {
                while (position < bytes.size() && bytes[position] != '\n' && bytes[position] != '\r') {
                    ++position;
                }
            } else {
                break;
            }
        }
    }

    std::string token() {
        skip();
        const auto start = position;
        while (position < bytes.size() && !std::isspace(bytes[position]) && bytes[position] != '#') {
            if (position - start >= 32) throw std::runtime_error("PGM token is too long.");
            ++position;
        }
        if (start == position) throw std::runtime_error("Truncated PGM header or pixels.");
        return std::string(bytes.begin() + static_cast<std::ptrdiff_t>(start),
                           bytes.begin() + static_cast<std::ptrdiff_t>(position));
    }

    unsigned number() {
        const auto value = token();
        unsigned result = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
            throw std::runtime_error("PGM dimensions, maxval and samples must be unsigned decimal integers.");
        }
        return result;
    }

    std::vector<unsigned char> bytes;
    std::size_t position = 0;
};

void validateImage(const GrayImage& image) {
    if (image.width == 0 || image.height == 0 || image.width > 4096 || image.height > 4096 ||
        image.width > MaxPixels / image.height || image.pixels.size() != image.width * image.height) {
        throw std::invalid_argument("Image dimensions must be in [1, 4096] with a matching pixel count.");
    }
    for (const auto value : image.pixels) {
        if (!std::isfinite(value) || value < 0 || value > 1) {
            throw std::invalid_argument("Image intensities must be finite values in [0, 1].");
        }
    }
}

std::vector<float> resize(const std::vector<float>& pixels, std::size_t width,
                           std::size_t height, std::size_t newWidth, std::size_t newHeight) {
    std::vector<float> result(newWidth * newHeight);
    for (std::size_t y = 0; y < newHeight; ++y) {
        const double sy = std::clamp((static_cast<double>(y) + 0.5) *
                                    static_cast<double>(height) / static_cast<double>(newHeight) - 0.5,
                                    0.0, static_cast<double>(height - 1));
        const auto y0 = static_cast<std::size_t>(sy);
        const auto y1 = std::min(y0 + 1, height - 1);
        const auto fy = static_cast<float>(sy - static_cast<double>(y0));
        for (std::size_t x = 0; x < newWidth; ++x) {
            const double sx = std::clamp((static_cast<double>(x) + 0.5) *
                                        static_cast<double>(width) / static_cast<double>(newWidth) - 0.5,
                                        0.0, static_cast<double>(width - 1));
            const auto x0 = static_cast<std::size_t>(sx);
            const auto x1 = std::min(x0 + 1, width - 1);
            const auto fx = static_cast<float>(sx - static_cast<double>(x0));
            const float top = pixels[y0 * width + x0] * (1 - fx) + pixels[y0 * width + x1] * fx;
            const float bottom = pixels[y1 * width + x0] * (1 - fx) + pixels[y1 * width + x1] * fx;
            result[y * newWidth + x] = top * (1 - fy) + bottom * fy;
        }
    }
    return result;
}

float sampleZeroPadded(const Input& image, double x, double y) {
    const auto x0 = static_cast<int>(std::floor(x));
    const auto y0 = static_cast<int>(std::floor(y));
    const auto fx = static_cast<float>(x - x0);
    const auto fy = static_cast<float>(y - y0);
    const auto at = [&](int px, int py) {
        return px < 0 || py < 0 || px >= 28 || py >= 28 ? 0.0F :
            image[static_cast<std::size_t>(py) * ImageWidth + static_cast<std::size_t>(px)];
    };
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) +
           (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
}

} // namespace

GrayImage ImageProcessor::loadPgm(const std::filesystem::path& path) {
    PgmReader reader(path);
    const auto magic = reader.token();
    if (magic != "P2" && magic != "P5") {
        throw std::runtime_error("Unsupported image format. Use a P2 or P5 grayscale PGM file.");
    }
    GrayImage image;
    image.width = reader.number();
    image.height = reader.number();
    const auto maxValue = reader.number();
    if (image.width == 0 || image.height == 0 || image.width > 4096 || image.height > 4096 ||
        image.width > MaxPixels / image.height || maxValue == 0 || maxValue > 65535) {
        throw std::runtime_error("Invalid PGM dimensions or maxval (valid maxval: 1..65535).");
    }
    const auto count = image.width * image.height;
    image.pixels.resize(count);
    if (magic == "P2") {
        for (auto& pixel : image.pixels) {
            const auto value = reader.number();
            if (value > maxValue) throw std::runtime_error("PGM sample exceeds maxval.");
            pixel = static_cast<float>(value) / static_cast<float>(maxValue);
        }
        reader.skip();
        if (reader.position != reader.bytes.size()) throw std::runtime_error("Unexpected extra PGM pixels or data.");
    } else {
        const std::size_t bytesPerPixel = maxValue < 256 ? 1 : 2;
        const auto expected = count * bytesPerPixel;
        if (reader.position >= reader.bytes.size() || !std::isspace(reader.bytes[reader.position])) {
            throw std::runtime_error("P5 maxval must be followed by one whitespace separator.");
        }
        const auto separator = reader.bytes[reader.position++];
        // Accept common CRLF headers only when the exact raster length proves
        // the LF is a header byte. Never skip arbitrary binary whitespace.
        if (separator == '\r' && reader.position < reader.bytes.size() &&
            reader.bytes[reader.position] == '\n' &&
            reader.bytes.size() - reader.position == expected + 1) {
            ++reader.position;
        }
        if (reader.bytes.size() - reader.position != expected) {
            throw std::runtime_error("P5 raster size does not match its dimensions.");
        }
        for (auto& pixel : image.pixels) {
            unsigned value = reader.bytes[reader.position++];
            if (bytesPerPixel == 2) value = value * 256U + reader.bytes[reader.position++];
            if (value > maxValue) throw std::runtime_error("PGM sample exceeds maxval.");
            pixel = static_cast<float>(value) / static_cast<float>(maxValue);
        }
    }
    return image;
}

Input ImageProcessor::preprocess(const GrayImage& image, const PreprocessOptions& options) {
    validateImage(image);
    auto pixels = image.pixels;
    bool invert = options.polarity == Polarity::DarkOnLight;
    if (options.polarity == Polarity::Auto) {
        double borderSum = 0;
        std::size_t borderCount = 0;
        for (std::size_t y = 0; y < image.height; ++y) {
            for (std::size_t x = 0; x < image.width; ++x) {
                if (x == 0 || y == 0 || x + 1 == image.width || y + 1 == image.height) {
                    borderSum += pixels[y * image.width + x];
                    ++borderCount;
                }
            }
        }
        invert = borderSum / static_cast<double>(borderCount) > 0.5;
    }
    if (invert) for (auto& pixel : pixels) pixel = 1.0F - pixel;
    if (*std::max_element(pixels.begin(), pixels.end()) <= 1e-6F) {
        throw std::runtime_error("The input image is blank after polarity correction.");
    }

    Input result{};
    if (!options.fit) {
        const auto resized = resize(pixels, image.width, image.height, ImageWidth, ImageHeight);
        std::copy(resized.begin(), resized.end(), result.begin());
        return result;
    }

    std::size_t left = image.width, right = 0, top = image.height, bottom = 0;
    bool found = false;
    for (std::size_t y = 0; y < image.height; ++y) {
        for (std::size_t x = 0; x < image.width; ++x) {
            if (pixels[y * image.width + x] > 0.1F) {
                left = std::min(left, x); right = std::max(right, x);
                top = std::min(top, y); bottom = std::max(bottom, y);
                found = true;
            }
        }
    }
    if (!found) throw std::runtime_error("No digit above the --fit intensity threshold (0.1).");
    const auto width = right - left + 1;
    const auto height = bottom - top + 1;
    std::vector<float> cropped(width * height);
    for (std::size_t y = 0; y < height; ++y) {
        std::copy_n(pixels.begin() + static_cast<std::ptrdiff_t>((y + top) * image.width + left),
                    width, cropped.begin() + static_cast<std::ptrdiff_t>(y * width));
    }
    const double scale = 20.0 / static_cast<double>(std::max(width, height));
    const auto newWidth = std::max<std::size_t>(1, static_cast<std::size_t>(std::lround(static_cast<double>(width) * scale)));
    const auto newHeight = std::max<std::size_t>(1, static_cast<std::size_t>(std::lround(static_cast<double>(height) * scale)));
    const auto resized = resize(cropped, width, height, newWidth, newHeight);
    const auto offsetX = (ImageWidth - newWidth) / 2;
    const auto offsetY = (ImageHeight - newHeight) / 2;
    for (std::size_t y = 0; y < newHeight; ++y) {
        for (std::size_t x = 0; x < newWidth; ++x) result[(y + offsetY) * ImageWidth + x + offsetX] = resized[y * newWidth + x];
    }
    double mass = 0, massX = 0, massY = 0;
    for (std::size_t y = 0; y < ImageHeight; ++y) {
        for (std::size_t x = 0; x < ImageWidth; ++x) {
            const double value = result[y * ImageWidth + x];
            mass += value;
            massX += static_cast<double>(x) * value;
            massY += static_cast<double>(y) * value;
        }
    }
    if (mass <= 0) throw std::runtime_error("The digit disappeared during resizing; try a thicker stroke.");
    const double shiftX = 13.5 - massX / mass;
    const double shiftY = 13.5 - massY / mass;
    const Input centered = result;
    for (std::size_t y = 0; y < ImageHeight; ++y) {
        for (std::size_t x = 0; x < ImageWidth; ++x) {
            result[y * ImageWidth + x] = sampleZeroPadded(centered, static_cast<double>(x) - shiftX,
                                                        static_cast<double>(y) - shiftY);
        }
    }
    return result;
}

Input ImageProcessor::loadInput(const std::filesystem::path& path, const PreprocessOptions& options) {
    return preprocess(loadPgm(path), options);
}

void ImageProcessor::savePgm(const Input& pixels, const std::filesystem::path& path) {
    for (const auto value : pixels) {
        if (!std::isfinite(value) || value < 0 || value > 1) throw std::invalid_argument("PGM output intensities must be in [0, 1].");
    }
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot create PGM image: " + path.string());
    out << "P5\n28 28\n255\n";
    for (const auto value : pixels) out.put(static_cast<char>(std::lround(value * 255.0F)));
    out.close();
    if (!out) throw std::runtime_error("Failed to write PGM image: " + path.string());
}

} // namespace hdr
