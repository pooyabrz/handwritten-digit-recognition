#include "ModelManager.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace hdr {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "The model format requires IEEE-754 binary32 floats.");
constexpr std::array<unsigned char, 8> Magic{'H', 'D', 'R', 'M', 'L', 'P', '\r', '\n'};
constexpr std::uint32_t Version = 1;
constexpr std::uintmax_t MaxFileSize = 64U * 1024U * 1024U;
using Bytes = std::vector<unsigned char>;

void append32(Bytes& bytes, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) bytes.push_back(static_cast<unsigned char>(value >> shift));
}
void append64(Bytes& bytes, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) bytes.push_back(static_cast<unsigned char>(value >> shift));
}

class Reader {
public:
    explicit Reader(const Bytes& data) : data_(data) {}
    std::uint32_t read32() { return static_cast<std::uint32_t>(read(4)); }
    std::uint64_t read64() { return read(8); }
    std::size_t position = 0;
private:
    const Bytes& data_;
    std::uint64_t read(unsigned count) {
        if (position > data_.size() || count > data_.size() - position) {
            throw std::runtime_error("Truncated model file.");
        }
        std::uint64_t result = 0;
        for (unsigned i = 0; i < count; ++i) result |= static_cast<std::uint64_t>(data_[position++]) << (8U * i);
        return result;
    }
};

std::uint32_t crc32(const Bytes& bytes) {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (const auto byte : bytes) {
        crc ^= byte;
        for (unsigned bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

std::filesystem::path temporaryPath(const std::filesystem::path& target, const char* suffix) {
    static std::atomic<unsigned long long> counter{0};
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    for (unsigned attempt = 0; attempt < 100; ++attempt) {
        auto candidate = target;
        candidate += std::string(suffix) + std::to_string(now) + "-" + std::to_string(counter++);
        if (!std::filesystem::exists(candidate)) return candidate;
    }
    throw std::runtime_error("Cannot find an unused temporary model path.");
}

struct RemoveOnExit {
    std::filesystem::path path;
    ~RemoveOnExit() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};

} // namespace

void ModelManager::save(const NeuralNetwork& model, const std::filesystem::path& path) {
    if (path.empty()) throw std::invalid_argument("Model output path cannot be empty.");
    if (std::filesystem::exists(path) && !std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Model output must be a regular file: " + path.string());
    }
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    Bytes payload;
    append32(payload, static_cast<std::uint32_t>(model.architecture().size()));
    for (const auto width : model.architecture()) append32(payload, static_cast<std::uint32_t>(width));
    const auto parameters = model.parameters();
    append64(payload, static_cast<std::uint64_t>(parameters.size()));
    for (const auto value : parameters) {
        if (!std::isfinite(value)) throw std::runtime_error("Cannot save non-finite parameters.");
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        append32(payload, bits);
    }
    Bytes header(Magic.begin(), Magic.end());
    append32(header, Version);
    append64(header, static_cast<std::uint64_t>(payload.size()));
    append32(header, crc32(payload));

    const auto temporary = temporaryPath(path, ".tmp-");
    RemoveOnExit cleanup{temporary};
    std::ofstream out(temporary, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot create model file: " + temporary.string());
    out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    out.close();
    if (!out) throw std::runtime_error("Failed to write model file.");

    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (!error) return; // Includes atomic replacement on platforms that support it.
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Cannot move model to destination: " + error.message());
    }
    // Windows may refuse to rename over an existing file. Preserve it until
    // replacement succeeds, and restore it if the second rename fails.
    const auto backup = temporaryPath(path, ".backup-");
    std::filesystem::rename(path, backup);
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::error_code restoreError;
        std::filesystem::rename(backup, path, restoreError);
        throw std::runtime_error("Cannot replace model: " + error.message() +
            (restoreError ? "; previous model remains at " + backup.string() : "; previous model restored"));
    }
    std::error_code ignored;
    std::filesystem::remove(backup, ignored);
}

NeuralNetwork ModelManager::load(const std::filesystem::path& path) {
    if (std::filesystem::file_size(path) > MaxFileSize) throw std::runtime_error("Model exceeds the 64 MiB limit.");
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open model: " + path.string());
    const Bytes bytes(std::istreambuf_iterator<char>(in), {});
    if (in.bad()) throw std::runtime_error("Failed to read model file.");
    if (bytes.size() < 24 || !std::equal(Magic.begin(), Magic.end(), bytes.begin())) {
        throw std::runtime_error("Invalid model signature or truncated header.");
    }
    Reader header(bytes);
    header.position = Magic.size();
    if (header.read32() != Version) throw std::runtime_error("Unsupported model format version.");
    const auto payloadSize = header.read64();
    const auto checksum = header.read32();
    if (payloadSize != bytes.size() - header.position) throw std::runtime_error("Invalid model payload length.");
    const Bytes payload(bytes.begin() + static_cast<std::ptrdiff_t>(header.position), bytes.end());
    if (crc32(payload) != checksum) throw std::runtime_error("Model CRC-32 checksum mismatch.");

    Reader reader(payload);
    const auto count = reader.read32();
    if (count < 2 || count > 8) throw std::runtime_error("Invalid model layer count.");
    std::vector<std::size_t> architecture(count);
    for (auto& width : architecture) width = reader.read32();
    // The constructor validates widths and bounds total allocation before use.
    NeuralNetwork model(architecture);
    const auto parameterCount = reader.read64();
    if (parameterCount != model.parameterCount() ||
        parameterCount * 4 != payload.size() - reader.position) {
        throw std::runtime_error("Model parameter count or data length is invalid.");
    }
    std::vector<float> parameters(static_cast<std::size_t>(parameterCount));
    for (auto& value : parameters) {
        const auto bits = reader.read32();
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value)) throw std::runtime_error("Model contains non-finite parameters.");
    }
    model.setParameters(parameters);
    return model;
}

} // namespace hdr
