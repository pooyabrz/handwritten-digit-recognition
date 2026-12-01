#pragma once

#include "Dataset.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace test {

inline void require(bool condition, const char* expression, int line) {
    if (!condition) throw std::runtime_error("Line " + std::to_string(line) + ": " + expression);
}

inline void near(double actual, double expected, double tolerance, int line) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error("Line " + std::to_string(line) + ": " + std::to_string(actual) +
                                  " differs from " + std::to_string(expected));
    }
}

template <typename F> void throws(F function, int line) {
    try { function(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("Line " + std::to_string(line) + ": expected an exception.");
}

struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory() {
        static unsigned sequence = 0;
        path = std::filesystem::temp_directory_path() /
            ("hdr-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             "-" + std::to_string(sequence++));
        std::filesystem::create_directories(path);
    }
    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

inline void write(const std::filesystem::path& path, const std::vector<unsigned char>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) throw std::runtime_error("Failed to write test fixture.");
}

inline void writeText(const std::filesystem::path& path, const std::string& value) {
    write(path, std::vector<unsigned char>(value.begin(), value.end()));
}

inline void appendBE(std::vector<unsigned char>& bytes, std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) bytes.push_back(static_cast<unsigned char>(value >> shift));
}

inline void idx(const std::filesystem::path& images, const std::filesystem::path& labels,
                 const std::vector<std::uint8_t>& pixels, const std::vector<std::uint8_t>& values) {
    std::vector<unsigned char> imageBytes;
    appendBE(imageBytes, 2051);
    appendBE(imageBytes, static_cast<std::uint32_t>(values.size()));
    appendBE(imageBytes, 28); appendBE(imageBytes, 28);
    imageBytes.insert(imageBytes.end(), pixels.begin(), pixels.end());
    write(images, imageBytes);
    std::vector<unsigned char> labelBytes;
    appendBE(labelBytes, 2049);
    appendBE(labelBytes, static_cast<std::uint32_t>(values.size()));
    labelBytes.insert(labelBytes.end(), values.begin(), values.end());
    write(labels, labelBytes);
}

} // namespace test

#define CHECK(expression) test::require(static_cast<bool>(expression), #expression, __LINE__)
#define NEAR(actual, expected, tolerance) test::near(actual, expected, tolerance, __LINE__)
#define THROWS(...) test::throws([&] { (void)(__VA_ARGS__); }, __LINE__)
#define TEST_MAIN(body) int main() { try { body(); std::cout << "Passed\n"; return 0; } \
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; } }
