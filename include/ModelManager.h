#pragma once

#include "NeuralNetwork.h"

#include <filesystem>

namespace hdr {

class ModelManager {
public:
    // Versioned little-endian binary format with a CRC-32 payload checksum.
    // Saves architecture/parameters; Adam moments and shuffle state are not saved.
    static void save(const NeuralNetwork& model, const std::filesystem::path& path);
    static NeuralNetwork load(const std::filesystem::path& path);
};

} // namespace hdr
