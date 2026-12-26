#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include <nlohmann/json_fwd.hpp>

void WriteJsonFile(const std::filesystem::path& path, const nlohmann::json& data);

// Rows of RGB bytes, top first.
void WriteBmpFromRgb8Framebuffer(
    const std::filesystem::path& path,
    uint32_t width,
    uint32_t height,
    const std::vector<uint8_t>& rgb);

// 8-bit RGB PNG (rows from top to bottom), without an external dependency:
// deflate in "stored" blocks (no compression). For diagnostic captures.
void WritePngFromRgb8Framebuffer(
    const std::filesystem::path& path,
    uint32_t width,
    uint32_t height,
    const std::vector<uint8_t>& rgb);

// Same bytes, in memory (tests).
std::vector<uint8_t> EncodePngFromRgb8(uint32_t width, uint32_t height,
                                       const std::vector<uint8_t>& rgb);

// The checksums of that encoder, continued over `size` more bytes (as zlib's
// crc32()/adler32(): start from 0 and 1).
uint32_t PngCrc32Update(uint32_t crc, const uint8_t* data, size_t size);
uint32_t PngAdler32Update(uint32_t adler, const uint8_t* data, size_t size);

// The path asks for PNG (.png extension, case-insensitive).
bool ScreenshotPathIsPng(const std::filesystem::path& path);

void WriteBmpFromRgba5551Framebuffer(
    const std::filesystem::path& path,
    uint32_t width,
    uint32_t height,
    const std::vector<uint16_t>& rgba16);

std::filesystem::path ScreenshotSequenceFramePath(const std::filesystem::path& path, uint32_t frameIndex);
