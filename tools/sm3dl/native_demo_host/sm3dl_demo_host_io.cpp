#include "sm3dl_demo_host_io.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

void WriteJsonFile(const std::filesystem::path& path, const nlohmann::json& data) {
    if (path.empty()) {
        return;
    }
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    std::ofstream file(path);
    if (!file) {
        throw std::runtime_error("could not write JSON file: " + path.string());
    }
    file << data.dump(2) << "\n";
}

namespace {

void WriteLe16(std::ofstream& file, uint16_t value) {
    const char bytes[2] = {
        static_cast<char>(value & 0xff),
        static_cast<char>((value >> 8) & 0xff),
    };
    file.write(bytes, sizeof(bytes));
}

void WriteLe32(std::ofstream& file, uint32_t value) {
    const char bytes[4] = {
        static_cast<char>(value & 0xff),
        static_cast<char>((value >> 8) & 0xff),
        static_cast<char>((value >> 16) & 0xff),
        static_cast<char>((value >> 24) & 0xff),
    };
    file.write(bytes, sizeof(bytes));
}

uint8_t ExpandRgba5551Channel(uint16_t value) {
    const uint8_t v = static_cast<uint8_t>(value & 0x1f);
    return static_cast<uint8_t>((v << 3) | (v >> 2));
}

// CRC-32 tables for slicing-by-8 (reflected polynomial 0xEDB88320, as zlib).
struct PngCrcTables {
    uint32_t Table[8][256];
};

constexpr PngCrcTables MakePngCrcTables() {
    PngCrcTables tables{};
    for (uint32_t n = 0; n < 256u; ++n) {
        uint32_t crc = n;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
        tables.Table[0][n] = crc;
    }
    for (uint32_t n = 0; n < 256u; ++n) {
        for (size_t k = 1; k < 8u; ++k) {
            const uint32_t previous = tables.Table[k - 1u][n];
            tables.Table[k][n] = (previous >> 8) ^ tables.Table[0][previous & 0xffu];
        }
    }
    return tables;
}

constexpr PngCrcTables kPngCrcTables = MakePngCrcTables();

void PutBe32(uint8_t*& out, uint32_t value) {
    out[0] = static_cast<uint8_t>(value >> 24);
    out[1] = static_cast<uint8_t>(value >> 16);
    out[2] = static_cast<uint8_t>(value >> 8);
    out[3] = static_cast<uint8_t>(value);
    out += 4;
}

} // namespace

uint32_t PngCrc32Update(uint32_t crc, const uint8_t* data, size_t size) {
    const auto& table = kPngCrcTables.Table;
    crc = ~crc;
    while (size >= 8u) {
        const uint32_t low = crc ^ (uint32_t{data[0]} | (uint32_t{data[1]} << 8) |
                                    (uint32_t{data[2]} << 16) | (uint32_t{data[3]} << 24));
        const uint32_t high = uint32_t{data[4]} | (uint32_t{data[5]} << 8) |
                              (uint32_t{data[6]} << 16) | (uint32_t{data[7]} << 24);
        crc = table[7][low & 0xffu] ^ table[6][(low >> 8) & 0xffu] ^
              table[5][(low >> 16) & 0xffu] ^ table[4][low >> 24] ^
              table[3][high & 0xffu] ^ table[2][(high >> 8) & 0xffu] ^
              table[1][(high >> 16) & 0xffu] ^ table[0][high >> 24];
        data += 8;
        size -= 8u;
    }
    for (; size != 0u; --size) {
        crc = (crc >> 8) ^ table[0][(crc ^ *data++) & 0xffu];
    }
    return ~crc;
}

uint32_t PngAdler32Update(uint32_t adler, const uint8_t* data, size_t size) {
    constexpr uint32_t kBase = 65521u;
    // zlib's NMAX: the most bytes summed before b can pass 32 bits (even
    // when a and b start at 0xffff), so one modulo per run instead of two
    // per byte.
    constexpr size_t kMaxRun = 5552u;
    uint32_t a = adler & 0xffffu;
    uint32_t b = adler >> 16;
    while (size != 0u) {
        size_t run = std::min(size, kMaxRun);
        size -= run;
        for (; run != 0u; --run) {
            a += *data++;
            b += a;
        }
        a %= kBase;
        b %= kBase;
    }
    return (b << 16) | a;
}

bool ScreenshotPathIsPng(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension == ".png";
}

// --screenshot runs on the render thread between two presents: with the
// bit-serial CRC and two modulos per byte, encoding one 1920x1080 picture
// took ~50 ms (3 refreshes; 4-5 with the readback and the write, at every
// run-ryujinx.sh --shots frame). Same bytes, in one pass into the final
// buffer: slicing-by-8 CRC-32 and one Adler-32 modulo per 5552 bytes.
std::vector<uint8_t> EncodePngFromRgb8(uint32_t width, uint32_t height, const std::vector<uint8_t>& rgb) {
    std::vector<uint8_t> png;
    const size_t rowBytes = static_cast<size_t>(width) * 3u;
    if (width == 0 || height == 0 || rgb.size() < rowBytes * height) {
        return png;
    }
    // Raw data: each row with filter 0 (None) in front, in zlib "stored"
    // blocks of up to 65535 bytes after the zlib header, then its Adler-32.
    constexpr size_t kStoredBlockBytes = 65535u;
    const size_t rawBytes = (rowBytes + 1u) * height;
    const size_t blocks = (rawBytes + kStoredBlockBytes - 1u) / kStoredBlockBytes;
    const size_t zlibBytes = 2u + blocks * 5u + rawBytes + 4u;
    if (zlibBytes > 0x7fffffffu) {
        return png; // over a PNG chunk's length
    }
    static constexpr uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    constexpr size_t kChunkOverhead = 12u; // length, type, CRC
    png.resize(sizeof(kSignature) + (kChunkOverhead + 13u) + (kChunkOverhead + zlibBytes) + kChunkOverhead);
    uint8_t* out = png.data();
    std::memcpy(out, kSignature, sizeof(kSignature));
    out += sizeof(kSignature);

    PutBe32(out, 13u);
    const uint8_t* const headerType = out;
    std::memcpy(out, "IHDR", 4u);
    out += 4;
    PutBe32(out, width);
    PutBe32(out, height);
    static constexpr uint8_t kHeaderTail[5] = {8, 2, 0, 0, 0}; // 8 bits, RGB, deflate, filter 0, no interlace
    std::memcpy(out, kHeaderTail, sizeof(kHeaderTail));
    out += sizeof(kHeaderTail);
    PutBe32(out, PngCrc32Update(0u, headerType, 4u + 13u));

    PutBe32(out, static_cast<uint32_t>(zlibBytes));
    const uint8_t* const dataType = out;
    std::memcpy(out, "IDAT", 4u);
    out += 4;
    *out++ = 0x78;
    *out++ = 0x01;
    size_t rawLeft = rawBytes;
    size_t blockLeft = 0u;
    uint32_t adler = 1u;
    const auto putRaw = [&](const uint8_t* source, size_t bytes) {
        while (bytes != 0u) {
            if (blockLeft == 0u) {
                blockLeft = std::min(kStoredBlockBytes, rawLeft);
                const auto length = static_cast<uint16_t>(blockLeft);
                *out++ = blockLeft == rawLeft ? 1u : 0u; // BFINAL, BTYPE 00
                *out++ = static_cast<uint8_t>(length);
                *out++ = static_cast<uint8_t>(length >> 8);
                *out++ = static_cast<uint8_t>(~length);
                *out++ = static_cast<uint8_t>((~length) >> 8);
            }
            const size_t take = std::min(bytes, blockLeft);
            std::memcpy(out, source, take);
            adler = PngAdler32Update(adler, source, take);
            out += take;
            source += take;
            bytes -= take;
            blockLeft -= take;
            rawLeft -= take;
        }
    };
    static constexpr uint8_t kFilterNone = 0u;
    for (uint32_t y = 0; y < height; ++y) {
        putRaw(&kFilterNone, 1u);
        putRaw(rgb.data() + static_cast<size_t>(y) * rowBytes, rowBytes);
    }
    PutBe32(out, adler);
    PutBe32(out, PngCrc32Update(0u, dataType, 4u + zlibBytes));

    PutBe32(out, 0u);
    const uint8_t* const endType = out;
    std::memcpy(out, "IEND", 4u);
    out += 4;
    PutBe32(out, PngCrc32Update(0u, endType, 4u));
    return png;
}

void WritePngFromRgb8Framebuffer(
    const std::filesystem::path& path,
    uint32_t width,
    uint32_t height,
    const std::vector<uint8_t>& rgb) {
    const auto png = EncodePngFromRgb8(width, height, rgb);
    if (path.empty() || png.empty()) {
        return;
    }
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not write PNG screenshot: " + path.string());
    }
    file.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
}

void WriteBmpFromRgb8Framebuffer(
    const std::filesystem::path& path,
    uint32_t width,
    uint32_t height,
    const std::vector<uint8_t>& rgb) {
    if (path.empty() || width == 0 || height == 0 || rgb.size() < static_cast<size_t>(width) * height * 3u) {
        return;
    }

    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    const uint32_t rowStride = ((width * 3u) + 3u) & ~3u;
    const uint32_t pixelDataSize = rowStride * height;
    const uint32_t fileHeaderSize = 14;
    const uint32_t dibHeaderSize = 40;
    const uint32_t pixelOffset = fileHeaderSize + dibHeaderSize;
    const uint32_t fileSize = pixelOffset + pixelDataSize;

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not write BMP screenshot: " + path.string());
    }

    file.put('B');
    file.put('M');
    WriteLe32(file, fileSize);
    WriteLe16(file, 0);
    WriteLe16(file, 0);
    WriteLe32(file, pixelOffset);
    WriteLe32(file, dibHeaderSize);
    WriteLe32(file, width);
    WriteLe32(file, height);
    WriteLe16(file, 1);
    WriteLe16(file, 24);
    WriteLe32(file, 0);
    WriteLe32(file, pixelDataSize);
    WriteLe32(file, 2835);
    WriteLe32(file, 2835);
    WriteLe32(file, 0);
    WriteLe32(file, 0);

    std::vector<uint8_t> row(rowStride, 0);
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t srcY = height - 1u - y;
        std::fill(row.begin(), row.end(), 0);
        for (uint32_t x = 0; x < width; ++x) {
            const size_t source = (static_cast<size_t>(srcY) * width + x) * 3u;
            const uint8_t r = rgb[source + 0u];
            const uint8_t g = rgb[source + 1u];
            const uint8_t b = rgb[source + 2u];
            row[x * 3u + 0u] = b;
            row[x * 3u + 1u] = g;
            row[x * 3u + 2u] = r;
        }
        file.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
}

void WriteBmpFromRgba5551Framebuffer(
    const std::filesystem::path& path,
    uint32_t width,
    uint32_t height,
    const std::vector<uint16_t>& rgba16) {
    if (rgba16.size() < static_cast<size_t>(width) * height) {
        return;
    }
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3u);
    for (size_t index = 0; index < static_cast<size_t>(width) * height; ++index) {
        rgb[index * 3u + 0u] = ExpandRgba5551Channel(rgba16[index] >> 11);
        rgb[index * 3u + 1u] = ExpandRgba5551Channel(rgba16[index] >> 6);
        rgb[index * 3u + 2u] = ExpandRgba5551Channel(rgba16[index] >> 1);
    }
    WriteBmpFromRgb8Framebuffer(path, width, height, rgb);
}

std::filesystem::path ScreenshotSequenceFramePath(const std::filesystem::path& path, uint32_t frameIndex) {
    std::ostringstream name;
    name << path.stem().string() << "_" << std::setw(6) << std::setfill('0') << frameIndex;
    const std::string extension = path.extension().empty() ? ".bmp" : path.extension().string();
    return path.parent_path() / (name.str() + extension);
}
