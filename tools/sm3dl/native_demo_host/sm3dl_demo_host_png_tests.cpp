// PNG capture of the presented frame (--screenshot frame.png).
//
// The host only wrote BMP (RGBA5551 in the deterministic captures). To view the
// first image of another title (Super Mario 3D Land) the windowed executable
// writes 8-bit RGB PNG with no external dependency; this test decodes
// the generated PNG (zlib "stored", CRC and Adler-32) and compares the pixels.
//
// The encoder runs on the render thread at every --screenshot frame
// (run-ryujinx.sh --shots): its checksums are table/deferred-modulo now, and
// its bytes must stay those of the bit-serial reference below.
#include "sm3dl_demo_host_io.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

uint32_t Be32(const std::vector<uint8_t>& data, size_t offset) {
    return (uint32_t{data[offset]} << 24) | (uint32_t{data[offset + 1]} << 16) |
           (uint32_t{data[offset + 2]} << 8) | data[offset + 3];
}

uint32_t Crc32(const uint8_t* data, size_t size) {
    uint32_t crc = 0xffffffffu;
    for (size_t index = 0; index < size; ++index) {
        crc ^= data[index];
        for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return crc ^ 0xffffffffu;
}

void TestRoundTrip(uint32_t width, uint32_t height) {
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3u);
    for (size_t index = 0; index < rgb.size(); ++index) rgb[index] = static_cast<uint8_t>(index * 37u + 11u);
    const auto png = EncodePngFromRgb8(width, height, rgb);
    Require(png.size() > 8 && png[0] == 0x89 && png[1] == 'P' && png[2] == 'N' && png[3] == 'G',
            "PNG signature");
    // Walks the chunks and checks the CRC of each one.
    std::vector<uint8_t> zlib;
    size_t offset = 8;
    bool header = false, end = false;
    while (offset + 12 <= png.size()) {
        const uint32_t length = Be32(png, offset);
        const uint8_t* type = png.data() + offset + 4;
        Require(offset + 12 + length <= png.size(), "chunk past the end");
        Require(Crc32(type, length + 4u) == Be32(png, offset + 8 + length), "chunk CRC");
        const std::string name(reinterpret_cast<const char*>(type), 4);
        if (name == "IHDR") {
            header = Be32(png, offset + 8) == width && Be32(png, offset + 12) == height &&
                     png[offset + 16] == 8 && png[offset + 17] == 2;
        } else if (name == "IDAT") {
            zlib.insert(zlib.end(), type + 4, type + 4 + length);
        } else if (name == "IEND") {
            end = true;
        }
        offset += 12u + length;
    }
    Require(header && end && offset == png.size(), "IHDR/IEND");
    // zlib: stored blocks.
    Require(zlib.size() >= 6 && zlib[0] == 0x78 && ((zlib[0] << 8) | zlib[1]) % 31 == 0, "zlib header");
    std::vector<uint8_t> raw;
    size_t at = 2;
    for (;;) {
        Require(at + 5 <= zlib.size(), "stored block header");
        const bool last = (zlib[at] & 1u) != 0;
        Require((zlib[at] & 6u) == 0, "only stored blocks");
        const uint16_t len = static_cast<uint16_t>(zlib[at + 1] | (zlib[at + 2] << 8));
        const uint16_t nlen = static_cast<uint16_t>(zlib[at + 3] | (zlib[at + 4] << 8));
        Require(static_cast<uint16_t>(~len) == nlen, "stored block NLEN");
        raw.insert(raw.end(), zlib.begin() + static_cast<std::ptrdiff_t>(at + 5),
                   zlib.begin() + static_cast<std::ptrdiff_t>(at + 5 + len));
        at += 5u + len;
        if (last) break;
    }
    uint32_t a = 1, b = 0;
    for (const uint8_t value : raw) { a = (a + value) % 65521u; b = (b + a) % 65521u; }
    Require(at + 4 == zlib.size() && Be32(zlib, at) == ((b << 16) | a), "Adler-32");
    Require(raw.size() == (static_cast<size_t>(width) * 3u + 1u) * height, "raw size");
    for (uint32_t y = 0; y < height; ++y) {
        const size_t row = y * (static_cast<size_t>(width) * 3u + 1u);
        Require(raw[row] == 0, "filter byte");
        for (size_t x = 0; x < static_cast<size_t>(width) * 3u; ++x)
            Require(raw[row + 1 + x] == rgb[y * static_cast<size_t>(width) * 3u + x], "pixel differs");
    }
}

// The encoder before the table CRC (bit-serial CRC-32, two modulos per byte
// in Adler-32, raw/zlib/png copies): the reference for byte identity.
void ReferenceBe32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value >> 24));
    out.push_back(static_cast<uint8_t>(value >> 16));
    out.push_back(static_cast<uint8_t>(value >> 8));
    out.push_back(static_cast<uint8_t>(value));
}

void ReferenceChunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& data) {
    ReferenceBe32(out, static_cast<uint32_t>(data.size()));
    const size_t typeOffset = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    ReferenceBe32(out, Crc32(out.data() + typeOffset, data.size() + 4u));
}

std::vector<uint8_t> ReferenceEncode(uint32_t width, uint32_t height, const std::vector<uint8_t>& rgb) {
    std::vector<uint8_t> raw;
    for (uint32_t y = 0; y < height; ++y) {
        raw.push_back(0);
        const auto* row = rgb.data() + static_cast<size_t>(y) * width * 3u;
        raw.insert(raw.end(), row, row + static_cast<size_t>(width) * 3u);
    }
    std::vector<uint8_t> zlib{0x78, 0x01};
    size_t offset = 0;
    do {
        const size_t length = std::min<size_t>(65535u, raw.size() - offset);
        const bool last = offset + length == raw.size();
        zlib.push_back(last ? 1u : 0u);
        zlib.push_back(static_cast<uint8_t>(length));
        zlib.push_back(static_cast<uint8_t>(length >> 8));
        zlib.push_back(static_cast<uint8_t>(~length));
        zlib.push_back(static_cast<uint8_t>((~length) >> 8));
        zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(offset),
                    raw.begin() + static_cast<std::ptrdiff_t>(offset + length));
        offset += length;
    } while (offset < raw.size());
    uint32_t a = 1, b = 0;
    for (const uint8_t value : raw) { a = (a + value) % 65521u; b = (b + a) % 65521u; }
    ReferenceBe32(zlib, (b << 16) | a);
    static constexpr uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    std::vector<uint8_t> png(kSignature, kSignature + 8);
    std::vector<uint8_t> header;
    ReferenceBe32(header, width);
    ReferenceBe32(header, height);
    header.insert(header.end(), {8, 2, 0, 0, 0});
    ReferenceChunk(png, "IHDR", header);
    ReferenceChunk(png, "IDAT", zlib);
    ReferenceChunk(png, "IEND", {});
    return png;
}

uint32_t ReferenceAdler32(uint32_t adler, const uint8_t* data, size_t size) {
    uint32_t a = adler & 0xffffu, b = adler >> 16;
    for (size_t index = 0; index < size; ++index) { a = (a + data[index]) % 65521u; b = (b + a) % 65521u; }
    return (b << 16) | a;
}

std::vector<uint8_t> Pattern(size_t size, uint32_t seed) {
    std::vector<uint8_t> data(size);
    uint32_t state = seed;
    for (auto& value : data) {
        state = state * 1664525u + 1013904223u;
        value = static_cast<uint8_t>(state >> 24);
    }
    return data;
}

void TestChecksums() {
    const auto* check = reinterpret_cast<const uint8_t*>("123456789");
    Require(PngCrc32Update(0u, check, 9u) == 0xcbf43926u, "CRC-32 check value");
    Require(PngCrc32Update(0u, check, 0u) == 0u, "CRC-32 of nothing");
    const auto* wiki = reinterpret_cast<const uint8_t*>("Wikipedia");
    Require(PngAdler32Update(1u, wiki, 9u) == 0x11e60398u, "Adler-32 check value");
    Require(PngAdler32Update(1u, wiki, 0u) == 1u, "Adler-32 of nothing");
    // Every length around the 8-byte steps, whole and split at every point.
    const auto data = Pattern(64u, 7u);
    for (size_t size = 0; size <= data.size(); ++size) {
        const uint32_t whole = PngCrc32Update(0u, data.data(), size);
        Require(whole == Crc32(data.data(), size), "CRC-32 vs bit-serial");
        Require(PngAdler32Update(1u, data.data(), size) == ReferenceAdler32(1u, data.data(), size),
                "Adler-32 vs per-byte modulo");
        for (size_t split = 0; split <= size; ++split) {
            Require(PngCrc32Update(PngCrc32Update(0u, data.data(), split), data.data() + split, size - split) ==
                        whole,
                    "CRC-32 continued");
        }
    }
    // Runs of 0xff long enough to overflow 32 bits without the 5552-byte
    // modulo, from the largest sums a valid Adler-32 can hold.
    const std::vector<uint8_t> ones(1u << 20, 0xffu);
    for (const uint32_t start : {1u, 0xfff0fff0u}) {
        for (const size_t size : {size_t{5551}, size_t{5552}, size_t{5553}, size_t{11104}, ones.size()}) {
            Require(PngAdler32Update(start, ones.data(), size) == ReferenceAdler32(start, ones.data(), size),
                    "Adler-32 long run");
        }
    }
    const auto large = Pattern(3u << 20, 99u);
    Require(PngCrc32Update(0u, large.data(), large.size()) == Crc32(large.data(), large.size()),
            "CRC-32 of 3 MiB");
    Require(PngAdler32Update(1u, large.data(), large.size()) ==
                ReferenceAdler32(1u, large.data(), large.size()),
            "Adler-32 of 3 MiB");
}

// Byte for byte the reference's file, including stored blocks that end
// exactly at, one before and one after a row (21845 * 3 + 1 = 65536 bytes).
void TestSameBytesAsReference(uint32_t width, uint32_t height) {
    const auto rgb = Pattern(static_cast<size_t>(width) * height * 3u, width * 31u + height);
    const auto png = EncodePngFromRgb8(width, height, rgb);
    const auto reference = ReferenceEncode(width, height, rgb);
    Require(png.size() == reference.size() && std::memcmp(png.data(), reference.data(), png.size()) == 0,
            "PNG bytes differ from the reference encoder");
}

} // namespace

int main() {
    TestChecksums();
    TestRoundTrip(3, 2);
    // More than 65535 raw bytes: several stored blocks.
    TestRoundTrip(400, 240);
    TestRoundTrip(21845, 2);
    for (const auto& size : std::vector<std::pair<uint32_t, uint32_t>>{
             {1, 1}, {3, 2}, {400, 240}, {21844, 1}, {21845, 1}, {21846, 1}, {7, 9363}, {1, 65535}}) {
        TestSameBytesAsReference(size.first, size.second);
    }
    // The size of a docked Ryujinx --shots capture, with its time (for the
    // log; the render thread waited ~50 ms here before).
    const auto rgb = Pattern(size_t{1920} * 1080u * 3u, 1080u);
    const auto started = std::chrono::steady_clock::now();
    const auto png = EncodePngFromRgb8(1920, 1080, rgb);
    const double encodeMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    const auto reference = ReferenceEncode(1920, 1080, rgb);
    Require(png == reference, "1920x1080 PNG differs from the reference encoder");
    Require(EncodePngFromRgb8(0, 0, {}).empty(), "empty image must not encode");
    Require(ScreenshotPathIsPng("a/quadro.PNG") && !ScreenshotPathIsPng("a/quadro.bmp"),
            "PNG extension");
    std::printf("sm3dl_demo_host_png_tests: ok (1920x1080 encode %.1f ms)\n", encodeMs);
    return 0;
}
