#pragma once

// Compiler library functions (RVCT/armcc) recognized by 128-bit normalized-word
// digests, not by address: they serve any CTR title built with the same
// library.
//
// Some routines of the RVCT floating-point library call an exception helper
// (__fpl_*) that reads a literal word right after the BL and returns through
// a table of slots after it. Function discovery sees the literal word as an
// instruction and marks the CFG as open: the function stays out of whole-AOT
// (external_functions) and, without an interpreter, the process stops at
// MissingBlock when calling it.
//
// Each entry here holds a 2-word pre-filter, word count, and 128-bit digest
// over the routine prefix (up to before the first BL, whose offset depends on
// the address) plus a clean-room native implementation with matching semantics.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

enum class CtrLibraryNative : uint8_t {
    // unsigned long long __aeabi_f2ulz(float): r0 = float bits; returns
    // r0:r1 (low:high). NaN and negatives -> 0; above 2^64 and +inf ->
    // 0xFFFFFFFFFFFFFFFF (slots 0 and 3 of the __fpl helper table).
    AeabiF2ulz,
    // long long __aeabi_f2lz(float): same helper and same word 0x806DB6DB.
    // NaN -> 0 (slot 0); |x| >= 2^63 and +-inf saturate to
    // INT64_MAX/INT64_MIN (slot 3: ~(r0 asr 31), high ^ 0x80000000).
    AeabiF2lz,
};

struct CtrLibraryNativeDigest {
    uint64_t Lo = 0U;
    uint64_t Hi = 0U;

    [[nodiscard]] constexpr bool operator==(const CtrLibraryNativeDigest&) const noexcept = default;
};

template <typename ReadWord>
[[nodiscard]] constexpr CtrLibraryNativeDigest ComputeCtrLibraryNativeDigest(
    ReadWord&& readWord, size_t baseIndex, size_t wordCount) noexcept {
    uint64_t h0 = 14695981039346656037ULL;
    uint64_t h1 = 0x6C62272E07BB0142ULL;
    for (size_t k = 0U; k < wordCount; ++k) {
        const uint32_t v = readWord(baseIndex + k);
        h0 ^= static_cast<uint64_t>(v);
        h0 *= 1099511628211ULL;
        h1 ^= static_cast<uint64_t>(v) + 0x9E3779B97F4A7C15ULL;
        h1 = (h1 << 13U) | (h1 >> 51U);
        h1 *= 0xBF58476D1CE4E5B9ULL;
    }
    return {h0, h1};
}

[[nodiscard]] constexpr CtrLibraryNativeDigest ComputeCtrLibraryNativeDigest(
    std::span<const uint32_t> words) noexcept {
    return ComputeCtrLibraryNativeDigest(
        [&](size_t idx) noexcept -> uint32_t { return words[idx]; }, 0U, words.size());
}

struct CtrLibraryNativeSignature {
    CtrLibraryNative Kind;
    const char* Name;
    uint32_t FirstWord;
    uint32_t SecondWord;
    uint32_t WordCount;
    CtrLibraryNativeDigest Digest;
};

inline constexpr std::array<CtrLibraryNativeSignature, 2> kCtrLibraryNativeSignatures{{
    {
        CtrLibraryNative::AeabiF2ulz,
        "__aeabi_f2ulz",
        0xE1B02BC0U,
        0xE1A03400U,
        19U,
        {0x9CA86249427966A3ULL, 0x3FDB38CD9B832E5DULL},
    },
    {
        CtrLibraryNative::AeabiF2lz,
        "__aeabi_f2lz",
        0xE1B02BC0U,
        0xE1A03400U,
        26U,
        {0x475B05F8C2DDA83EULL, 0x7CDFDC2631FCC3BCULL},
    },
}};

inline uint64_t CtrAeabiF2ulz(uint32_t bits) noexcept {
    const uint32_t exponent = (bits >> 23U) & 0xFFU;
    if (exponent == 0xFFU && (bits & 0x7FFFFFU) != 0U) {
        return 0U; // NaN: slot 0 (r0 = r1 = 0)
    }
    if ((bits & 0x80000000U) != 0U) {
        return 0U; // (-1, 0) directly; <= -1 and -inf through slot 3 (~(r0 asr 31))
    }
    if (exponent > 0xBEU) {
        return ~uint64_t{0}; // >= 2^64 e +inf: slot 3
    }
    const uint32_t mantissa =
        (bits << 8U) | (exponent != 0U ? 0x80000000U : 0U);
    const uint32_t shift = 0xBEU - exponent;
    return shift >= 64U ? 0U : (uint64_t{mantissa} << 32U) >> shift;
}

inline uint64_t CtrAeabiF2lz(uint32_t bits) noexcept {
    const uint32_t exponent = (bits >> 23U) & 0xFFU;
    if (exponent == 0xFFU && (bits & 0x7FFFFFU) != 0U) {
        return 0U; // NaN: slot 0
    }
    const bool negative = (bits & 0x80000000U) != 0U;
    if (negative ? bits > 0xDF000000U : exponent >= 0xBEU) {
        return negative ? 0x8000000000000000ULL : 0x7FFFFFFFFFFFFFFFULL;
    }
    const uint32_t mantissa =
        (bits << 8U) | (exponent != 0U ? 0x80000000U : 0U);
    const uint32_t shift = 0xBEU - exponent;
    const uint64_t magnitude =
        shift >= 64U ? 0U : (uint64_t{mantissa} << 32U) >> shift;
    return negative ? 0U - magnitude : magnitude; // rsbs/rsc
}

struct CtrLibraryNativeEntry {
    uint32_t Pc = 0;
    CtrLibraryNative Kind = CtrLibraryNative::AeabiF2ulz;
    friend bool operator<(const CtrLibraryNativeEntry& a,
                          const CtrLibraryNativeEntry& b) noexcept {
        return a.Pc < b.Pc;
    }
};

// Searches for the given digest signatures in an executable segment (aligned words).
inline void FindCtrLibraryNativesWithSignatures(
    uint32_t baseAddress,
    std::span<const uint8_t> bytes,
    std::span<const CtrLibraryNativeSignature> signatures,
    std::vector<CtrLibraryNativeEntry>& out) {
    const size_t words = bytes.size() / 4U;
    const auto word = [&](size_t index) noexcept -> uint32_t {
        uint32_t value = 0;
        std::memcpy(&value, bytes.data() + index * 4U, 4U);
        return value; // little-endian host, like the ARM11
    };
    for (const auto& signature : signatures) {
        const size_t length = signature.WordCount;
        if (length < 2U) {
            continue;
        }
        for (size_t index = 0; index + length <= words; ++index) {
            if (word(index) != signature.FirstWord ||
                word(index + 1U) != signature.SecondWord) {
                continue;
            }
            if (ComputeCtrLibraryNativeDigest(word, index, length) == signature.Digest) {
                out.push_back({baseAddress + static_cast<uint32_t>(index * 4U),
                               signature.Kind});
            }
        }
    }
    std::sort(out.begin(), out.end());
}

// Searches for the built-in RVCT signatures in an executable segment (aligned words).
inline void FindCtrLibraryNatives(uint32_t baseAddress,
                                  std::span<const uint8_t> bytes,
                                  std::vector<CtrLibraryNativeEntry>& out) {
    FindCtrLibraryNativesWithSignatures(baseAddress, bytes, kCtrLibraryNativeSignatures, out);
}

// The routine's name from the signature table ("?" for a kind without one).
inline const char* CtrLibraryNativeName(CtrLibraryNative kind) noexcept {
    for (const auto& signature : kCtrLibraryNativeSignatures) {
        if (signature.Kind == kind) {
            return signature.Name;
        }
    }
    return "?";
}

inline const CtrLibraryNativeEntry* FindCtrLibraryNative(
    std::span<const CtrLibraryNativeEntry> entries, uint32_t pc) noexcept {
    const auto it = std::lower_bound(entries.begin(), entries.end(),
                                     CtrLibraryNativeEntry{pc});
    return it != entries.end() && it->Pc == pc ? &*it : nullptr;
}

// Runs the routine with the guest registers (r0..r3 in/out) and returns
// to lr. Returns the return PC.
template <typename GuestState>
uint32_t ExecuteCtrLibraryNative(CtrLibraryNative kind, GuestState& state) {
    switch (kind) {
    case CtrLibraryNative::AeabiF2ulz: {
        const uint64_t value = CtrAeabiF2ulz(state.r[0]);
        state.r[0] = static_cast<uint32_t>(value);
        state.r[1] = static_cast<uint32_t>(value >> 32U);
        break;
    }
    case CtrLibraryNative::AeabiF2lz: {
        const uint64_t value = CtrAeabiF2lz(state.r[0]);
        state.r[0] = static_cast<uint32_t>(value);
        state.r[1] = static_cast<uint32_t>(value >> 32U);
        break;
    }
    }
    state.r[15] = state.r[14];
    return state.r[15];
}

} // namespace Sm3dlNativeGame
