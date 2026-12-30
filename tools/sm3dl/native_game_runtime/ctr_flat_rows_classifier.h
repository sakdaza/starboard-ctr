#pragma once

// Shared lightweight memoized PICA vertex-shader flat-row classifier used by
// both CtrSingleScreenComposer and CtrWidescreenFilter so 60 Hz visual
// interpolation (FlatPositionRows / NonNw4cFlatOrthoDraw) can smoothly
// interpolate uniform-matrix 2D UI, HUD, dialogue, menu, wipe, and minimap
// draws without distorting discrete UV/color/branch rows.

#include "pica_vertex_program_cpu.h"
#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace Sm3dlNativeGame {
namespace CtrFlatRowsDetail {

inline constexpr uint32_t kMaximumFlatRowVertices = 256U;
inline constexpr uint16_t kOutputMapRegister = 0x050U;
inline constexpr uint64_t kWindowBorderRowBit = uint64_t{1} << 7U;

// config/interp_flat (Switch) or SM3DL_INTERP_FLAT (desktop), read here and
// by the in-between sampler (sm3dl_native_pica_visual_frame.cpp). Enabled by
// default unless the value starts with '0'.
[[nodiscard]] inline bool FlatRowsConfigured() {
    static const bool configured = [] {
#if defined(__SWITCH__)
        if (std::FILE* file =
                std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("interp_flat").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_INTERP_FLAT");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return configured;
}

struct OutputComponentMasks {
    uint64_t ColorMaskBits = 0U;
    uint64_t IgnoredOutputMaskBits = 0U;

    [[nodiscard]] constexpr bool IsColor(unsigned reg, unsigned component) const noexcept {
        return ((ColorMaskBits >> (reg * 4U + component)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] constexpr bool IsIgnored(unsigned reg, unsigned component) const noexcept {
        return ((IgnoredOutputMaskBits >> (reg * 4U + component)) & 1ULL) != 0ULL;
    }
};

// Colour / alpha output components (semantics 8-11) and dead/unmapped output
// components (semantic 31 or disabled texture coordinates), 4 bits per output
// register. Does NOT ignore semantic 0 (unprogrammed 0x50+i == 0).
[[nodiscard]] inline OutputComponentMasks ComputeOutputComponentMasks(
    const std::array<uint32_t, 0x300>& registers,
    uint32_t outputMask,
    bool tex0Enabled,
    bool tex1Enabled,
    bool tex2Enabled,
    bool tex2UsesCoord1) noexcept {
    const bool procTexEnabled = (registers[0x080U] & (1U << 10U)) != 0U;
    const bool tex0CoordLive = tex0Enabled || procTexEnabled;
    const bool tex1CoordLive = tex1Enabled || (tex2Enabled && tex2UsesCoord1) || procTexEnabled;
    const bool tex2CoordLive = (tex2Enabled && !tex2UsesCoord1) || procTexEnabled;
    OutputComponentMasks masks{};
    unsigned mapIndex = 0U;
    for (uint32_t m = outputMask & 0xFFFFU; m != 0U && mapIndex < 7U; m &= m - 1U) {
        const unsigned reg = static_cast<unsigned>(std::countr_zero(m));
        const uint32_t map = registers[kOutputMapRegister + mapIndex++];
        for (unsigned c = 0U; c < 4U; ++c) {
            const uint32_t semantic = (map >> (c * 8U)) & 0x1FU;
            const uint64_t bit = uint64_t{1} << (reg * 4U + c);
            if (semantic >= 8U && semantic <= 11U) {
                masks.ColorMaskBits |= bit;
            } else if (semantic == 31U ||
                       (!tex0CoordLive && (semantic == 12U || semantic == 13U || semantic == 16U)) ||
                       (!tex1CoordLive && (semantic == 14U || semantic == 15U)) ||
                       (!tex2CoordLive && (semantic == 22U || semantic == 23U))) {
                masks.IgnoredOutputMaskBits |= bit;
            }
        }
    }
    return masks;
}

[[nodiscard]] inline Sm3dlPicaFlatRowFacts BuildStaticFlatRowFacts(
    const PicaVertexProgramCpuTaint& staticTaint,
    uint32_t outputMask,
    uint8_t positionRegister,
    uint32_t positionComponents,
    const OutputComponentMasks& masks,
    bool preserveWindowBorderC7) noexcept {
    using Rows = std::array<uint64_t, 2>;
    Rows vertexPosition{};
    Rows vertexColor{};
    Rows otherRows{};
    const auto add = [](Rows& to, const Rows& from) noexcept {
        to[0] |= from[0];
        to[1] |= from[1];
    };
    for (uint32_t outMask = outputMask & 0xFFFFU; outMask != 0U; outMask &= outMask - 1U) {
        const unsigned reg = static_cast<unsigned>(std::countr_zero(outMask));
        for (unsigned component = 0U; component < 4U; ++component) {
            const bool isPosition =
                reg == positionRegister && (positionComponents & (1U << component)) != 0U;
            if (isPosition) {
                add(vertexPosition, staticTaint.Outputs[reg][component]);
            } else if (masks.IsIgnored(reg, component)) {
                continue;
            } else if (masks.IsColor(reg, component)) {
                add(vertexColor, staticTaint.Outputs[reg][component]);
            } else {
                add(otherRows, staticTaint.Outputs[reg][component]);
            }
        }
    }
    Sm3dlPicaFlatRowFacts facts{};
    for (size_t word = 0U; word < 2U; ++word) {
        facts.PositionOnly[word] =
            vertexPosition[word] & ~vertexColor[word] & ~otherRows[word] & ~staticTaint.Discrete[word];
        facts.ColorOnly[word] =
            vertexColor[word] & ~vertexPosition[word] & ~otherRows[word] & ~staticTaint.Discrete[word];
    }
    if (preserveWindowBorderC7 &&
        (vertexPosition[0] & kWindowBorderRowBit) != 0U &&
        (otherRows[0] & kWindowBorderRowBit) != 0U &&
        (vertexColor[0] & kWindowBorderRowBit) == 0U &&
        (staticTaint.Discrete[0] & kWindowBorderRowBit) == 0U) {
        facts.PositionOnly[0] |= kWindowBorderRowBit;
    }
    facts.Read = staticTaint.Read;
    facts.Discrete = staticTaint.Discrete;
    facts.Known = true;
    return facts;
}

[[nodiscard]] inline Sm3dlPicaFlatRowFacts FinalizeDynamicFlatRowFacts(
    const std::array<uint64_t, 2>& positionRows,
    const std::array<uint64_t, 2>& positionAny,
    std::array<uint64_t, 2>& colorRows,
    std::array<uint64_t, 2>& otherRows,
    std::array<uint64_t, 2>& discrete,
    const std::array<uint64_t, 2>& movaDiscrete,
    const std::array<uint64_t, 2>& read,
    const std::array<uint64_t, 2>& indexedRead,
    const std::array<uint8_t, 96>& discreteComp,
    const std::array<uint8_t, 96>& posComp,
    const std::array<uint8_t, 96>& colorComp,
    const std::array<uint8_t, 96>& nonColorComp,
    bool componentMasksKnown,
    bool preserveWindowBorderC7) noexcept {
    // MOVA-indexed pane transform rows (c32..c95, e.g. Z-row used in a
    // non-MOVA stereo-depth CMP/IFC guard) whose pure data flow feeds only
    // clip position and never feeds MOVA, colour, or UVs stay PositionOnly.
    // Likewise strip non-MOVA discrete taint on c7 when it feeds clip position
    // without touching MOVA or colour (and either has pure position data flow
    // or preserves border UV scaling on 8x8 solid window borders).
    if (componentMasksKnown) {
        for (size_t r = 32U; r < 96U; ++r) {
            const uint64_t bit = uint64_t{1} << (r & 63U);
            const size_t word = r >> 6U;
            if ((indexedRead[word] & bit) == 0U) continue;
            if ((discrete[word] & bit) == 0U || (movaDiscrete[word] & bit) != 0U) continue;
            if (discreteComp[r] == 0U && posComp[r] != 0U &&
                colorComp[r] == 0U && nonColorComp[r] == 0U) {
                discrete[word] &= ~bit;
                otherRows[word] &= ~bit;
                colorRows[word] &= ~bit;
            }
        }
        if ((discrete[0] & kWindowBorderRowBit) != 0U &&
            (movaDiscrete[0] & kWindowBorderRowBit) == 0U &&
            discreteComp[7U] == 0U && posComp[7U] != 0U && colorComp[7U] == 0U) {
            if (nonColorComp[7U] == 0U) {
                discrete[0] &= ~kWindowBorderRowBit;
                otherRows[0] &= ~kWindowBorderRowBit;
                colorRows[0] &= ~kWindowBorderRowBit;
            } else if (preserveWindowBorderC7) {
                discrete[0] &= ~kWindowBorderRowBit;
                colorRows[0] &= ~kWindowBorderRowBit;
            }
        }
    }
    Sm3dlPicaFlatRowFacts facts{};
    for (size_t word = 0U; word < 2U; ++word) {
        const uint64_t posMask = positionRows[word] | (positionAny[word] & indexedRead[word]);
        facts.PositionOnly[word] = posMask & ~colorRows[word] & ~otherRows[word] & ~discrete[word];
        facts.ColorOnly[word] = colorRows[word] & ~positionAny[word] & ~otherRows[word] & ~discrete[word];
    }
    if (preserveWindowBorderC7 &&
        (positionRows[0] & kWindowBorderRowBit) != 0U &&
        (otherRows[0] & kWindowBorderRowBit) != 0U &&
        (colorRows[0] & kWindowBorderRowBit) == 0U &&
        (discrete[0] & kWindowBorderRowBit) == 0U) {
        facts.PositionOnly[0] |= kWindowBorderRowBit;
    }
    facts.Read = read;
    facts.Discrete = discrete;
    facts.IndexedRead = indexedRead;
    if (componentMasksKnown && (discrete[0] != 0U || discrete[1] != 0U)) {
        for (size_t r = 0U; r < 96U; ++r) {
            const uint8_t d4 = static_cast<uint8_t>(discreteComp[r] & 0x0FU);
            const uint8_t c4 = static_cast<uint8_t>((colorComp[r] & ~(posComp[r] | nonColorComp[r]) & ~d4) & 0x0FU);
            facts.DiscreteComponentMasks[r] = static_cast<uint8_t>((c4 << 4U) | d4);
        }
        facts.ComponentMasksKnown = true;
    }
    facts.Known = true;
    return facts;
}

[[nodiscard]] inline bool DiscreteUniformsMatch(
    const Sm3dlPicaFlatRowFacts& facts,
    const std::array<float, 4>* storedValues,
    const std::array<std::array<float, 4>, 96>& currentUniforms) noexcept {
    size_t next = 0U;
    for (size_t half = 0U; half < facts.Discrete.size(); ++half) {
        for (uint64_t bits = facts.Discrete[half]; bits != 0U; bits &= bits - 1U) {
            const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
            if (row < currentUniforms.size()) {
                const auto& prevVal = storedValues[next++];
                const auto& curVal = currentUniforms[row];
                const uint8_t dMask = facts.ComponentMasksKnown
                                          ? static_cast<uint8_t>(facts.DiscreteComponentMasks[row] & 0x0FU)
                                          : 0x0FU;
                if (dMask == 0x0FU || dMask == 0U) {
                    if (std::memcmp(&prevVal, &curVal, 16U) != 0) {
                        return false;
                    }
                } else {
                    for (size_t c = 0U; c < 4U; ++c) {
                        if ((dMask & (1U << c)) == 0U) continue;
                        if (std::memcmp(&prevVal[c], &curVal[c], 4U) != 0) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

} // namespace CtrFlatRowsDetail

// Memoized flat-row classifier for CtrWidescreenFilter:
// - Stage 1 (O(1) static fast path, ~5 ns, zero vertex fetch): handles all
//   straight-line / non-MOVA shaders of any vertex count via a 32-slot direct-
//   mapped cache over TryGetStaticPicaVertexProgramTaint.
// - Stage 2 (dynamic MOVA / branching path, bounded to <= 256 vertices): uses
//   a 256-slot hash-bucketed memo over fetched vertex inputs and discrete
//   uniform values, evaluating the CPU vertex program with taint only on cold
//   misses.
class CtrFlatRowsClassifier {
  public:
    struct Stats {
        uint64_t StaticHits = 0U;
        uint64_t DynamicMemoHits = 0U;
        uint64_t DynamicMemoMisses = 0U;
        uint64_t VertexEvaluations = 0U;
    };

    CtrFlatRowsClassifier() noexcept { Clear(); }

    void Clear() noexcept {
        mStaticCache.fill({});
        mDynamicMemo.clear();
        mDynamicHashes.fill(0U);
        mBucketHead.fill(kEmptySlot);
        mSlotPrev.fill(kEmptySlot);
        mSlotNext.fill(kEmptySlot);
        mSlotBucket.fill(kEmptySlot);
        mDynamicNext = 0U;
    }

    [[nodiscard]] const Stats& GetStats() const noexcept { return mStats; }

    // Stage 1: pure static analysis + 32-slot direct-mapped cache. Does not
    // require decoded vertex inputs or any guest memory reads.
    bool TryClassifyStatic(const std::array<uint32_t, 0x300>& registers,
                           const Sm3dlPicaShaderState& shader,
                           uint8_t positionRegister,
                           uint32_t positionComponents,
                           Sm3dlPicaFlatRowFacts& outFacts) noexcept {
        if (shader.ProgramWordCount == 0U ||
            shader.ProgramWordCount > shader.Program.size() ||
            shader.SwizzleWordCount > shader.Swizzles.size()) {
            return false;
        }
        const uint32_t entryPoint = registers[0x2BAU] & 0xFFFFU;
        const uint32_t outputMask = registers[0x2BDU] & 0xFFFFU;
        const uint32_t texMain = registers[0x080U];
        const bool tex0Enabled = (texMain & 0x1U) != 0U;
        const bool tex1Enabled = (texMain & 0x2U) != 0U;
        const bool tex2Enabled = (texMain & 0x4U) != 0U;
        const bool tex2UsesCoord1 = (texMain & (1U << 13U)) != 0U;
        const uint32_t tex0Dim = registers[0x082U];
        const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
        const uint32_t tex0H = tex0Dim & 0x7FFU;
        const bool preserveWindowBorderC7 = tex0Enabled && tex0W == 8U && tex0H == 8U;

        const auto masks = CtrFlatRowsDetail::ComputeOutputComponentMasks(
            registers, outputMask, tex0Enabled, tex1Enabled, tex2Enabled, tex2UsesCoord1);

        const uint64_t programIdentity = shader.Program.MutationIdentity();
        const uint64_t swizzleIdentity = shader.Swizzles.MutationIdentity();
        static_assert(sizeof(shader.BooleanUniforms) == 16U);
        constexpr uint64_t kValidFlag = uint64_t{1} << 63U;
        constexpr uint64_t kStaticFlag = uint64_t{1} << 62U;
        uint64_t boolLo = 0U;
        uint64_t boolHi = 0U;
        std::memcpy(&boolLo, shader.BooleanUniforms.data(), 8U);
        std::memcpy(&boolHi, shader.BooleanUniforms.data() + 8U, 8U);

        const bool cacheable =
            programIdentity != 0U && swizzleIdentity != 0U &&
            entryPoint < 4096U && positionRegister < 16U;
        uint64_t meta = 0U;
        StaticEntry* cacheSlot = nullptr;
        if (cacheable) {
            meta = kValidFlag |
                   static_cast<uint64_t>(shader.ProgramWordCount) |
                   (static_cast<uint64_t>(shader.SwizzleWordCount) << 13U) |
                   (static_cast<uint64_t>(entryPoint) << 26U) |
                   (static_cast<uint64_t>(outputMask) << 38U) |
                   (static_cast<uint64_t>(positionRegister) << 54U) |
                   (static_cast<uint64_t>(positionComponents & 0xFU) << 58U);
            const uint64_t borderSalt = preserveWindowBorderC7 ? 0x517CC1B727220A95ULL : 0ULL;
            const size_t slot = static_cast<size_t>(
                ((programIdentity ^ swizzleIdentity ^ meta ^ masks.ColorMaskBits ^
                  (masks.IgnoredOutputMaskBits * 0x94D049BB133111EBULL) ^ boolLo ^ boolHi ^ borderSalt) *
                 0x9E3779B97F4A7C15ULL) >>
                59U);
            cacheSlot = &mStaticCache[slot];
            const uint64_t storedMeta = cacheSlot->Meta;
            if ((((storedMeta ^ meta) & ~kStaticFlag) |
                 (cacheSlot->ProgramIdentity ^ programIdentity) |
                 (cacheSlot->SwizzleIdentity ^ swizzleIdentity) |
                 (cacheSlot->ColorMask ^ masks.ColorMaskBits) |
                 (cacheSlot->IgnoredOutputMask ^ masks.IgnoredOutputMaskBits) |
                 (cacheSlot->BoolLo ^ boolLo) |
                 (cacheSlot->BoolHi ^ boolHi)) == 0U &&
                cacheSlot->PreserveC7 == preserveWindowBorderC7) {
                if ((storedMeta & kStaticFlag) != 0U) {
                    ++mStats.StaticHits;
                    outFacts = cacheSlot->Facts;
                    return true;
                }
                return false;
            }
        }

        PicaVertexProgramCpuInput staticQuery{};
        staticQuery.Program = {shader.Program.data(), shader.ProgramWordCount};
        staticQuery.Swizzles = {shader.Swizzles.data(), shader.SwizzleWordCount};
        staticQuery.ProgramIdentity = programIdentity;
        staticQuery.SwizzleIdentity = swizzleIdentity;
        staticQuery.BooleanUniforms = &shader.BooleanUniforms;
        staticQuery.EntryPoint = entryPoint;
        const PicaVertexProgramCpuTaint* staticTaint = TryGetStaticPicaVertexProgramTaint(staticQuery);
        if (staticTaint != nullptr) {
            outFacts = CtrFlatRowsDetail::BuildStaticFlatRowFacts(
                *staticTaint, outputMask, positionRegister, positionComponents, masks, preserveWindowBorderC7);
            if (cacheSlot != nullptr) {
                *cacheSlot = {meta | kStaticFlag,
                              programIdentity,
                              swizzleIdentity,
                              masks.ColorMaskBits,
                              masks.IgnoredOutputMaskBits,
                              boolLo,
                              boolHi,
                              outFacts,
                              preserveWindowBorderC7};
            }
            ++mStats.StaticHits;
            return true;
        }
        if (cacheSlot != nullptr) {
            *cacheSlot = {meta,
                          programIdentity,
                          swizzleIdentity,
                          masks.ColorMaskBits,
                          masks.IgnoredOutputMaskBits,
                          boolLo,
                          boolHi,
                          {},
                          preserveWindowBorderC7};
        }
        return false;
    }

    // Stage 2: dynamic per-vertex row taint classification for MOVA/branching
    // 2D shaders (bounded to <= 256 vertices), memoized by hashed active vertex
    // attributes + discrete uniform values.
    template <typename FetcherT>
    bool ClassifyDynamic(const std::array<uint32_t, 0x300>& registers,
                         const Sm3dlPicaShaderState& shader,
                         const std::array<std::array<float, 4>, 96>& floatUniforms,
                         const std::array<std::array<float, 4>, 16>& defaultAttrs,
                         const Sm3dlPicaDecodedDrawState& state,
                         const Sm3dlPicaPhysicalMemoryView& memory,
                         uint8_t positionRegister,
                         uint32_t positionComponents,
                         Sm3dlPicaFlatRowFacts& outFacts) {
        const auto& input = state.VertexInput;
        if (input.VertexCount == 0U || input.VertexCount > CtrFlatRowsDetail::kMaximumFlatRowVertices ||
            shader.ProgramWordCount == 0U ||
            shader.ProgramWordCount > shader.Program.size() ||
            shader.SwizzleWordCount > shader.Swizzles.size()) {
            return false;
        }
        const uint32_t entryPoint = state.ShaderInterface.VertexMainOffset;
        const uint32_t outputMask = state.ShaderInterface.OutputMask & 0xFFFFU;
        const uint32_t texMain = registers[0x080U];
        const bool tex0Enabled = (texMain & 0x1U) != 0U;
        const bool tex1Enabled = (texMain & 0x2U) != 0U;
        const bool tex2Enabled = (texMain & 0x4U) != 0U;
        const bool tex2UsesCoord1 = (texMain & (1U << 13U)) != 0U;
        const uint32_t tex0Dim = registers[0x082U];
        const uint32_t tex0W = (tex0Dim >> 16U) & 0x7FFU;
        const uint32_t tex0H = tex0Dim & 0x7FFU;
        const bool preserveWindowBorderC7 = tex0Enabled && tex0W == 8U && tex0H == 8U;
        const auto masks = CtrFlatRowsDetail::ComputeOutputComponentMasks(
            registers, outputMask, tex0Enabled, tex1Enabled, tex2Enabled, tex2UsesCoord1);

        FetcherT fetcher;
        fetcher.Init(defaultAttrs, state, /*needFullBase=*/false);
        fetcher.PrepareBatch(state, memory, input.VertexCount);
        const size_t activeRegCount = fetcher.ActiveRegCount;
        mActiveInputs.resize(static_cast<size_t>(input.VertexCount) * activeRegCount);
        for (uint32_t index = 0U; index < input.VertexCount; ++index) {
            uint32_t vertex = 0U;
            if (!fetcher.VertexIndex(state, memory, index, vertex) ||
                !fetcher.FetchActive(defaultAttrs, state, memory, vertex,
                                     mActiveInputs.data() + static_cast<size_t>(index) * activeRegCount)) {
                return false;
            }
        }
        std::array<uint8_t, 16> regToSlot{};
        for (size_t s = 0U; s < activeRegCount; ++s) {
            regToSlot[fetcher.ActiveRegs[s]] = static_cast<uint8_t>(s);
        }

        uint64_t inputHash = 1469598103934665603ULL ^
                             (uint64_t{positionComponents & 0xFU} << 40U) ^
                             uint64_t{positionRegister} ^
                             (uint64_t{preserveWindowBorderC7 ? 1U : 0U} << 48U) ^
                             (masks.IgnoredOutputMaskBits * 0x94D049BB133111EBULL);
        const size_t attrLimit = std::min<size_t>(input.AttributeCount, 16U);
        std::array<uint8_t, 16> attrSlot{};
        for (size_t attribute = 0U; attribute < attrLimit; ++attribute) {
            attrSlot[attribute] = regToSlot[state.ShaderInterface.InputRegisterByAttribute[attribute] & 0xFU];
        }
        const auto* activeData = mActiveInputs.data();
        for (uint32_t index = 0U; index < input.VertexCount; ++index) {
            const auto* row = activeData + static_cast<size_t>(index) * activeRegCount;
            for (size_t attribute = 0U; attribute < attrLimit; ++attribute) {
                const auto& value = row[attrSlot[attribute]];
                uint64_t lo = 0U;
                uint64_t hi = 0U;
                std::memcpy(&lo, value.data(), 8U);
                std::memcpy(&hi, value.data() + 2U, 8U);
                inputHash = (inputHash ^ lo) * 0x9E3779B97F4A7C15ULL;
                inputHash = (inputHash ^ hi) * 0x9E3779B97F4A7C15ULL;
            }
        }

        const uint64_t programIdentity = shader.Program.MutationIdentity();
        const uint64_t swizzleIdentity = shader.Swizzles.MutationIdentity();
        for (uint16_t slot = mBucketHead[BucketOf(inputHash)]; slot != kEmptySlot; slot = mSlotNext[slot]) {
            if (mDynamicHashes[slot] != inputHash) continue;
            const DynamicMemo& memo = mDynamicMemo[slot];
            if (memo.ProgramIdentity != programIdentity || memo.SwizzleIdentity != swizzleIdentity ||
                memo.ColorMask != masks.ColorMaskBits || memo.IgnoredOutputMask != masks.IgnoredOutputMaskBits ||
                memo.PreserveC7 != preserveWindowBorderC7 ||
                memo.EntryPoint != entryPoint || memo.VertexCount != input.VertexCount ||
                memo.OutputMask != state.ShaderInterface.OutputMask ||
                std::memcmp(&memo.IntegerUniforms, &shader.IntegerUniforms, 16U) != 0 ||
                std::memcmp(&memo.BooleanUniforms, &shader.BooleanUniforms, 16U) != 0) {
                continue;
            }
            if (!CtrFlatRowsDetail::DiscreteUniformsMatch(memo.Facts, memo.DiscreteValues.data(), floatUniforms)) {
                continue;
            }
            ++mStats.DynamicMemoHits;
            outFacts = memo.Facts;
            return true;
        }

        ++mStats.DynamicMemoMisses;
        mGathered.resize(input.VertexCount);
        constexpr std::array<float, 4> kDefaultReg{0.0F, 0.0F, 0.0F, 1.0F};
        for (uint32_t index = 0U; index < input.VertexCount; ++index) {
            auto& full = mGathered[index];
            full.fill(kDefaultReg);
            const auto* row = activeData + static_cast<size_t>(index) * activeRegCount;
            for (size_t s = 0U; s < activeRegCount; ++s) {
                full[fetcher.ActiveRegs[s]] = row[s];
            }
        }

        PicaVertexProgramCpuInput program{};
        program.Program = {shader.Program.data(), shader.ProgramWordCount};
        program.Swizzles = {shader.Swizzles.data(), shader.SwizzleWordCount};
        program.ProgramIdentity = programIdentity;
        program.SwizzleIdentity = swizzleIdentity;
        program.FloatUniforms = &floatUniforms;
        program.IntegerUniforms = &shader.IntegerUniforms;
        program.BooleanUniforms = &shader.BooleanUniforms;
        program.EntryPoint = entryPoint;
        PicaVertexProgramCpuTaint taint{};
        program.Taint = &taint;
        uint64_t posOutputCompMask = 0ULL;
        uint64_t colorOutputCompMask = 0ULL;
        uint64_t otherOutputCompMask = 0ULL;
        for (uint32_t outMask = outputMask; outMask != 0U; outMask &= outMask - 1U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(outMask));
            for (unsigned component = 0U; component < 4U; ++component) {
                const uint64_t bit = uint64_t{1} << (reg * 4U + component);
                const bool isPosition =
                    reg == positionRegister && (positionComponents & (1U << component)) != 0U;
                if (isPosition) {
                    posOutputCompMask |= bit;
                } else if (masks.IsIgnored(reg, component)) {
                    continue;
                } else if (masks.IsColor(reg, component)) {
                    colorOutputCompMask |= bit;
                } else {
                    otherOutputCompMask |= bit;
                }
            }
        }
        program.PositionOutputComponentMask = posOutputCompMask;
        program.ColorOutputComponentMask = colorOutputCompMask;
        program.NonColorOutputComponentMask = otherOutputCompMask;
        program.TrackComponentMasks = true;

        using Rows = std::array<uint64_t, 2>;
        Rows positionRows{~uint64_t{0}, ~uint64_t{0}};
        Rows positionAny{};
        Rows colorRows{};
        Rows otherRows{};
        Rows discrete{};
        Rows movaDiscrete{};
        Rows read{};
        Rows indexedRead{};
        std::array<uint8_t, 96> discreteComp{};
        std::array<uint8_t, 96> posComp{};
        std::array<uint8_t, 96> colorComp{};
        std::array<uint8_t, 96> nonColorComp{};
        bool componentMasksKnown = true;
        const auto add = [](Rows& to, const Rows& from) noexcept {
            to[0] |= from[0];
            to[1] |= from[1];
        };

        std::array<size_t, 4> recent{};
        size_t recentCount = 0U;
        for (uint32_t index = 0U; index < input.VertexCount; ++index) {
            const auto& inputs = mGathered[index];
            const size_t known = std::min(recentCount, recent.size());
            bool repeated = false;
            for (size_t earlier = 0U; earlier < known && !repeated; ++earlier) {
                repeated = std::memcmp(mGathered[recent[earlier]].data(), inputs.data(), sizeof(inputs)) == 0;
            }
            if (repeated) continue;
            recent[recentCount++ % recent.size()] = index;
            ++mStats.VertexEvaluations;
            const auto result = EvaluatePicaVertexProgramOnCpu(program, inputs);
            if (!result.Completed) return false;
            Rows vertexPosition{};
            for (uint32_t outMask = outputMask; outMask != 0U; outMask &= outMask - 1U) {
                const unsigned reg = static_cast<unsigned>(std::countr_zero(outMask));
                for (unsigned component = 0U; component < 4U; ++component) {
                    const bool isPosition =
                        reg == positionRegister && (positionComponents & (1U << component)) != 0U;
                    if (isPosition) {
                        add(vertexPosition, taint.Outputs[reg][component]);
                    } else if (masks.IsIgnored(reg, component)) {
                        continue;
                    } else if (masks.IsColor(reg, component)) {
                        add(colorRows, taint.Outputs[reg][component]);
                    } else {
                        add(otherRows, taint.Outputs[reg][component]);
                    }
                }
            }
            positionRows[0] &= vertexPosition[0];
            positionRows[1] &= vertexPosition[1];
            add(positionAny, vertexPosition);
            add(discrete, taint.Discrete);
            add(movaDiscrete, taint.MovaDiscrete);
            add(read, taint.Read);
            add(indexedRead, taint.IndexedRead);
            if (taint.ComponentMasksKnown) {
                for (size_t r = 0U; r < 96U; ++r) {
                    discreteComp[r] |= taint.DiscreteComponents[r];
                    posComp[r] |= taint.PositionComponents[r];
                    colorComp[r] |= taint.ColorComponents[r];
                    nonColorComp[r] |= taint.NonColorComponents[r];
                }
            } else {
                componentMasksKnown = false;
            }
        }

        outFacts = CtrFlatRowsDetail::FinalizeDynamicFlatRowFacts(
            positionRows, positionAny, colorRows, otherRows, discrete, movaDiscrete,
            read, indexedRead, discreteComp, posComp, colorComp, nonColorComp,
            componentMasksKnown, preserveWindowBorderC7);

        if (mDynamicMemo.size() < kDynamicMemoEntries) {
            mDynamicMemo.emplace_back();
        }
        const uint16_t slot = static_cast<uint16_t>(mDynamicNext % mDynamicMemo.size());
        mDynamicNext = (mDynamicNext + 1U) % kDynamicMemoEntries;
        mDynamicHashes[slot] = inputHash;
        RelinkBucket(slot, inputHash);
        DynamicMemo& memo = mDynamicMemo[slot];
        memo.ProgramIdentity = programIdentity;
        memo.SwizzleIdentity = swizzleIdentity;
        memo.ColorMask = masks.ColorMaskBits;
        memo.IgnoredOutputMask = masks.IgnoredOutputMaskBits;
        memo.EntryPoint = entryPoint;
        memo.VertexCount = input.VertexCount;
        memo.OutputMask = state.ShaderInterface.OutputMask;
        memo.IntegerUniforms = shader.IntegerUniforms;
        memo.BooleanUniforms = shader.BooleanUniforms;
        memo.DiscreteValues.clear();
        for (size_t half = 0U; half < outFacts.Discrete.size(); ++half) {
            for (uint64_t bits = outFacts.Discrete[half]; bits != 0U; bits &= bits - 1U) {
                const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
                if (row < floatUniforms.size()) {
                    memo.DiscreteValues.push_back(floatUniforms[row]);
                }
            }
        }
        memo.Facts = outFacts;
        memo.PreserveC7 = preserveWindowBorderC7;
        return true;
    }

  private:
    static constexpr size_t kStaticCacheEntries = 32U;
    static constexpr size_t kDynamicMemoEntries = 256U;
    static constexpr uint16_t kEmptySlot = 0xFFFFU;

    struct StaticEntry {
        uint64_t Meta = 0U;
        uint64_t ProgramIdentity = 0U;
        uint64_t SwizzleIdentity = 0U;
        uint64_t ColorMask = 0U;
        uint64_t IgnoredOutputMask = 0U;
        uint64_t BoolLo = 0U;
        uint64_t BoolHi = 0U;
        Sm3dlPicaFlatRowFacts Facts{};
        bool PreserveC7 = false;
    };

    struct DynamicMemo {
        uint64_t ProgramIdentity = 0U;
        uint64_t SwizzleIdentity = 0U;
        uint64_t ColorMask = 0U;
        uint64_t IgnoredOutputMask = 0U;
        uint32_t EntryPoint = 0U;
        uint32_t VertexCount = 0U;
        uint16_t OutputMask = 0U;
        std::array<std::array<uint8_t, 4>, 4> IntegerUniforms{};
        std::array<bool, 16> BooleanUniforms{};
        std::vector<std::array<float, 4>> DiscreteValues;
        Sm3dlPicaFlatRowFacts Facts{};
        bool PreserveC7 = false;
    };

    [[nodiscard]] static constexpr uint16_t BucketOf(uint64_t key) noexcept {
        return static_cast<uint16_t>((key ^ (key >> 16U) ^ (key >> 32U)) & (kDynamicMemoEntries - 1U));
    }

    void RelinkBucket(uint16_t slot, uint64_t newKey) noexcept {
        const uint16_t oldBucket = mSlotBucket[slot];
        if (oldBucket != kEmptySlot) {
            const uint16_t p = mSlotPrev[slot];
            const uint16_t n = mSlotNext[slot];
            if (p != kEmptySlot) {
                mSlotNext[p] = n;
            } else {
                mBucketHead[oldBucket] = n;
            }
            if (n != kEmptySlot) {
                mSlotPrev[n] = p;
            }
        }
        const uint16_t b = BucketOf(newKey);
        const uint16_t head = mBucketHead[b];
        mSlotPrev[slot] = kEmptySlot;
        mSlotNext[slot] = head;
        if (head != kEmptySlot) {
            mSlotPrev[head] = slot;
        }
        mBucketHead[b] = slot;
        mSlotBucket[slot] = b;
    }

    std::array<StaticEntry, kStaticCacheEntries> mStaticCache{};
    std::vector<DynamicMemo> mDynamicMemo;
    std::array<uint64_t, kDynamicMemoEntries> mDynamicHashes{};
    std::array<uint16_t, kDynamicMemoEntries> mBucketHead{};
    std::array<uint16_t, kDynamicMemoEntries> mSlotPrev{};
    std::array<uint16_t, kDynamicMemoEntries> mSlotNext{};
    std::array<uint16_t, kDynamicMemoEntries> mSlotBucket{};
    size_t mDynamicNext = 0U;
    std::vector<std::array<float, 4>> mActiveInputs;
    std::vector<std::array<std::array<float, 4>, 16>> mGathered;
    Stats mStats{};
};

} // namespace Sm3dlNativeGame
