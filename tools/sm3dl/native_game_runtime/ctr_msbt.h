#pragma once

// Universal Nintendo 3DS / Wii U MsgStdBn (MSBT) & SARC reader for Starboard.
//
// Lets any per-game port repo decode localized game strings directly from the
// user's installed RomFS archives (including hash-only SARCs) without
// duplicating binary parsers or hardcoding filename hashes.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace StarboardCtr {

struct MsbtRawEntry {
    std::string Label;
    std::vector<uint16_t> Units;
};

struct MsbtTable {
    std::vector<MsbtRawEntry> Entries;
    std::unordered_map<std::string, uint32_t> ByLabel;

    [[nodiscard]] bool HasLabel(std::string_view label) const noexcept {
        return ByLabel.find(std::string(label)) != ByLabel.end();
    }

    [[nodiscard]] const MsbtRawEntry* Find(std::string_view label) const noexcept {
        const auto it = ByLabel.find(std::string(label));
        if (it == ByLabel.end() || it->second >= Entries.size()) {
            return nullptr;
        }
        return &Entries[it->second];
    }
};

namespace msbt_detail {

[[nodiscard]] inline uint16_t ReadLe16(std::span<const uint8_t> data, size_t offset) noexcept {
    return static_cast<uint16_t>(data[offset]) | (static_cast<uint16_t>(data[offset + 1U]) << 8U);
}

[[nodiscard]] inline uint32_t ReadLe32(std::span<const uint8_t> data, size_t offset) noexcept {
    return static_cast<uint32_t>(data[offset]) | (static_cast<uint32_t>(data[offset + 1U]) << 8U) |
           (static_cast<uint32_t>(data[offset + 2U]) << 16U) | (static_cast<uint32_t>(data[offset + 3U]) << 24U);
}

[[nodiscard]] inline uint16_t ReadBe16(std::span<const uint8_t> data, size_t offset) noexcept {
    return (static_cast<uint16_t>(data[offset]) << 8U) | static_cast<uint16_t>(data[offset + 1U]);
}

[[nodiscard]] inline uint32_t ReadBe32(std::span<const uint8_t> data, size_t offset) noexcept {
    return (static_cast<uint32_t>(data[offset]) << 24U) | (static_cast<uint32_t>(data[offset + 1U]) << 16U) |
           (static_cast<uint32_t>(data[offset + 2U]) << 8U) | static_cast<uint32_t>(data[offset + 3U]);
}

inline void AppendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

} // namespace msbt_detail

// Normalizes typography outside Latin-1 and maps standard Nintendo 3DS PUA
// button icons (0xE000..0xE046) into crisp ASCII tags.
inline const char* LookupThaiPuaUtf8(uint16_t unit) noexcept {
    switch (unit) {
    case 0xF000U: return "\xE0\xB8\x9E\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF001U: return "\xE0\xB8\x99\xE0\xB9\x89";
    case 0xF002U: return "\xE0\xB8\xA2\xE0\xB9\x88";
    case 0xF003U: return "\xE0\xB8\x9A\xE0\xB8\xB1";
    case 0xF004U: return "\xE0\xB8\x95\xE0\xB8\xB4";
    case 0xF005U: return "\xE0\xB8\x99\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF006U: return "\xE0\xB8\xA5\xE0\xB9\x88";
    case 0xF007U: return "\xE0\xB8\x96\xE0\xB9\x89";
    case 0xF008U: return "\xE0\xB8\xA7\xE0\xB8\xB5";
    case 0xF009U: return "\xE0\xB8\xA1\xE0\xB9\x88";
    case 0xF00AU: return "\xE0\xB8\xA3\xE0\xB9\x87";
    case 0xF00BU: return "\xE0\xB8\x81\xE0\xB9\x87";
    case 0xF00CU: return "\xE0\xB8\xA5\xE0\xB8\xB1";
    case 0xF00DU: return "\xE0\xB8\x9A\xE0\xB9\x89";
    case 0xF00EU: return "\xE0\xB8\x88\xE0\xB9\x89";
    case 0xF00FU: return "\xE0\xB8\x99\xE0\xB8\xB9";
    case 0xF010U: return "\xE0\xB8\xAD\xE0\xB8\xB6";
    case 0xF011U: return "\xE0\xB8\x9B\xE0\xB9\x87";
    case 0xF012U: return "\xE0\xB8\x94\xE0\xB9\x89";
    case 0xF013U: return "\xE0\xB8\x97\xE0\xB9\x8D";
    case 0xF014U: return "\xE0\xB8\x89\xE0\xB8\xB1";
    case 0xF015U: return "\xE0\xB8\x96\xE0\xB8\xB6";
    case 0xF016U: return "\xE0\xB8\x97\xE0\xB8\xB1";
    case 0xF017U: return "\xE0\xB8\x8A\xE0\xB9\x89";
    case 0xF018U: return "\xE0\xB8\x99\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF019U: return "\xE0\xB8\x8A\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF01AU: return "\xE0\xB8\x94\xE0\xB9\x87";
    case 0xF01BU: return "\xE0\xB8\x95\xE0\xB8\xB1";
    case 0xF01CU: return "\xE0\xB8\x9B\xE0\xB8\xB5\xE0\xB9\x8A";
    case 0xF01DU: return "\xE0\xB8\x84\xE0\xB9\x88";
    case 0xF01EU: return "\xE0\xB8\xA7\xE0\xB9\x88";
    case 0xF01FU: return "\xE0\xB8\x9F\xE0\xB8\xB1";
    case 0xF020U: return "\xE0\xB8\x94\xE0\xB8\xB9";
    case 0xF021U: return "\xE0\xB8\xA1\xE0\xB8\xB7";
    case 0xF022U: return "\xE0\xB8\x81\xE0\xB8\xB1";
    case 0xF023U: return "\xE0\xB8\x8A\xE0\xB8\xB1";
    case 0xF024U: return "\xE0\xB8\x99\xE0\xB9\x88";
    case 0xF025U: return "\xE0\xB8\x87\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF026U: return "\xE0\xB8\xA3\xE0\xB9\x89";
    case 0xF027U: return "\xE0\xB8\xAA\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF028U: return "\xE0\xB8\x94\xE0\xB8\xB5";
    case 0xF029U: return "\xE0\xB8\xA5\xE0\xB9\x87";
    case 0xF02AU: return "\xE0\xB8\x99\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF02BU: return "\xE0\xB8\xA1\xE0\xB8\xB5";
    case 0xF02CU: return "\xE0\xB8\x97\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF02DU: return "\xE0\xB8\xA3\xE0\xB8\xB4";
    case 0xF02EU: return "\xE0\xB8\x9D\xE0\xB8\xB5";
    case 0xF02FU: return "\xE0\xB8\x94\xE0\xB8\xB1";
    case 0xF030U: return "\xE0\xB8\x99\xE0\xB8\xB1";
    case 0xF031U: return "\xE0\xB8\x96\xE0\xB8\xB7";
    case 0xF032U: return "\xE0\xB8\xA3\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF033U: return "\xE0\xB8\x99\xE0\xB8\xB4";
    case 0xF034U: return "\xE0\xB8\xA2\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF035U: return "\xE0\xB8\x8A\xE0\xB9\x88";
    case 0xF036U: return "\xE0\xB8\xA5\xE0\xB9\x89";
    case 0xF037U: return "\xE0\xB8\x84\xE0\xB8\xB7";
    case 0xF038U: return "\xE0\xB8\x8A\xE0\xB8\xB5";
    case 0xF039U: return "\xE0\xB8\x88\xE0\xB9\x8D";
    case 0xF03AU: return "\xE0\xB8\x97\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF03BU: return "\xE0\xB8\x99\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF03CU: return "\xE0\xB8\x95\xE0\xB9\x88";
    case 0xF03DU: return "\xE0\xB8\x81\xE0\xB9\x8D";
    case 0xF03EU: return "\xE0\xB8\xA5\xE0\xB9\x8D";
    case 0xF03FU: return "\xE0\xB8\x84\xE0\xB8\xB8";
    case 0xF040U: return "\xE0\xB8\x8A\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF041U: return "\xE0\xB8\x95\xE0\xB9\x89";
    case 0xF042U: return "\xE0\xB8\xAB\xE0\xB9\x88";
    case 0xF043U: return "\xE0\xB8\xAB\xE0\xB9\x89";
    case 0xF044U: return "\xE0\xB8\x94\xE0\xB8\xB5\xE0\xB9\x8B";
    case 0xF045U: return "\xE0\xB8\xAB\xE0\xB9\x87";
    case 0xF046U: return "\xE0\xB8\x9B\xE0\xB8\xB1";
    case 0xF047U: return "\xE0\xB8\xAD\xE0\xB9\x89";
    case 0xF048U: return "\xE0\xB8\xA1\xE0\xB8\xB1";
    case 0xF049U: return "\xE0\xB8\xA2\xE0\xB8\xB1";
    case 0xF04AU: return "\xE0\xB8\x9E\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF04BU: return "\xE0\xB8\x97\xE0\xB8\xB5";
    case 0xF04CU: return "\xE0\xB8\x84\xE0\xB8\xB4";
    case 0xF04DU: return "\xE0\xB8\xAA\xE0\xB8\xB5";
    case 0xF04EU: return "\xE0\xB8\xAA\xE0\xB8\xB9";
    case 0xF04FU: return "\xE0\xB8\xAD\xE0\xB8\xB7";
    case 0xF050U: return "\xE0\xB8\xA7\xE0\xB9\x89";
    case 0xF051U: return "\xE0\xB8\xAA\xE0\xB8\xB4";
    case 0xF052U: return "\xE0\xB8\x82\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF053U: return "\xE0\xB8\xAA\xE0\xB9\x8D";
    case 0xF054U: return "\xE0\xB8\x84\xE0\xB8\xB1";
    case 0xF055U: return "\xE0\xB8\xAA\xE0\xB8\xB8";
    case 0xF056U: return "\xE0\xB8\xA3\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF057U: return "\xE0\xB8\x88\xE0\xB8\xB1";
    case 0xF058U: return "\xE0\xB8\xA2\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF059U: return "\xE0\xB8\xAA\xE0\xB8\xB1";
    case 0xF05AU: return "\xE0\xB8\xA7\xE0\xB9\x8C";
    case 0xF05BU: return "\xE0\xB8\xA5\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF05CU: return "\xE0\xB8\x98\xE0\xB9\x88";
    case 0xF05DU: return "\xE0\xB8\xAD\xE0\xB9\x8A";
    case 0xF05EU: return "\xE0\xB8\x81\xE0\xB9\x88";
    case 0xF05FU: return "\xE0\xB8\xA2\xE0\xB8\xB5";
    case 0xF060U: return "\xE0\xB8\xA7\xE0\xB8\xB4";
    case 0xF061U: return "\xE0\xB8\x8A\xE0\xB9\x8C";
    case 0xF062U: return "\xE0\xB8\x9E\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF063U: return "\xE0\xB8\xAD\xE0\xB8\xB1";
    case 0xF064U: return "\xE0\xB8\x87\xE0\xB9\x88";
    case 0xF065U: return "\xE0\xB8\x9E\xE0\xB8\xB1";
    case 0xF066U: return "\xE0\xB8\xA7\xE0\xB8\xB1";
    case 0xF067U: return "\xE0\xB8\xA3\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF068U: return "\xE0\xB8\x95\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF069U: return "\xE0\xB8\x8A\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF06AU: return "\xE0\xB8\xA1\xE0\xB8\xB4";
    case 0xF06BU: return "\xE0\xB8\x9E\xE0\xB8\xB5";
    case 0xF06CU: return "\xE0\xB8\x81\xE0\xB8\xB4";
    case 0xF06DU: return "\xE0\xB8\x9E\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF06EU: return "\xE0\xB8\xAB\xE0\xB8\xB5";
    case 0xF06FU: return "\xE0\xB8\x95\xE0\xB9\x87";
    case 0xF070U: return "\xE0\xB8\xA3\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF071U: return "\xE0\xB8\xAA\xE0\xB9\x88";
    case 0xF072U: return "\xE0\xB8\x99\xE0\xB9\x8D\xE0\xB9\x89";
    case 0xF073U: return "\xE0\xB8\xA5\xE0\xB8\xB8";
    case 0xF074U: return "\xE0\xB8\x82\xE0\xB9\x89";
    case 0xF075U: return "\xE0\xB8\xA3\xE0\xB8\xB9\xE0\xB9\x89";
    case 0xF076U: return "\xE0\xB8\x88\xE0\xB9\x8B";
    case 0xF077U: return "\xE0\xB8\xA3\xE0\xB8\xB1";
    case 0xF078U: return "\xE0\xB8\x9E\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF079U: return "\xE0\xB8\xA2\xE0\xB8\xB7";
    case 0xF07AU: return "\xE0\xB8\x88\xE0\xB9\x88";
    case 0xF07BU: return "\xE0\xB8\xA3\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF07CU: return "\xE0\xB8\xAE\xE0\xB9\x88";
    case 0xF07DU: return "\xE0\xB8\x94\xE0\xB8\xB4";
    case 0xF07EU: return "\xE0\xB8\xA3\xE0\xB8\xB7";
    case 0xF07FU: return "\xE0\xB8\xA8\xE0\xB8\xB1";
    case 0xF080U: return "\xE0\xB8\xA3\xE0\xB8\xB9";
    case 0xF081U: return "\xE0\xB8\xA1\xE0\xB9\x89";
    case 0xF082U: return "\xE0\xB8\x9A\xE0\xB8\xB4";
    case 0xF083U: return "\xE0\xB8\x96\xE0\xB8\xB9";
    case 0xF084U: return "\xE0\xB8\x97\xE0\xB8\xB8";
    case 0xF085U: return "\xE0\xB8\xAB\xE0\xB8\xB4";
    case 0xF086U: return "\xE0\xB8\x81\xE0\xB9\x89";
    case 0xF087U: return "\xE0\xB8\xA9\xE0\xB9\x8C";
    case 0xF088U: return "\xE0\xB8\x88\xE0\xB8\xB8";
    case 0xF089U: return "\xE0\xB8\x82\xE0\xB8\xB5";
    case 0xF08AU: return "\xE0\xB8\x82\xE0\xB9\x88";
    case 0xF08BU: return "\xE0\xB8\x95\xE0\xB8\xB9\xE0\xB9\x89";
    case 0xF08CU: return "\xE0\xB8\x9E\xE0\xB9\x88";
    case 0xF08DU: return "\xE0\xB8\x99\xE0\xB8\xB8";
    case 0xF08EU: return "\xE0\xB8\x97\xE0\xB9\x88";
    case 0xF08FU: return "\xE0\xB8\x87\xE0\xB8\xB5";
    case 0xF090U: return "\xE0\xB8\xAB\xE0\xB9\x8C";
    case 0xF091U: return "\xE0\xB8\x9E\xE0\xB8\xB9";
    case 0xF092U: return "\xE0\xB8\xA5\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF093U: return "\xE0\xB8\xA1\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF094U: return "\xE0\xB8\xA3\xE0\xB9\x88";
    case 0xF095U: return "\xE0\xB8\x9A\xE0\xB9\x88";
    case 0xF096U: return "\xE0\xB8\xA5\xE0\xB8\xB4";
    case 0xF097U: return "\xE0\xB8\x87\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF098U: return "\xE0\xB8\x9B\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF099U: return "\xE0\xB8\xA3\xE0\xB8\xB5";
    case 0xF09AU: return "\xE0\xB8\xAE\xE0\xB9\x89";
    case 0xF09BU: return "\xE0\xB8\x9E\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF09CU: return "\xE0\xB8\x9A\xE0\xB8\xB9";
    case 0xF09DU: return "\xE0\xB8\x9B\xE0\xB8\xB6\xE0\xB9\x89";
    case 0xF09EU: return "\xE0\xB8\xA2\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF09FU: return "\xE0\xB8\x84\xE0\xB9\x8C";
    case 0xF0A0U: return "\xE0\xB8\x9C\xE0\xB8\xB9\xE0\xB9\x89";
    case 0xF0A1U: return "\xE0\xB8\xA2\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF0A2U: return "\xE0\xB8\x82\xE0\xB8\xB6\xE0\xB9\x89";
    case 0xF0A3U: return "\xE0\xB8\xAE\xE0\xB8\xB4";
    case 0xF0A4U: return "\xE0\xB8\x94\xE0\xB9\x8C";
    case 0xF0A5U: return "\xE0\xB8\x9E\xE0\xB8\xB4";
    case 0xF0A6U: return "\xE0\xB8\xA3\xE0\xB9\x8C";
    case 0xF0A7U: return "\xE0\xB8\x95\xE0\xB9\x8C";
    case 0xF0A8U: return "\xE0\xB8\x9B\xE0\xB8\xB4";
    case 0xF0A9U: return "\xE0\xB8\x9A\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF0AAU: return "\xE0\xB8\x84\xE0\xB9\x8D";
    case 0xF0ABU: return "\xE0\xB8\x94\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF0ACU: return "\xE0\xB8\xAA\xE0\xB8\xB6";
    case 0xF0ADU: return "\xE0\xB8\xA0\xE0\xB8\xB1";
    case 0xF0AEU: return "\xE0\xB8\xA5\xE0\xB8\xB7";
    case 0xF0AFU: return "\xE0\xB8\x9A\xE0\xB8\xB8";
    case 0xF0B0U: return "\xE0\xB8\x95\xE0\xB9\x8C";
    case 0xF0B1U: return "\xE0\xB8\x88\xE0\xB9\x87";
    case 0xF0B2U: return "\xE0\xB8\xAD\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF0B3U: return "\xE0\xB8\x97\xE0\xB9\x89";
    case 0xF0B4U: return "\xE0\xB8\xAD\xE0\xB8\xB5";
    case 0xF0B5U: return "\xE0\xB8\xAA\xE0\xB9\x89";
    case 0xF0B6U: return "\xE0\xB8\x8A\xE0\xB8\xB4";
    case 0xF0B7U: return "\xE0\xB8\xA5\xE0\xB8\xB9";
    case 0xF0B8U: return "\xE0\xB8\x93\xE0\xB9\x8C";
    case 0xF0B9U: return "\xE0\xB8\xAB\xE0\xB8\xB6";
    case 0xF0BAU: return "\xE0\xB8\x9C\xE0\xB9\x88";
    case 0xF0BBU: return "\xE0\xB8\xAA\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF0BCU: return "\xE0\xB8\xA2\xE0\xB9\x8C";
    case 0xF0BDU: return "\xE0\xB8\x8B\xE0\xB8\xB6\xE0\xB9\x88";
    case 0xF0BEU: return "\xE0\xB8\x9D\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF0BFU: return "\xE0\xB8\x99\xE0\xB8\xB6\xE0\xB9\x88";
    case 0xF0C0U: return "\xE0\xB8\x96\xE0\xB9\x8D\xE0\xB9\x89";
    case 0xF0C1U: return "\xE0\xB8\x99\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF0C2U: return "\xE0\xB8\x99\xE0\xB8\xB7";
    case 0xF0C3U: return "\xE0\xB8\x9D\xE0\xB9\x89";
    case 0xF0C4U: return "\xE0\xB8\x9B\xE0\xB9\x8A";
    case 0xF0C5U: return "\xE0\xB8\x9C\xE0\xB8\xB1";
    case 0xF0C6U: return "\xE0\xB8\x9B\xE0\xB8\xB5";
    case 0xF0C7U: return "\xE0\xB8\x8A\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF0C8U: return "\xE0\xB8\xAA\xE0\xB8\xB9\xE0\xB9\x89";
    case 0xF0C9U: return "\xE0\xB8\x97\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF0CAU: return "\xE0\xB8\xA3\xE0\xB8\xB8";
    case 0xF0CBU: return "\xE0\xB8\x84\xE0\xB9\x89";
    case 0xF0CCU: return "\xE0\xB8\x8B\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF0CDU: return "\xE0\xB8\x88\xE0\xB8\xB4";
    case 0xF0CEU: return "\xE0\xB8\x9A\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF0CFU: return "\xE0\xB8\xA3\xE0\xB8\xB9\xE0\xB9\x8A";
    case 0xF0D0U: return "\xE0\xB8\x88\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF0D1U: return "\xE0\xB8\xA2\xE0\xB8\xB4";
    case 0xF0D2U: return "\xE0\xB8\x99\xE0\xB8\xB5";
    case 0xF0D3U: return "\xE0\xB8\xA1\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF0D4U: return "\xE0\xB8\x96\xE0\xB8\xB8";
    case 0xF0D5U: return "\xE0\xB8\x84\xE0\xB8\xB5";
    case 0xF0D6U: return "\xE0\xB8\xAE\xE0\xB8\xB5";
    case 0xF0D7U: return "\xE0\xB8\x88\xE0\xB9\x8A";
    case 0xF0D8U: return "\xE0\xB8\x81\xE0\xB8\xB6\xE0\xB9\x8B";
    case 0xF0D9U: return "\xE0\xB8\x88\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF0DAU: return "\xE0\xB8\x84\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF0DBU: return "\xE0\xB8\xA2\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF0DCU: return "\xE0\xB8\x96\xE0\xB9\x88";
    case 0xF0DDU: return "\xE0\xB8\x94\xE0\xB8\xB7";
    case 0xF0DEU: return "\xE0\xB8\x8D\xE0\xB9\x88";
    case 0xF0DFU: return "\xE0\xB8\x94\xE0\xB9\x88";
    case 0xF0E0U: return "\xE0\xB8\x82\xE0\xB9\x87";
    case 0xF0E1U: return "\xE0\xB8\xA1\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF0E2U: return "\xE0\xB8\x97\xE0\xB8\xB4";
    case 0xF0E3U: return "\xE0\xB8\xAB\xE0\xB8\xB1";
    case 0xF0E4U: return "\xE0\xB8\x81\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF0E5U: return "\xE0\xB8\x9E\xE0\xB8\xB8";
    case 0xF0E6U: return "\xE0\xB8\x95\xE0\xB8\xB9";
    case 0xF0E7U: return "\xE0\xB8\x99\xE0\xB9\x8C";
    case 0xF0E8U: return "\xE0\xB8\x8D\xE0\xB8\xB4";
    case 0xF0E9U: return "\xE0\xB8\xA2\xE0\xB9\x8D\xE0\xB9\x88";
    case 0xF0EAU: return "\xE0\xB8\x81\xE0\xB8\xB9\xE0\xB9\x89";
    case 0xF0EBU: return "\xE0\xB8\xAD\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF0ECU: return "\xE0\xB8\x94\xE0\xB8\xB4\xE0\xB9\x8C";
    case 0xF0EDU: return "\xE0\xB8\x98\xE0\xB8\xB4\xE0\xB9\x8C";
    case 0xF0EEU: return "\xE0\xB8\x87\xE0\xB8\xB6";
    case 0xF0EFU: return "\xE0\xB8\x82\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF0F0U: return "\xE0\xB8\x99\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF0F1U: return "\xE0\xB8\x84\xE0\xB8\xB8\xE0\xB9\x89";
    case 0xF0F2U: return "\xE0\xB8\x97\xE0\xB8\xB6";
    case 0xF0F3U: return "\xE0\xB8\xA1\xE0\xB8\xB9";
    case 0xF0F4U: return "\xE0\xB8\x9A\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF0F5U: return "\xE0\xB8\x99\xE0\xB9\x8D";
    case 0xF0F6U: return "\xE0\xB8\x81\xE0\xB8\xB8";
    case 0xF0F7U: return "\xE0\xB8\xAA\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF0F8U: return "\xE0\xB8\x9E\xE0\xB9\x89";
    case 0xF0F9U: return "\xE0\xB8\xAB\xE0\xB8\xB9";
    case 0xF0FAU: return "\xE0\xB8\xA1\xE0\xB8\xB6";
    case 0xF0FBU: return "\xE0\xB8\xAA\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF0FCU: return "\xE0\xB8\xA5\xE0\xB8\xB8\xE0\xB9\x89";
    case 0xF0FDU: return "\xE0\xB8\x87\xE0\xB8\xB4";
    case 0xF0FEU: return "\xE0\xB8\xAD\xE0\xB8\xB8";
    case 0xF0FFU: return "\xE0\xB8\x8B\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF100U: return "\xE0\xB8\x9F\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF101U: return "\xE0\xB8\x9F\xE0\xB8\xB9";
    case 0xF102U: return "\xE0\xB8\x9B\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF103U: return "\xE0\xB8\x8A\xE0\xB8\xB8";
    case 0xF104U: return "\xE0\xB8\xA1\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF105U: return "\xE0\xB8\x82\xE0\xB8\xB8";
    case 0xF106U: return "\xE0\xB8\x8B\xE0\xB8\xB4";
    case 0xF107U: return "\xE0\xB8\xAD\xE0\xB9\x88";
    case 0xF108U: return "\xE0\xB8\x96\xE0\xB8\xB4";
    case 0xF109U: return "\xE0\xB8\x82\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF10AU: return "\xE0\xB8\x91\xE0\xB9\x8C";
    case 0xF10BU: return "\xE0\xB8\xA7\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF10CU: return "\xE0\xB8\xA2\xE0\xB9\x89";
    case 0xF10DU: return "\xE0\xB8\xAA\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF10EU: return "\xE0\xB8\xA1\xE0\xB8\xB1";
    case 0xF10FU: return "\xE0\xB8\x8B\xE0\xB8\xB6\xE0\xB9\x89";
    case 0xF110U: return "\xE0\xB8\x98\xE0\xB8\xB8";
    case 0xF111U: return "\xE0\xB8\x9B\xE0\xB9\x88";
    case 0xF112U: return "\xE0\xB8\xA3\xE0\xB8\xB4\xE0\xB9\x8A";
    case 0xF113U: return "\xE0\xB8\x95\xE0\xB8\xB6\xE0\xB9\x89";
    case 0xF114U: return "\xE0\xB8\x8D\xE0\xB9\x8C";
    case 0xF115U: return "\xE0\xB8\xAA\xE0\xB9\x8C";
    case 0xF116U: return "\xE0\xB8\xA3\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF117U: return "\xE0\xB8\x99\xE0\xB9\x87";
    case 0xF118U: return "\xE0\xB8\xA2\xE0\xB8\xB8";
    case 0xF119U: return "\xE0\xB8\x9C\xE0\xB8\xB5";
    case 0xF11AU: return "\xE0\xB8\x99\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF11BU: return "\xE0\xB8\xAD\xE0\xB8\xB4";
    case 0xF11CU: return "\xE0\xB8\x82\xE0\xB8\xB1";
    case 0xF11DU: return "\xE0\xB8\x97\xE0\xB9\x87";
    case 0xF11EU: return "\xE0\xB8\x8B\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF11FU: return "\xE0\xB8\xA5\xE0\xB8\xB5";
    case 0xF120U: return "\xE0\xB8\x94\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF121U: return "\xE0\xB8\x9C\xE0\xB8\xB4";
    case 0xF122U: return "\xE0\xB8\x95\xE0\xB8\xB8";
    case 0xF123U: return "\xE0\xB8\x95\xE0\xB9\x8D";
    case 0xF124U: return "\xE0\xB8\x88\xE0\xB8\xB4\xE0\xB9\x8A";
    case 0xF125U: return "\xE0\xB8\xA1\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF126U: return "\xE0\xB8\x94\xE0\xB8\xB6";
    case 0xF127U: return "\xE0\xB8\x96\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF128U: return "\xE0\xB8\x93\xE0\xB8\xB5";
    case 0xF129U: return "\xE0\xB8\x8B\xE0\xB9\x88";
    case 0xF12AU: return "\xE0\xB8\xA2\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF12BU: return "\xE0\xB8\xAB\xE0\xB8\xB8";
    case 0xF12CU: return "\xE0\xB8\x9A\xE0\xB8\xB5";
    case 0xF12DU: return "\xE0\xB8\x99\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF12EU: return "\xE0\xB8\x8B\xE0\xB9\x8D\xE0\xB9\x89";
    case 0xF12FU: return "\xE0\xB8\x95\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF130U: return "\xE0\xB8\x9B\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF131U: return "\xE0\xB8\x9B\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF132U: return "\xE0\xB8\x8B\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF133U: return "\xE0\xB8\x98\xE0\xB8\xB8\xE0\xB9\x8C";
    case 0xF134U: return "\xE0\xB8\xA5\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF135U: return "\xE0\xB8\xA2\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF136U: return "\xE0\xB8\xA8\xE0\xB9\x8C";
    case 0xF137U: return "\xE0\xB8\x9D\xE0\xB8\xB6";
    case 0xF138U: return "\xE0\xB8\x95\xE0\xB8\xB6";
    case 0xF139U: return "\xE0\xB8\x88\xE0\xB8\xB4\xE0\xB9\x8B";
    case 0xF13AU: return "\xE0\xB8\x9B\xE0\xB9\x89";
    case 0xF13BU: return "\xE0\xB8\x98\xE0\xB8\xB5";
    case 0xF13CU: return "\xE0\xB8\x8B\xE0\xB8\xB4";
    case 0xF13DU: return "\xE0\xB8\x95\xE0\xB8\xB5";
    case 0xF13EU: return "\xE0\xB8\x9B\xE0\xB8\xB9";
    case 0xF13FU: return "\xE0\xB8\x8B\xE0\xB9\x87";
    case 0xF140U: return "\xE0\xB8\xA5\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF141U: return "\xE0\xB8\x81\xE0\xB8\xB7";
    case 0xF142U: return "\xE0\xB8\xA7\xE0\xB8\xB7";
    case 0xF143U: return "\xE0\xB8\x9B\xE0\xB9\x8B";
    case 0xF144U: return "\xE0\xB8\xA3\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF145U: return "\xE0\xB8\xA1\xE0\xB8\xB8";
    case 0xF146U: return "\xE0\xB8\xA7\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF147U: return "\xE0\xB8\xAA\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF148U: return "\xE0\xB8\xA5\xE0\xB9\x8D\xE0\xB9\x89";
    case 0xF149U: return "\xE0\xB8\x9D\xE0\xB9\x88";
    case 0xF14AU: return "\xE0\xB8\xA8\xE0\xB8\xB4";
    case 0xF14BU: return "\xE0\xB8\xA2\xE0\xB8\xB9";
    case 0xF14CU: return "\xE0\xB8\x96\xE0\xB9\x8C";
    case 0xF14DU: return "\xE0\xB8\x9F\xE0\xB8\xB9";
    case 0xF14EU: return "\xE0\xB8\x81\xE0\xB8\xB5";
    case 0xF14FU: return "\xE0\xB8\xA1\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF150U: return "\xE0\xB8\xAD\xE0\xB9\x8B";
    case 0xF151U: return "\xE0\xB8\x8B\xE0\xB9\x89";
    case 0xF152U: return "\xE0\xB8\xAD\xE0\xB8\xB9\xE0\xB9\x89";
    case 0xF153U: return "\xE0\xB8\xA0\xE0\xB8\xB9";
    case 0xF154U: return "\xE0\xB8\x88\xE0\xB8\xB6";
    case 0xF155U: return "\xE0\xB8\x95\xE0\xB8\xB7";
    case 0xF156U: return "\xE0\xB8\x9F\xE0\xB9\x89";
    case 0xF157U: return "\xE0\xB8\x97\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF158U: return "\xE0\xB8\x9D\xE0\xB8\xB1";
    case 0xF159U: return "\xE0\xB8\x9C\xE0\xB8\xB7";
    case 0xF15AU: return "\xE0\xB8\xA2\xE0\xB9\x8D\xE0\xB9\x89";
    case 0xF15BU: return "\xE0\xB8\xA3\xE0\xB8\xB6";
    case 0xF15CU: return "\xE0\xB8\xA3\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF15DU: return "\xE0\xB8\x9E\xE0\xB8\xB4";
    case 0xF15EU: return "\xE0\xB8\x9E\xE0\xB9\x8D";
    case 0xF15FU: return "\xE0\xB8\x97\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF160U: return "\xE0\xB8\xA7\xE0\xB8\xB8";
    case 0xF161U: return "\xE0\xB8\x88\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF162U: return "\xE0\xB8\x9F\xE0\xB8\xB4";
    case 0xF163U: return "\xE0\xB8\xA3\xE0\xB8\xB5\xE0\xB9\x8A";
    case 0xF164U: return "\xE0\xB8\xAD\xE0\xB8\xB6";
    case 0xF165U: return "\xE0\xB8\xAE\xE0\xB8\xB1";
    case 0xF166U: return "\xE0\xB8\xAD\xE0\xB8\xB8\xE0\xB9\x8A";
    case 0xF167U: return "\xE0\xB8\xA8\xE0\xB8\xB9";
    case 0xF168U: return "\xE0\xB8\x99\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF169U: return "\xE0\xB8\xAA\xE0\xB8\xB5";
    case 0xF16AU: return "\xE0\xB8\x94\xE0\xB9\x8D";
    case 0xF16BU: return "\xE0\xB8\x8A\xE0\xB9\x87";
    case 0xF16CU: return "\xE0\xB8\x9C\xE0\xB9\x89";
    case 0xF16DU: return "\xE0\xB8\xA5\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF16EU: return "\xE0\xB8\x82\xE0\xB8\xB4";
    case 0xF16FU: return "\xE0\xB8\xA1\xE0\xB9\x87";
    case 0xF170U: return "\xE0\xB8\xAD\xE0\xB8\xB6\xE0\xB9\x8A";
    case 0xF171U: return "\xE0\xB8\xAA\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF172U: return "\xE0\xB8\xAB\xE0\xB8\xB6\xE0\xB9\x88";
    case 0xF173U: return "\xE0\xB8\x9C\xE0\xB8\xB6\xE0\xB9\x89";
    case 0xF174U: return "\xE0\xB8\x9D\xE0\xB8\xB9";
    case 0xF175U: return "\xE0\xB8\x8D\xE0\xB9\x89";
    case 0xF176U: return "\xE0\xB8\xA5\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF177U: return "\xE0\xB8\xAD\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF178U: return "\xE0\xB8\x84\xE0\xB8\xB6";
    case 0xF179U: return "\xE0\xB8\x92\xE0\xB9\x88";
    case 0xF17AU: return "\xE0\xB8\x8A\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF17BU: return "\xE0\xB8\x9F\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF17CU: return "\xE0\xB8\x8A\xE0\xB8\xB9";
    case 0xF17DU: return "\xE0\xB8\x9B\xE0\xB8\xB1\xE0\xB9\x88";
    case 0xF17EU: return "\xE0\xB8\x9C\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF17FU: return "\xE0\xB8\x95\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF180U: return "\xE0\xB8\xA2\xE0\xB9\x87";
    case 0xF181U: return "\xE0\xB8\x88\xE0\xB8\xB5\xE0\xB9\x8A";
    case 0xF182U: return "\xE0\xB8\x9D\xE0\xB8\xB7";
    case 0xF183U: return "\xE0\xB8\xA3\xE0\xB8\xB6\xE0\xB9\x88";
    case 0xF184U: return "\xE0\xB8\xA5\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF185U: return "\xE0\xB8\x8F\xE0\xB8\xB4";
    case 0xF186U: return "\xE0\xB8\x87\xE0\xB8\xB8";
    case 0xF187U: return "\xE0\xB8\xA7\xE0\xB8\xB5";
    case 0xF188U: return "\xE0\xB8\x89\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF189U: return "\xE0\xB8\x94\xE0\xB8\xB8";
    case 0xF18AU: return "\xE0\xB8\xAD\xE0\xB8\xB8\xE0\xB9\x89";
    case 0xF18BU: return "\xE0\xB8\x94\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF18CU: return "\xE0\xB8\xA5\xE0\xB8\xB6";
    case 0xF18DU: return "\xE0\xB8\xAA\xE0\xB8\xB7";
    case 0xF18EU: return "\xE0\xB8\xA9\xE0\xB8\xB5";
    case 0xF18FU: return "\xE0\xB8\x95\xE0\xB9\x8A";
    case 0xF190U: return "\xE0\xB8\x98\xE0\xB8\xB4";
    case 0xF191U: return "\xE0\xB8\xA7\xE0\xB8\xB9\xE0\xB9\x89";
    case 0xF192U: return "\xE0\xB8\xAE\xE0\xB8\xB9\xE0\xB9\x89";
    case 0xF193U: return "\xE0\xB8\xA7\xE0\xB8\xB9";
    case 0xF194U: return "\xE0\xB8\xAD\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF195U: return "\xE0\xB8\x8B\xE0\xB8\xB8";
    case 0xF196U: return "\xE0\xB8\x9E\xE0\xB8\xB6\xE0\xB9\x88";
    case 0xF197U: return "\xE0\xB8\xA2\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF198U: return "\xE0\xB8\x97\xE0\xB9\x8C";
    case 0xF199U: return "\xE0\xB8\x97\xE0\xB8\xB7";
    case 0xF19AU: return "\xE0\xB8\xA2\xE0\xB8\xB6";
    case 0xF19BU: return "\xE0\xB8\x98\xE0\xB9\x8C";
    case 0xF19CU: return "\xE0\xB8\x89\xE0\xB8\xB4";
    case 0xF19DU: return "\xE0\xB8\x81\xE0\xB9\x8A";
    case 0xF19EU: return "\xE0\xB8\xAD\xE0\xB8\xB6\xE0\xB9\x89";
    case 0xF19FU: return "\xE0\xB8\xA3\xE0\xB9\x8D";
    case 0xF1A0U: return "\xE0\xB8\xAB\xE0\xB8\xB7";
    case 0xF1A1U: return "\xE0\xB8\x9B\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF1A2U: return "\xE0\xB8\x99\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF1A3U: return "\xE0\xB8\x8A\xE0\xB9\x8D";
    case 0xF1A4U: return "\xE0\xB8\x8A\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF1A5U: return "\xE0\xB8\x89\xE0\xB9\x8D\xE0\xB9\x88";
    case 0xF1A6U: return "\xE0\xB8\xAD\xE0\xB9\x8A";
    case 0xF1A7U: return "\xE0\xB8\x84\xE0\xB8\xB9";
    case 0xF1A8U: return "\xE0\xB8\x94\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF1A9U: return "\xE0\xB8\x9B\xE0\xB9\x8C";
    case 0xF1AAU: return "\xE0\xB8\x87\xE0\xB9\x8D";
    case 0xF1ABU: return "\xE0\xB8\xA2\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF1ACU: return "\xE0\xB8\xA5\xE0\xB9\x8D\xE0\xB9\x88";
    case 0xF1ADU: return "\xE0\xB8\xAD\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF1AEU: return "\xE0\xB8\x97\xE0\xB8\xB6\xE0\xB9\x88";
    case 0xF1AFU: return "\xE0\xB8\x99\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF1B0U: return "\xE0\xB8\x9D\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF1B1U: return "\xE0\xB8\x9A\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF1B2U: return "\xE0\xB8\x9E\xE0\xB8\xB8\xE0\xB9\x88";
    case 0xF1B3U: return "\xE0\xB8\xA7\xE0\xB9\x8D\xE0\xB9\x88";
    case 0xF1B4U: return "\xE0\xB8\xA3\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF1B5U: return "\xE0\xB8\x94\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF1B6U: return "\xE0\xB8\x9B\xE0\xB8\xB7";
    case 0xF1B7U: return "\xE0\xB8\xAD\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF1B8U: return "\xE0\xB8\xAB\xE0\xB8\xB9\xE0\xB9\x88";
    case 0xF1B9U: return "\xE0\xB8\x88\xE0\xB8\xB7";
    case 0xF1BAU: return "\xE0\xB8\x8A\xE0\xB8\xB7";
    case 0xF1BBU: return "\xE0\xB8\x89\xE0\xB9\x88";
    case 0xF1BCU: return "\xE0\xB8\x87\xE0\xB8\xB7\xE0\xB9\x89";
    case 0xF1BDU: return "\xE0\xB8\xAD\xE0\xB9\x8D";
    case 0xF1BEU: return "\xE0\xB8\x95\xE0\xB9\x8D\xE0\xB9\x88";
    case 0xF1BFU: return "\xE0\xB8\x8B\xE0\xB8\xB7\xE0\xB9\x88";
    case 0xF1C0U: return "\xE0\xB8\x94\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF1C1U: return "\xE0\xB8\xAD\xE0\xB8\xB7";
    case 0xF1C2U: return "\xE0\xB8\x9B\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF1C3U: return "\xE0\xB8\xAA\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF1C4U: return "\xE0\xB8\x84\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF1C5U: return "\xE0\xB8\xA5\xE0\xB9\x8C";
    case 0xF1C6U: return "\xE0\xB8\xAD\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF1C7U: return "\xE0\xB8\x9A\xE0\xB9\x8A";
    case 0xF1C8U: return "\xE0\xB8\xA8\xE0\xB8\xB6";
    case 0xF1C9U: return "\xE0\xB8\x9A\xE0\xB8\xB6";
    case 0xF1CAU: return "\xE0\xB8\x88\xE0\xB8\xB9\xE0\xB9\x8A";
    case 0xF1CBU: return "\xE0\xB8\x8B\xE0\xB8\xB1";
    case 0xF1CCU: return "\xE0\xB8\x9B\xE0\xB8\xB8\xE0\xB9\x8B";
    case 0xF1CDU: return "\xE0\xB8\xA2\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF1CEU: return "\xE0\xB8\xA3\xE0\xB8\xB5\xE0\xB9\x88";
    case 0xF1CFU: return "\xE0\xB8\x94\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF1D0U: return "\xE0\xB8\x87\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF1D1U: return "\xE0\xB8\x9B\xE0\xB8\xB6\xE0\xB9\x8A";
    case 0xF1D2U: return "\xE0\xB8\x96\xE0\xB8\xB9";
    case 0xF1D3U: return "\xE0\xB8\x9B\xE0\xB8\xB9";
    case 0xF1D4U: return "\xE0\xB8\x8B\xE0\xB8\xB6";
    case 0xF1D5U: return "\xE0\xB8\xAD\xE0\xB9\x87";
    case 0xF1D6U: return "\xE0\xB8\x97\xE0\xB8\xB9";
    case 0xF1D7U: return "\xE0\xB8\xA3\xE0\xB8\xB7\xE0\xB9\x8B";
    case 0xF1D8U: return "\xE0\xB8\xAD\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF1D9U: return "\xE0\xB8\xA2\xE0\xB8\xB5\xE0\xB9\x89";
    case 0xF1DAU: return "\xE0\xB8\x96\xE0\xB8\xB1";
    case 0xF1DBU: return "\xE0\xB8\x81\xE0\xB8\xB1\xE0\xB9\x89";
    case 0xF1DCU: return "\xE0\xB8\x8A\xE0\xB9\x8D\xE0\xB9\x88";
    case 0xF1DDU: return "\xE0\xB8\x8B\xE0\xB8\xB4\xE0\xB9\x88";
    case 0xF1DEU: return "\xE0\xB8\x82\xE0\xB9\x8C";
    case 0xF1DFU: return "\xE0\xB8\x9A\xE0\xB8\xB5\xE0\xB9\x8A";
    case 0xF1E0U: return "\xE0\xB8\x95\xE0\xB8\xB4\xE0\xB9\x89";
    case 0xF1E1U: return "\xE0\xB8\x87\xE0\xB8\xB1";
    case 0xF1E2U: return "\xE0\xB8\x89\xE0\xB8\xB8";
    case 0xF1E3U: return "\xE0\xB8\x9E\xE0\xB9\x8C";
    default: return nullptr;
    }
}

inline void AppendNormalizedMsbtUnit(std::string& out, uint16_t unit) {
    switch (unit) {
    case 0x000AU: out.push_back('\n'); return;
    case 0x000DU: return;
    case 0x2014U:
    case 0x2013U: out.append(" - "); return;
    case 0x2018U:
    case 0x2019U: out.push_back('\''); return;
    case 0x201CU:
    case 0x201DU: out.push_back('"'); return;
    case 0x2026U: out.append("..."); return;
    case 0xE000U: out.append("[A]"); return;
    case 0xE001U: out.append("[B]"); return;
    case 0xE002U: out.append("[X]"); return;
    case 0xE003U: out.append("[Y]"); return;
    case 0xE004U: out.append("[L]"); return;
    case 0xE005U: out.append("[R]"); return;
    case 0xE006U: out.append("[D-Pad]"); return;
    case 0xE045U: out.append("[ZR]"); return;
    case 0xE046U: out.append("[ZL]"); return;
    default: break;
    }
    if (unit >= 0xF000U && unit <= 0xF1E3U) {
        if (const char* th = LookupThaiPuaUtf8(unit); th != nullptr) {
            out.append(th);
            return;
        }
    }
    if ((unit >= 0xE000U && unit <= 0xF8FFU) || unit < 0x0020U) {
        return;
    }
    msbt_detail::AppendUtf8(out, unit);
}

// Decodes UTF-16 MSBT code units, skipping standard 0x000E / 0x000F control tags.
[[nodiscard]] inline std::string DecodePlainMsbtUnits(std::span<const uint16_t> units) {
    std::string out;
    out.reserve(units.size());
    for (size_t i = 0U; i < units.size(); ++i) {
        const uint16_t u = units[i];
        if (u == 0x0000U) break;
        if (u == 0x000EU) {
            if (i + 3U >= units.size()) break;
            const uint16_t paramBytes = units[i + 3U];
            i += 3U + (static_cast<size_t>(paramBytes) + 1U) / 2U;
            continue;
        }
        if (u == 0x000FU) {
            i += 2U;
            continue;
        }
        AppendNormalizedMsbtUnit(out, u);
    }
    return out;
}

// Parses a Nintendo MsgStdBn (MSBT) binary (little- or big-endian) into UTF-16
// entries indexed by both entry ID and LBL1 label string.
[[nodiscard]] inline bool ParseMsbt(std::span<const uint8_t> data, MsbtTable& out) {
    out = {};
    if (data.size() < 0x20U || data[0] != 'M' || data[1] != 's' || data[2] != 'g' || data[3] != 'S' ||
        data[4] != 't' || data[5] != 'd' || data[6] != 'B' || data[7] != 'n') {
        return false;
    }
    const uint16_t bom = msbt_detail::ReadLe16(data, 0x08U);
    const bool littleEndian = (bom == 0xFEFFU);
    if (!littleEndian && bom != 0xFFFEU) {
        return false;
    }
    const auto r16 = [&](size_t off) noexcept {
        return littleEndian ? msbt_detail::ReadLe16(data, off) : msbt_detail::ReadBe16(data, off);
    };
    const auto r32 = [&](size_t off) noexcept {
        return littleEndian ? msbt_detail::ReadLe32(data, off) : msbt_detail::ReadBe32(data, off);
    };

    const uint16_t sectionCount = r16(0x0EU);
    std::span<const uint8_t> lbl1{};
    std::span<const uint8_t> txt2{};

    size_t pos = 0x20U;
    for (uint16_t s = 0U; s < sectionCount && pos + 0x10U <= data.size(); ++s) {
        const uint32_t secSize = r32(pos + 4U);
        const size_t bodyStart = pos + 0x10U;
        if (bodyStart + secSize > data.size()) {
            return false;
        }
        const std::span<const uint8_t> body = data.subspan(bodyStart, secSize);
        if (data[pos] == 'L' && data[pos + 1U] == 'B' && data[pos + 2U] == 'L' && data[pos + 3U] == '1') {
            lbl1 = body;
        } else if (data[pos] == 'T' && data[pos + 1U] == 'X' && data[pos + 2U] == 'T' && data[pos + 3U] == '2') {
            txt2 = body;
        }
        const size_t aligned = (static_cast<size_t>(secSize) + 15U) & ~size_t{15U};
        pos = bodyStart + aligned;
    }
    if (txt2.size() < 4U) {
        return false;
    }

    const auto t16 = [&](std::span<const uint8_t> s, size_t off) noexcept {
        return littleEndian ? msbt_detail::ReadLe16(s, off) : msbt_detail::ReadBe16(s, off);
    };
    const auto t32 = [&](std::span<const uint8_t> s, size_t off) noexcept {
        return littleEndian ? msbt_detail::ReadLe32(s, off) : msbt_detail::ReadBe32(s, off);
    };

    const uint32_t entryCount = t32(txt2, 0U);
    if (entryCount == 0U || entryCount > 4096U || 4U + static_cast<size_t>(entryCount) * 4U > txt2.size()) {
        return false;
    }
    out.Entries.resize(entryCount);
    for (uint32_t i = 0U; i < entryCount; ++i) {
        const uint32_t start = t32(txt2, 4U + static_cast<size_t>(i) * 4U);
        const uint32_t end = (i + 1U < entryCount) ? t32(txt2, 4U + static_cast<size_t>(i + 1U) * 4U)
                                                   : static_cast<uint32_t>(txt2.size());
        if (start >= txt2.size() || end > txt2.size() || end < start) {
            continue;
        }
        const size_t unitCount = (end - start) / 2U;
        out.Entries[i].Units.resize(unitCount);
        for (size_t u = 0U; u < unitCount; ++u) {
            out.Entries[i].Units[u] = t16(txt2, start + u * 2U);
        }
    }

    if (lbl1.size() >= 4U) {
        const uint32_t bucketCount = t32(lbl1, 0U);
        if (4U + static_cast<size_t>(bucketCount) * 8U <= lbl1.size()) {
            for (uint32_t b = 0U; b < bucketCount; ++b) {
                const uint32_t count = t32(lbl1, 4U + static_cast<size_t>(b) * 8U);
                size_t cursor = t32(lbl1, 4U + static_cast<size_t>(b) * 8U + 4U);
                for (uint32_t k = 0U; k < count && cursor < lbl1.size(); ++k) {
                    const uint8_t nameLen = lbl1[cursor++];
                    if (cursor + nameLen + 4U > lbl1.size()) {
                        break;
                    }
                    std::string label(reinterpret_cast<const char*>(lbl1.data() + cursor), nameLen);
                    cursor += nameLen;
                    const uint32_t idx = t32(lbl1, cursor);
                    cursor += 4U;
                    if (idx < entryCount) {
                        out.Entries[idx].Label = label;
                        out.ByLabel.emplace(std::move(label), idx);
                    }
                }
            }
        }
    }
    return true;
}

// Visits every entry in a decompressed SARC archive (named or hash-only).
// Callback signature: void(uint32_t nameHash, std::span<const uint8_t> payload).
template <typename Fn>
[[nodiscard]] inline bool ForEachSarcEntry(std::span<const uint8_t> sarc, Fn&& fn) {
    if (sarc.size() < 0x20U || sarc[0] != 'S' || sarc[1] != 'A' || sarc[2] != 'R' || sarc[3] != 'C') {
        return false;
    }
    const uint16_t bom = msbt_detail::ReadLe16(sarc, 0x06U);
    const bool le = (bom == 0xFEFFU);
    if (!le && bom != 0xFFFEU) {
        return false;
    }
    const auto r16 = [&](size_t off) noexcept {
        return le ? msbt_detail::ReadLe16(sarc, off) : msbt_detail::ReadBe16(sarc, off);
    };
    const auto r32 = [&](size_t off) noexcept {
        return le ? msbt_detail::ReadLe32(sarc, off) : msbt_detail::ReadBe32(sarc, off);
    };
    const uint16_t headerSize = r16(0x04U);
    const uint32_t dataOffset = r32(0x0CU);
    if (headerSize + 12U > sarc.size() || dataOffset > sarc.size()) {
        return false;
    }
    if (sarc[headerSize] != 'S' || sarc[headerSize + 1U] != 'F' || sarc[headerSize + 2U] != 'A' ||
        sarc[headerSize + 3U] != 'T') {
        return false;
    }
    const uint16_t nodeCount = r16(headerSize + 6U);
    const size_t nodesBase = static_cast<size_t>(headerSize) + 12U;
    if (nodesBase + static_cast<size_t>(nodeCount) * 16U > sarc.size()) {
        return false;
    }
    for (uint16_t i = 0U; i < nodeCount; ++i) {
        const size_t noff = nodesBase + static_cast<size_t>(i) * 16U;
        const uint32_t nameHash = r32(noff);
        const uint32_t sRel = r32(noff + 8U);
        const uint32_t eRel = r32(noff + 12U);
        const size_t start = static_cast<size_t>(dataOffset) + sRel;
        const size_t end = static_cast<size_t>(dataOffset) + eRel;
        if (start <= end && end <= sarc.size()) {
            fn(nameHash, sarc.subspan(start, end - start));
        }
    }
    return true;
}

} // namespace StarboardCtr
