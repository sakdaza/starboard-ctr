#pragma once

#include "sm3dl_native_settings_menu.h"

#include <imgui.h>

#include <cstdint>
#include <string_view>

namespace Sm3dlNativeGame::SettingsMenuRuntime::Detail {

struct OverlayFonts {
    ImFont* Title = nullptr;
    ImFont* Text = nullptr;
    ImFont* Body = nullptr;
    ImFont* BodySmall = nullptr;
};

struct OverlayRuntimeSnapshot {
    bool Initialised = false;
    bool ButtonHints = true;
    bool MenuOpen = false;
    bool MiiPickerOpen = false;
    int FpsCounterPosition = 0;
    bool GpuTime = false;
    bool ClockOverlay = false;
    SettingsMenu::ShortcutCombo ActiveShortcutCombo = SettingsMenu::ShortcutCombo::L3R3;
    OverlayFonts Fonts{};
};

struct ShortcutHintOverlayMetrics {
    float BottomLeftStack = 0.0F;
    float BottomLeftRightX = 0.0F;
    float TopLeftStack = 0.0F;
};

[[nodiscard]] inline uint32_t DecodeUtf8Codepoint(const unsigned char*& p,
                                                  const unsigned char* end) noexcept {
    if (p >= end) return 0U;
    const unsigned char b0 = *p++;
    if (b0 < 0x80U) return b0;
    if ((b0 & 0xE0U) == 0xC0U && p < end && (p[0] & 0xC0U) == 0x80U) {
        const uint32_t cp = ((static_cast<uint32_t>(b0) & 0x1FU) << 6U) |
                            (static_cast<uint32_t>(p[0]) & 0x3FU);
        p += 1;
        return cp;
    }
    if ((b0 & 0xF0U) == 0xE0U && p + 1 < end &&
        (p[0] & 0xC0U) == 0x80U && (p[1] & 0xC0U) == 0x80U) {
        const uint32_t cp = ((static_cast<uint32_t>(b0) & 0x0FU) << 12U) |
                            ((static_cast<uint32_t>(p[0]) & 0x3FU) << 6U) |
                            (static_cast<uint32_t>(p[1]) & 0x3FU);
        p += 2;
        return cp;
    }
    if ((b0 & 0xF8U) == 0xF0U && p + 2 < end &&
        (p[0] & 0xC0U) == 0x80U && (p[1] & 0xC0U) == 0x80U && (p[2] & 0xC0U) == 0x80U) {
        const uint32_t cp = ((static_cast<uint32_t>(b0) & 0x07U) << 18U) |
                            ((static_cast<uint32_t>(p[0]) & 0x3FU) << 12U) |
                            ((static_cast<uint32_t>(p[1]) & 0x3FU) << 6U) |
                            (static_cast<uint32_t>(p[2]) & 0x3FU);
        p += 3;
        return cp;
    }
    return 0xFFFD;
}

// Computes exact rendered glyph ink bounds [MinX..MaxX] x [MinY..MaxY] directly
// from the static pre-built ImFont atlas (FindGlyph), deterministic from frame 0.
[[nodiscard]] inline StarboardCtr::TitleOverlayInkBounds MeasureImFontInkBounds(
    ImFont* font, float size, std::string_view text, float fauxBoldShiftX = 0.0F) noexcept {
    StarboardCtr::TitleOverlayInkBounds out{};
    if (font == nullptr) {
        out.LineH = size;
        return out;
    }
    const float effectiveSize = size > 0.0F ? size : font->FontSize;
    const float scale = (font->FontSize > 0.0F) ? (effectiveSize / font->FontSize) : 1.0F;
    out.LineH = effectiveSize;

    const auto* p = reinterpret_cast<const unsigned char*>(text.data());
    const auto* end = p + text.size();
    while (p < end) {
        const uint32_t cp = DecodeUtf8Codepoint(p, end);
        if (cp == '\r') continue;
        const ImWchar wc = (cp <= static_cast<uint32_t>(IM_UNICODE_CODEPOINT_MAX))
                               ? static_cast<ImWchar>(cp)
                               : static_cast<ImWchar>(0xFFFD);
        const ImFontGlyph* g = font->FindGlyph(wc);
        if (g == nullptr) continue;
        StarboardCtr::AccumulateTitleOverlayGlyphInk(
            out, g->X0, g->Y0, g->X1, g->Y1, g->AdvanceX, g->Visible != 0U, scale, fauxBoldShiftX);
    }
    return out;
}

// Emits glyph quads from the pre-built font atlas at exact float `pos` without
// ImFont::RenderText's IM_TRUNC snapping, keeping centered glyphs locked to
// fractional badge centres with zero 1-px motion jitter.
inline void DrawImFontTextExact(ImDrawList* list, ImFont* font, float size, ImVec2 pos,
                                ImU32 colour, std::string_view text) noexcept {
    if (list == nullptr || text.empty() || (colour & IM_COL32_A_MASK) == 0U) return;
    if (font == nullptr) font = ImGui::GetFont();
    if (font == nullptr || font->ContainerAtlas == nullptr) return;
    const float effectiveSize = size > 0.0F ? size : font->FontSize;
    const float scale = (font->FontSize > 0.0F) ? (effectiveSize / font->FontSize) : 1.0F;
    const ImU32 colUntinted = colour | ~IM_COL32_A_MASK;
    ImTextureID texId = font->ContainerAtlas->TexID;

    float penX = pos.x;
    float penY = pos.y;
    const auto* p = reinterpret_cast<const unsigned char*>(text.data());
    const auto* end = p + text.size();
    while (p < end) {
        const uint32_t cp = DecodeUtf8Codepoint(p, end);
        if (cp == '\n') {
            penX = pos.x;
            penY += effectiveSize;
            continue;
        }
        if (cp == '\r') continue;
        const ImWchar wc = (cp <= static_cast<uint32_t>(IM_UNICODE_CODEPOINT_MAX))
                               ? static_cast<ImWchar>(cp)
                               : static_cast<ImWchar>(0xFFFD);
        const ImFontGlyph* g = font->FindGlyph(wc);
        if (g == nullptr) continue;
        if (g->Visible && g->X1 > g->X0 && g->Y1 > g->Y0) {
            const float x1 = penX + g->X0 * scale;
            const float x2 = penX + g->X1 * scale;
            const float y1 = penY + g->Y0 * scale;
            const float y2 = penY + g->Y1 * scale;
            const ImU32 glyphCol = g->Colored ? colUntinted : colour;
            list->AddImage(texId, ImVec2(x1, y1), ImVec2(x2, y2),
                           ImVec2(g->U0, g->V0), ImVec2(g->U1, g->V1), glyphCol);
        }
        penX += g->AdvanceX * scale;
    }
}

OverlayRuntimeSnapshot SnapshotForOverlay() noexcept;
ShortcutHintOverlayMetrics& ShortcutHintOverlayMetricsRef() noexcept;

ImFont* ResolveBodyFont(const OverlayFonts& fonts, float size) noexcept;
void DrawOverlayBodyText(ImDrawList* list, const OverlayFonts& fonts, float size,
                         ImVec2 position, ImU32 colour, const char* text);
void DrawOverlayBodyTextCentered(ImDrawList* list, const OverlayFonts& fonts, float size,
                                 ImVec2 centre, ImU32 colour, const char* text);
void DrawOverlayButtonBadge(ImDrawList* list, const OverlayFonts& fonts, ImVec2 centre,
                            float iconSize, const char* label, ImU32 bg, ImU32 ink);
void DrawOverlayWideCapBadge(ImDrawList* list, const OverlayFonts& fonts, ImVec2 centre,
                             float iconSize, const char* label, ImU32 bg, ImU32 ink);
ImU32 ScaleOverlayAlpha(ImU32 col, float factor) noexcept;

} // namespace Sm3dlNativeGame::SettingsMenuRuntime::Detail
