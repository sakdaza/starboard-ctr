#include "starboard_title_overlay.h"
#include <cstdio>

#include "ctr_game_font.h"
#include "ctr_layout_image.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/sm3dl/pica_texture_predecode.h"
#include "fast/sm3dl/pica_ui_upscale.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/pica_texture_decode.h"
#include "sm3dl_native_settings_menu_runtime.h"

#include <algorithm>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace StarboardCtr {

uint32_t RegisterTitleOverlayTexture(uint32_t existingKey, std::span<const uint8_t> rgba8, uint32_t width,
                                     uint32_t height) {
    if (width == 0U || height == 0U || rgba8.size() < static_cast<size_t>(width) * height * 4U) {
        return 0U;
    }
    return Fast::Deko3dRegisterImGuiRgba8Texture(existingKey, rgba8.data(), width, height);
}

uint32_t RegisterTitleOverlayTextureMove(uint32_t existingKey, std::vector<uint8_t>&& rgba8, uint32_t width,
                                         uint32_t height) {
    if (width == 0U || height == 0U || rgba8.size() < static_cast<size_t>(width) * height * 4U) {
        return 0U;
    }
    return Fast::Deko3dRegisterImGuiRgba8TextureMove(existingKey, std::move(rgba8), width, height);
}

void UnregisterTitleOverlayTexture(uint32_t key) {
    if (key != 0U) {
        Fast::Deko3dUnregisterImGuiTexture(key);
    }
}

std::optional<std::vector<uint8_t>> ReadTitleGameFile(std::string_view path) {
    if (path.empty()) {
        return std::nullopt;
    }
#if defined(__SWITCH__)
    {
        std::string rel(path);
        while (!rel.empty() && rel.front() == '/') rel.erase(0U, 1U);
        const std::string modPath = "sdmc:/switch/albw/mods/albw_thai_fix/romfs/" + rel;
        if (std::FILE* mf = std::fopen(modPath.c_str(), "rb")) {
            std::fseek(mf, 0, SEEK_END);
            const long sz = std::ftell(mf);
            if (sz > 0) {
                std::fseek(mf, 0, SEEK_SET);
                std::vector<uint8_t> buf(static_cast<size_t>(sz));
                if (std::fread(buf.data(), 1U, buf.size(), mf) == buf.size()) {
                    std::fclose(mf);
                    return buf;
                }
            }
            std::fclose(mf);
        }
    }
#endif
    std::filesystem::path image;
    uint64_t offset = 0U;
    uint64_t size = 0U;
    if (path.empty() || !Sm3dlNativeGame::SettingsMenuRuntime::GetTitleGameRomFsLocation(image, offset, size)) {
        return std::nullopt;
    }
    return Sm3dlNativeGame::ReadCtrRomFsFile(image, offset, size, path);
}

std::optional<std::vector<uint8_t>> ReadTitleGameArchive(std::string_view path) {
    const auto packed = ReadTitleGameFile(path);
    if (!packed.has_value() || packed->empty()) {
        return std::nullopt;
    }
    return Sm3dlNativeGame::DecompressCtrYaz0(*packed);
}

std::string TitleActiveLanguageCode() {
    return Sm3dlNativeGame::SettingsMenuRuntime::ActiveUiLanguageCode();
}

uint64_t TitleOverlayAssetGeneration() noexcept {
    const auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    const uint64_t gen = pack.PackGeneration();
    const uint64_t ready = pack.IsIndexReady() ? 1ULL : 0ULL;
    const uint64_t upscale = Fast::Sm3dl::PicaUiUpscaleConfigured() ? 1ULL : 0ULL;
    return (gen << 2U) | (ready << 1U) | upscale;
}

float TitleOverlayVisualAlpha() noexcept {
    return Sm3dlNativeGame::SettingsMenuRuntime::TitleOverlayVisualAlphaValue();
}

namespace {

struct TitleLayoutArchiveCache {
    std::mutex Mutex;
    std::string Path;
    std::vector<uint8_t> Archive;
};

TitleLayoutArchiveCache& TitleLayoutArchive() noexcept {
    static TitleLayoutArchiveCache* cache = new TitleLayoutArchiveCache();
    return *cache;
}

bool EnsureLayoutArchiveCached(TitleLayoutArchiveCache& cache, std::string_view archivePath) {
    if (cache.Path == archivePath && !cache.Archive.empty()) {
        return true;
    }
    cache.Path.clear();
    cache.Archive.clear();
    const auto packed = ReadTitleGameFile(archivePath);
    if (!packed.has_value()) {
        return false;
    }
    auto archive = Sm3dlNativeGame::DecompressCtrYaz0(*packed);
    if (!archive.has_value() || archive->empty()) {
        return false;
    }
    cache.Archive = std::move(*archive);
    cache.Path.assign(archivePath);
    return true;
}

void DownscaleOverlayRgba8ToMaxExtent(std::vector<uint8_t>& rgba, uint32_t& width, uint32_t& height,
                                      uint32_t maxExtent) {
    if (maxExtent == 0U || width == 0U || height == 0U) {
        return;
    }
    while ((width > maxExtent || height > maxExtent) && (width > 1U || height > 1U)) {
        const uint32_t nextW = std::max<uint32_t>(1U, width >> 1U);
        const uint32_t nextH = std::max<uint32_t>(1U, height >> 1U);
        std::vector<uint8_t> down(static_cast<size_t>(nextW) * nextH * 4U);
        ::Sm3dl::Renderer::DownscaleRgba8HalfAlphaWeighted(rgba.data(), width, height, down.data());
        rgba = std::move(down);
        width = nextW;
        height = nextH;
    }
}

std::shared_ptr<const ::Sm3dl::Renderer::AzaharTextureReplacement> ResolveTitleOverlayPackTexture(
    ::Sm3dl::Renderer::AzaharTexturePackRuntime& pack,
    uint32_t width,
    uint32_t height,
    uint8_t picaFormat,
    std::span<const uint8_t> nativeBytes,
    std::vector<uint8_t>* decodedPicaRgba8 = nullptr,
    bool cacheForRenderer = false) {
    if (!pack.IsIndexReady() || !pack.HasIndexedTextures() ||
        width == 0U || height == 0U || width > 4096U || height > 4096U ||
        picaFormat > 13U || nativeBytes.empty()) {
        return nullptr;
    }
    ::Sm3dl::Renderer::AzaharTextureRequest req{};
    req.Width = static_cast<uint16_t>(width);
    req.Height = static_cast<uint16_t>(height);
    req.NativeFormat = picaFormat;
    req.MipLevel = 0U;
    req.NativeBytes = nativeBytes;
    req.UiTexture = true;
    req.CacheForRenderer = cacheForRenderer;

    std::vector<uint8_t> localRgba8;
    std::vector<uint8_t>& rgbaStorage = decodedPicaRgba8 != nullptr ? *decodedPicaRgba8 : localRgba8;
    const size_t expectedRgbaBytes = static_cast<size_t>(width) * height * 4U;
    const auto ensurePicaRgba8 = [&]() -> bool {
        if (rgbaStorage.size() >= expectedRgbaBytes) {
            return true;
        }
        rgbaStorage.clear();
        return ::Sm3dl::Renderer::DecodePicaTextureRgba8(picaFormat, width, height, nativeBytes, rgbaStorage) &&
               rgbaStorage.size() >= expectedRgbaBytes;
    };
    const auto validReplacement = [](const std::shared_ptr<const ::Sm3dl::Renderer::AzaharTextureReplacement>& rep) {
        return rep != nullptr && rep->Width > 0U && rep->Height > 0U && rep->Rgba8 != nullptr &&
               rep->Rgba8->size() >= static_cast<size_t>(rep->Width) * rep->Height * 4U;
    };

    if (pack.PackHasLegacyTextures() && picaFormat >= 5U && ensurePicaRgba8()) {
        req.NativeRgba8 = std::span<const uint8_t>(rgbaStorage).first(expectedRgbaBytes);
    }
    if (const auto rep = pack.ResolveOverlayRgba8(req); validReplacement(rep)) {
        return rep;
    }

    // Legacy-named textures inside use_new_hash packs (e.g. SM3DL UI/font
    // sheets): retry using exact PICA RGBA8 decode so A4/A8 hashes match
    // Azahar's (0, 0, 0, A) pixels.
    if (pack.PackUsesNewHash()) {
        if (picaFormat >= 5U) {
            if (!pack.MayHaveModernTexture(static_cast<uint16_t>(width), static_cast<uint16_t>(height),
                                           picaFormat) ||
                !ensurePicaRgba8()) {
                return nullptr;
            }
            req.NativeRgba8 = std::span<const uint8_t>(rgbaStorage).first(expectedRgbaBytes);
        }
        req.LegacyHashFallback = true;
        if (const auto rep = pack.ResolveOverlayRgba8(req); validReplacement(rep)) {
            return rep;
        }
    }
    return nullptr;
}

} // namespace

std::optional<TitleOverlayPixels> ReadTitleLayoutImage(std::string_view archivePath,
                                                       std::string_view imageName,
                                                       uint32_t maxExtent) {
    auto& cache = TitleLayoutArchive();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    if (!EnsureLayoutArchiveCached(cache, archivePath)) {
        return std::nullopt;
    }
    const auto file = Sm3dlNativeGame::FindCtrSarcFile(cache.Archive, imageName);
    if (!file.has_value()) {
        return std::nullopt;
    }
    if (maxExtent > 0U) {
        if (const auto header = Sm3dlNativeGame::ParseCtrLayoutImageHeader(*file); header.has_value()) {
            auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
            std::optional<Sm3dlNativeGame::CtrLayoutImage> storedNative;
            if (header->StoredBytes <= file->size()) {
                const bool cacheSmallUiIcon =
                    header->StoredWidth <= ::Sm3dl::Renderer::kAzaharOverlayCacheMaxNativeDim &&
                    header->StoredHeight <= ::Sm3dl::Renderer::kAzaharOverlayCacheMaxNativeDim;
                if (const auto rep = ResolveTitleOverlayPackTexture(
                        pack, header->StoredWidth, header->StoredHeight, header->PicaFormat,
                        std::span<const uint8_t>(file->data(), header->StoredBytes), nullptr, cacheSmallUiIcon);
                    rep != nullptr) {
                    if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                            *header, *rep->Rgba8, rep->Width, rep->Height, maxExtent);
                        extracted.has_value()) {
                        TitleOverlayPixels pixels;
                        pixels.Width = extracted->Width;
                        pixels.Height = extracted->Height;
                        pixels.Rgba8 = std::move(extracted->Rgba8);
                        return pixels;
                    }
                }
            }
            if (!storedNative.has_value()) {
                storedNative = Sm3dlNativeGame::DecodeCtrLayoutImageStored(*file);
            }
            if (storedNative.has_value()) {
                const uint32_t maxStored = std::max(storedNative->Width, storedNative->Height);
                if (Fast::Sm3dl::PicaUiUpscaleConfigured() && maxStored < maxExtent && maxStored <= 128U) {
                    const uint32_t scale = (maxStored * 4U <= maxExtent * 2U && maxStored <= 64U) ? 4U : 2U;
                    Fast::Sm3dl::PicaUiUpscaleResult upscaled;
                    if (Fast::Sm3dl::UpscalePicaUiRgba8(storedNative->Rgba8, storedNative->Width, storedNative->Height,
                                                        scale, false, false, upscaled) &&
                        !upscaled.Rgba8.empty()) {
                        if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                                *header, upscaled.Rgba8, upscaled.Width, upscaled.Height, maxExtent);
                            extracted.has_value()) {
                            TitleOverlayPixels pixels;
                            pixels.Width = extracted->Width;
                            pixels.Height = extracted->Height;
                            pixels.Rgba8 = std::move(extracted->Rgba8);
                            return pixels;
                        }
                    }
                }
                if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                        *header, storedNative->Rgba8, storedNative->Width, storedNative->Height, maxExtent);
                    extracted.has_value()) {
                    TitleOverlayPixels pixels;
                    pixels.Width = extracted->Width;
                    pixels.Height = extracted->Height;
                    pixels.Rgba8 = std::move(extracted->Rgba8);
                    return pixels;
                }
            }
        }
    }
    auto image = Sm3dlNativeGame::DecodeCtrLayoutImage(*file);
    if (!image.has_value()) {
        return std::nullopt;
    }
    TitleOverlayPixels pixels;
    pixels.Width = image->Width;
    pixels.Height = image->Height;
    pixels.Rgba8 = std::move(image->Rgba8);
    return pixels;
}

std::optional<TitleOverlayPixels> ReadTitleFontGlyph(std::string_view archivePath,
                                                     std::string_view fontName,
                                                     uint32_t charCode,
                                                     uint32_t maxExtent,
                                                     bool matchGameSheetScale) {
    auto& cache = TitleLayoutArchive();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    if (!EnsureLayoutArchiveCached(cache, archivePath)) {
        return std::nullopt;
    }
    const auto file = Sm3dlNativeGame::FindCtrSarcFile(cache.Archive, fontName);
    if (!file.has_value()) {
        return std::nullopt;
    }
    if (maxExtent > 0U) {
        if (const auto sheetInfo = Sm3dlNativeGame::ParseCtrFontGlyphSheet(*file, charCode);
            sheetInfo.has_value()) {
            auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
            if (sheetInfo->PicaFormat <= 13U &&
                sheetInfo->SheetDataOffset + sheetInfo->SheetByteSize <= file->size()) {
                if (const auto rep = ResolveTitleOverlayPackTexture(
                        pack, sheetInfo->SheetWidth, sheetInfo->SheetHeight,
                        static_cast<uint8_t>(sheetInfo->PicaFormat),
                        std::span<const uint8_t>(file->data() + sheetInfo->SheetDataOffset,
                                                 sheetInfo->SheetByteSize));
                    rep != nullptr) {
                    if (auto extracted = Sm3dlNativeGame::ExtractCtrFontGlyphFromSheetRgba8(
                            *sheetInfo, *rep->Rgba8, rep->Width, rep->Height);
                        extracted.has_value()) {
                        TitleOverlayPixels pixels;
                        pixels.Width = extracted->Width;
                        pixels.Height = extracted->Height;
                        pixels.Rgba8 = std::move(extracted->Rgba8);
                        return pixels;
                    }
                }
            }
        }
    }
    auto image = Sm3dlNativeGame::DecodeCtrFontGlyphRgba8(*file, charCode);
    if (!image.has_value()) {
        return std::nullopt;
    }
    if (maxExtent > 0U) {
        const uint32_t maxDim = std::max(image->Width, image->Height);
        // Without matchGameSheetScale tiny native font icons (<= 32 px, e.g.
        // PictureFont20) are always upscaled. With it the glyph gets the scale
        // the game's own sheet gets on the GPU, so a partner icon drawn beside
        // the game's glyph is never sharper or softer than it (Akokoo rc.9
        // item 4: with UI upscale off Mario's head was 1x and Luigi's 4x).
        const bool uiUpscaleOn = Fast::Sm3dl::PicaUiUpscaleConfigured();
        uint32_t sheetFactor = 1U;
        if (matchGameSheetScale && uiUpscaleOn) {
            if (const auto sheet = Sm3dlNativeGame::ParseCtrFontGlyphSheet(*file, charCode); sheet.has_value()) {
                sheetFactor = Fast::Sm3dl::PicaUiUpscaleFactor(sheet->SheetWidth, sheet->SheetHeight, 1U,
                                                               static_cast<uint8_t>(sheet->PicaFormat));
            }
        }
        if (const uint32_t scale =
                TitleFontGlyphUpscale(maxDim, maxExtent, uiUpscaleOn, sheetFactor, matchGameSheetScale);
            scale > 1U) {
            Fast::Sm3dl::PicaUiUpscaleResult upscaled;
            if (Fast::Sm3dl::UpscalePicaUiRgba8(image->Rgba8, image->Width, image->Height,
                                                scale, false, false, upscaled) &&
                !upscaled.Rgba8.empty()) {
                TitleOverlayPixels pixels;
                pixels.Width = upscaled.Width;
                pixels.Height = upscaled.Height;
                pixels.Rgba8 = std::move(upscaled.Rgba8);
                return pixels;
            }
        }
    }
    TitleOverlayPixels pixels;
    pixels.Width = image->Width;
    pixels.Height = image->Height;
    pixels.Rgba8 = std::move(image->Rgba8);
    return pixels;
}

std::optional<TitleOverlayPixels> DecodeTitlePicaTexture(std::span<const uint8_t> rawPica,
                                                         uint32_t width,
                                                         uint32_t height,
                                                         uint8_t picaFormat,
                                                         uint32_t maxExtent) {
    if (width == 0U || height == 0U || width > 1024U || height > 1024U ||
        picaFormat > 13U || rawPica.empty()) {
        return std::nullopt;
    }
    const auto expectedBytes = Fast::Sm3dl::PicaTextureEncodedMipSize(picaFormat, width, height);
    if (!expectedBytes.has_value() || *expectedBytes == 0U || rawPica.size() < *expectedBytes) {
        return std::nullopt;
    }
    const std::span<const uint8_t> baseBytes = rawPica.first(*expectedBytes);
    std::vector<uint8_t> nativeRgba8;
    const auto ensureNativeDecoded = [&]() -> bool {
        if (!nativeRgba8.empty()) {
            return true;
        }
        return ::Sm3dl::Renderer::DecodePicaTextureRgba8(picaFormat, width, height, baseBytes, nativeRgba8) &&
               nativeRgba8.size() >= static_cast<size_t>(width) * height * 4U;
    };

    auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    const bool cacheSmallUiIcon =
        width <= ::Sm3dl::Renderer::kAzaharOverlayCacheMaxNativeDim &&
        height <= ::Sm3dl::Renderer::kAzaharOverlayCacheMaxNativeDim;
    if (const auto rep = ResolveTitleOverlayPackTexture(
            pack, width, height, picaFormat, baseBytes, &nativeRgba8, cacheSmallUiIcon);
        rep != nullptr) {
        TitleOverlayPixels pixels;
        pixels.Width = rep->Width;
        pixels.Height = rep->Height;
        pixels.Rgba8.assign(rep->Rgba8->begin(),
                            rep->Rgba8->begin() +
                                static_cast<std::ptrdiff_t>(static_cast<size_t>(rep->Width) * rep->Height * 4U));
        DownscaleOverlayRgba8ToMaxExtent(pixels.Rgba8, pixels.Width, pixels.Height, maxExtent);
        return pixels;
    }

    if (!ensureNativeDecoded()) {
        return std::nullopt;
    }
    TitleOverlayPixels pixels;
    pixels.Width = width;
    pixels.Height = height;
    pixels.Rgba8 = std::move(nativeRgba8);
    if (maxExtent > 0U) {
        const uint32_t maxDim = std::max(pixels.Width, pixels.Height);
        if (Fast::Sm3dl::PicaUiUpscaleConfigured() && maxDim < maxExtent && maxDim <= 128U) {
            const uint32_t scale = (maxDim * 4U <= maxExtent * 2U && maxDim <= 64U) ? 4U : 2U;
            Fast::Sm3dl::PicaUiUpscaleResult upscaled;
            if (Fast::Sm3dl::UpscalePicaUiRgba8(pixels.Rgba8, pixels.Width, pixels.Height,
                                                scale, false, false, upscaled) &&
                !upscaled.Rgba8.empty()) {
                pixels.Width = upscaled.Width;
                pixels.Height = upscaled.Height;
                pixels.Rgba8 = std::move(upscaled.Rgba8);
            }
        }
        DownscaleOverlayRgba8ToMaxExtent(pixels.Rgba8, pixels.Width, pixels.Height, maxExtent);
    }
    return pixels;
}

void ReleaseTitleLayoutArchive() {
    auto& cache = TitleLayoutArchive();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    cache.Path.clear();
    cache.Archive.clear();
    cache.Archive.shrink_to_fit();
}

void DownscaleOverlayRgba8ToMaxExtent(std::vector<uint8_t>& rgba, uint32_t& width, uint32_t& height,
                                      uint32_t maxExtent) {
    if (maxExtent == 0U || width == 0U || height == 0U) {
        return;
    }
    while ((width > maxExtent || height > maxExtent) && (width > 1U || height > 1U)) {
        const uint32_t nextW = std::max<uint32_t>(1U, width >> 1U);
        const uint32_t nextH = std::max<uint32_t>(1U, height >> 1U);
        std::vector<uint8_t> down(static_cast<size_t>(nextW) * nextH * 4U);
        ::Sm3dl::Renderer::DownscaleRgba8HalfAlphaWeighted(rgba.data(), width, height, down.data());
        rgba = std::move(down);
        width = nextW;
        height = nextH;
    }
}

} // namespace StarboardCtr
