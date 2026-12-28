// Host unit tests for built-in 2D UI, font, and artwork upscaling (pica_ui_upscale.h).
#include "fast/sm3dl/pica_ui_upscale.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

int gFailures = 0;

void Check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++gFailures;
    }
}

std::vector<uint8_t> MakeRgba(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    std::vector<uint8_t> data(static_cast<size_t>(w) * h * 4U);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        data[i * 4U + 0U] = r;
        data[i * 4U + 1U] = g;
        data[i * 4U + 2U] = b;
        data[i * 4U + 3U] = a;
    }
    return data;
}

uint8_t Quantize4Bit(float v) {
    const int q = std::clamp(static_cast<int>(std::lround(std::clamp(v, 0.0F, 1.0F) * 15.0F)), 0, 15);
    return static_cast<uint8_t>(q * 17);
}

} // namespace

int main() {
    using namespace Fast::Sm3dl;

    // 1. Format-aware scale factor selection and 8 MiB ceiling invariant.
    Check(PicaUiUpscaleFactor(64U, 64U, 4U) == 1U, "mipmapped color texture stays 1x");
    Check(PicaUiUpscaleFactor(64U, 64U, 2U, 11U) == 1U, "mipmapped A4 texture stays 1x");
    Check(PicaUiUpscaleFactor(64U, 64U, 2U, 9U) == 1U, "mipmapped LA4 texture stays 1x");
    Check(PicaUiUpscaleFactor(8U, 8U, 1U) == 1U, "8x8 fade strip stays 1x");
    Check(PicaUiUpscaleFactor(8U, 64U, 1U) == 1U, "8x64 wipe strip stays 1x");
    Check(PicaUiUpscaleFactor(8U, 64U, 1U, 11U) == 1U, "8x64 A4 strip stays 1x");
    Check(PicaUiUpscaleFactor(1024U, 512U, 1U) == 1U, "oversized color texture stays 1x");
    Check(PicaUiUpscaleFactor(16U, 16U, 1U) == 4U, "16x16 icon upscales 4x");
    Check(PicaUiUpscaleFactor(64U, 64U, 1U) == 4U, "64x64 HUD icon upscales 4x");
    Check(PicaUiUpscaleFactor(64U, 128U, 1U) == 4U, "64x128 sheet upscales 4x");
    Check(PicaUiUpscaleFactor(128U, 128U, 1U) == 4U, "128x128 sheet upscales 4x");
    Check(PicaUiUpscaleFactor(256U, 128U, 1U) == 4U, "256x128 color atlas upgrades to 4x");
    Check(PicaUiUpscaleFactor(256U, 256U, 1U) == 4U, "256x256 color atlas upgrades to 4x");
    Check(PicaUiUpscaleFactor(32U, 256U, 1U, 4U) == 4U, "32x256 RGBA4444 glyph strip upscales 4x");
    Check(PicaUiUpscaleFactor(256U, 256U, 1U, 4U) == 4U, "256x256 RGBA4444 atlas upscales 4x");
    Check(PicaUiUpscaleFactor(512U, 256U, 1U, 12U) == 2U, "512x256 ETC1 artwork upscales 2x");
    Check(PicaUiUpscaleFactor(512U, 512U, 1U, 0U) == 2U, "512x512 RGBA8 sheet upscales 2x");
    Check(PicaUiUpscaleFactor(512U, 512U, 1U, 11U) == 4U, "512x512 A4 font sheet upscales 4x");
    Check(PicaUiUpscaleFactor(512U, 512U, 1U, 8U) == 4U, "512x512 A8 font sheet upscales 4x");
    Check(PicaUiUpscaleFactor(512U, 512U, 1U, 10U) == 4U, "512x512 L4 mask sheet upscales 4x");
    Check(PicaUiUpscaleFactor(512U, 512U, 1U, 7U) == 4U, "512x512 L8 mask sheet upscales 4x");
    Check(PicaUiUpscaleFactor(512U, 512U, 1U, 9U) == 4U, "512x512 LA4 outlined font sheet upscales 4x");
    Check(PicaUiUpscaleFactor(512U, 512U, 1U, 5U) == 4U, "512x512 LA8 outlined font sheet upscales 4x");
    Check(PicaUiUpscaleFactor(1024U, 512U, 1U, 11U) == 4U, "1024x512 A4 sheet upscales 4x");
    Check(PicaUiUpscaleFactor(512U, 1024U, 1U, 11U) == 4U, "512x1024 A4 sheet upscales 4x");
    Check(PicaUiUpscaleFactor(1024U, 512U, 1U, 9U) == 2U, "1024x512 LA4 sheet upscales 2x");
    Check(PicaUiUpscaleFactor(1024U, 1024U, 1U, 11U) == 2U, "1024x1024 A4 sheet upscales 2x");
    Check(PicaUiUpscaleFactor(1024U, 1024U, 1U, 9U) == 1U, "1024x1024 LA4 sheet stays 1x");

    {
        bool allWithin8MiB = true;
        const uint32_t dims[] = {16U, 32U, 64U, 128U, 256U, 512U, 1024U};
        for (uint8_t fmt = 0U; fmt <= 13U; ++fmt) {
            const PicaUiUpscaleFormat outFmt = PicaUiUpscaleFormatForNative(fmt);
            const uint64_t bpp = (outFmt == PicaUiUpscaleFormat::R8Alpha || outFmt == PicaUiUpscaleFormat::R8Luminance)
                                     ? 1ULL
                                     : (outFmt == PicaUiUpscaleFormat::Rg8LuminanceAlpha ? 2ULL : 4ULL);
            for (const uint32_t w : dims) {
                for (const uint32_t h : dims) {
                    const uint32_t s = PicaUiUpscaleFactor(w, h, 1U, fmt);
                    if (s > 1U) {
                        const uint64_t outBytes = static_cast<uint64_t>(w) * s * h * s * bpp;
                        if (outBytes > kPicaUiMaxOutputBytes) {
                            allWithin8MiB = false;
                        }
                    }
                }
            }
        }
        Check(allWithin8MiB, "every upscaled format/dimension combination fits <= 8 MiB");
    }

    // 2. Flat color preservation (zero drift, exact RGB/A) + Mip1.
    {
        const auto src = MakeRgba(16U, 16U, 240U, 180U, 40U, 255U);
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiRgba8(src, 16U, 16U, 4U, false, false, out), "flat 4x upscale succeeds");
        Check(out.Format == PicaUiUpscaleFormat::Rgba8 && out.CompactPixels.empty(), "flat 4x uses Rgba8 format");
        Check(out.Width == 64U && out.Height == 64U && out.Rgba8.size() == 64U * 64U * 4U, "flat 4x dimensions");
        Check(out.Mip1Width == 32U && out.Mip1Height == 32U && out.Mip1Pixels.size() == 32U * 32U * 4U,
              "flat 4x generates Mip1");
        bool exact = true;
        for (size_t i = 0; i < 64U * 64U; ++i) {
            if (out.Rgba8[i * 4U + 0U] != 240U || out.Rgba8[i * 4U + 1U] != 180U ||
                out.Rgba8[i * 4U + 2U] != 40U || out.Rgba8[i * 4U + 3U] != 255U) {
                exact = false;
                break;
            }
        }
        bool mip1Exact = true;
        for (size_t i = 0; i < 32U * 32U; ++i) {
            if (out.Mip1Pixels[i * 4U + 0U] != 240U || out.Mip1Pixels[i * 4U + 1U] != 180U ||
                out.Mip1Pixels[i * 4U + 2U] != 40U || out.Mip1Pixels[i * 4U + 3U] != 255U) {
                mip1Exact = false;
                break;
            }
        }
        Check(exact && mip1Exact, "flat opaque texture preserved exactly in mip0 and mip1");
    }

    // 3. Alpha-border halo safety: bright yellow sprite over transparent black (0,0,0,0)
    // must NEVER pull dark gray/black into translucent edge pixels or adjacent bleed texels.
    {
        auto src = MakeRgba(16U, 16U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 4U; y < 12U; ++y) {
            for (uint32_t x = 4U; x < 12U; ++x) {
                const size_t i = (static_cast<size_t>(y) * 16U + x) * 4U;
                src[i + 0U] = 255U;
                src[i + 1U] = 220U;
                src[i + 2U] = 32U;
                src[i + 3U] = 255U;
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiRgba8(src, 16U, 16U, 2U, false, false, out), "alpha-border 2x upscale succeeds");
        bool noDarkFringe = true;
        uint32_t visibleCount = 0U;
        uint32_t bledZeroAlphaCount = 0U;
        for (size_t i = 0; i < 32U * 32U; ++i) {
            const uint8_t r = out.Rgba8[i * 4U + 0U];
            const uint8_t g = out.Rgba8[i * 4U + 1U];
            const uint8_t b = out.Rgba8[i * 4U + 2U];
            const uint8_t a = out.Rgba8[i * 4U + 3U];
            if (a > 0U) {
                ++visibleCount;
                if (r < 250U || g < 215U || b < 28U || b > 36U) {
                    noDarkFringe = false;
                    break;
                }
            } else if (r > 240U && g > 200U) {
                ++bledZeroAlphaCount;
            }
        }
        Check(noDarkFringe && visibleCount >= 16U * 16U, "no dark fringe on sprite edges");
        Check(bledZeroAlphaCount > 0, "adjacent alpha=0 border texels receive RGB bleed for bilinear safety");
    }

    // 4. Centered UV symmetry (zero UV shift) at 2x and 4x across Rgba8, A4, and LA4.
    {
        auto src = MakeRgba(16U, 16U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 4U; y < 12U; ++y) {
            for (uint32_t x = 4U; x < 12U; ++x) {
                const size_t i = (static_cast<size_t>(y) * 16U + x) * 4U;
                src[i + 0U] = 255U;
                src[i + 1U] = 255U;
                src[i + 2U] = 255U;
                src[i + 3U] = 255U;
            }
        }
        PicaUiUpscaleResult out2;
        Check(UpscalePicaUiRgba8(src, 16U, 16U, 2U, false, false, out2), "centered symmetry 2x succeeds");
        bool sym2 = true;
        for (uint32_t y = 0U; y < 32U && sym2; ++y) {
            for (uint32_t x = 0U; x < 32U; ++x) {
                const uint8_t a1 = out2.Rgba8[(static_cast<size_t>(y) * 32U + x) * 4U + 3U];
                const uint8_t a2 = out2.Rgba8[(static_cast<size_t>(y) * 32U + (31U - x)) * 4U + 3U];
                const uint8_t a3 = out2.Rgba8[(static_cast<size_t>(31U - y) * 32U + x) * 4U + 3U];
                if (a1 != a2 || a1 != a3) {
                    sym2 = false;
                    break;
                }
            }
        }
        Check(sym2, "centered 2x evaluation preserves exact horizontal and vertical symmetry");

        PicaUiUpscaleResult out4A4;
        Check(UpscalePicaUiForFormat(src, 11U, 16U, 16U, 4U, false, false, out4A4), "centered symmetry 4x A4 succeeds");
        Check(out4A4.Format == PicaUiUpscaleFormat::R8Alpha && out4A4.Rgba8.empty() &&
                  out4A4.CompactPixels.size() == 64U * 64U,
              "4x A4 emits compact R8Alpha");
        bool sym4 = true;
        for (uint32_t y = 0U; y < 64U && sym4; ++y) {
            for (uint32_t x = 0U; x < 64U; ++x) {
                const uint8_t v1 = out4A4.CompactPixels[static_cast<size_t>(y) * 64U + x];
                const uint8_t v2 = out4A4.CompactPixels[static_cast<size_t>(y) * 64U + (63U - x)];
                const uint8_t v3 = out4A4.CompactPixels[static_cast<size_t>(63U - y) * 64U + x];
                if (v1 != v2 || v1 != v3) {
                    sym4 = false;
                    break;
                }
            }
        }
        Check(sym4, "centered 4x A4 evaluation preserves exact horizontal and vertical symmetry");
    }

    // 5. Diagonal 45-degree edge reconstruction: diagonal step stays smooth without jagged corner overhang.
    {
        auto src = MakeRgba(16U, 16U, 20U, 20U, 20U, 255U);
        for (uint32_t y = 0U; y < 16U; ++y) {
            for (uint32_t x = 0U; x <= y; ++x) {
                const size_t i = (static_cast<size_t>(y) * 16U + x) * 4U;
                src[i + 0U] = 240U;
                src[i + 1U] = 240U;
                src[i + 2U] = 240U;
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiRgba8(src, 16U, 16U, 2U, false, false, out), "diagonal 2x succeeds");
        const uint8_t cornerOut = out.Rgba8[(16U * 32U + 17U) * 4U];
        const uint8_t interiorOut = out.Rgba8[(17U * 32U + 16U) * 4U];
        Check(cornerOut < 205U && cornerOut > 70U && interiorOut > 225U,
              "45-degree diagonal corner smooths along edge while keeping interior crisp");
    }

    // 6. 2:1 slanted anti-aliased A4 stroke smoothness (< 0.4 out-px deviation, crisp AA width).
    {
        constexpr uint32_t kW = 32U;
        constexpr uint32_t kH = 32U;
        auto src = MakeRgba(kW, kH, 0U, 0U, 0U, 0U);
        // Analytic half-plane boundary: y_c = 0.5 * x_c + 8.0, unit normal (-1, 2) / sqrt(5).
        const float invNorm = 1.0F / std::sqrt(5.0F);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const float xc = static_cast<float>(x) + 0.5F;
                const float yc = static_cast<float>(y) + 0.5F;
                const float signedDist = (yc - (0.5F * xc + 8.0F)) * 2.0F * invNorm;
                const float cov = std::clamp(signedDist + 0.5F, 0.0F, 1.0F);
                src[(static_cast<size_t>(y) * kW + x) * 4U + 3U] = Quantize4Bit(cov);
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiForFormat(src, 11U, kW, kH, 4U, false, false, out), "2:1 slanted A4 4x succeeds");
        Check(out.Format == PicaUiUpscaleFormat::R8Alpha && out.Width == kW * 4U && out.Height == kH * 4U,
              "2:1 slanted A4 output format/dimensions");
        float maxDev = 0.0F;
        uint32_t maxAaPixels = 0U;
        for (uint32_t ox = 16U; ox < kW * 4U - 16U; ++ox) {
            const float xNative = (static_cast<float>(ox) + 0.5F) * 0.25F;
            const float expectedYOut = (0.5F * xNative + 8.0F) * 4.0F;
            float foundYOut = -1.0F;
            uint32_t aaCount = 0U;
            for (uint32_t oy = 8U; oy + 1U < kH * 4U - 8U; ++oy) {
                const float v0 = static_cast<float>(out.CompactPixels[static_cast<size_t>(oy) * out.Width + ox]);
                const float v1 = static_cast<float>(out.CompactPixels[static_cast<size_t>(oy + 1U) * out.Width + ox]);
                if (v0 > 38.0F && v0 < 217.0F) {
                    ++aaCount;
                }
                if (foundYOut < 0.0F && v0 <= 127.5F && v1 >= 127.5F && v1 > v0) {
                    const float frac = (127.5F - v0) / (v1 - v0);
                    foundYOut = static_cast<float>(oy) + 0.5F + frac;
                }
            }
            if (foundYOut >= 0.0F) {
                maxDev = std::max(maxDev, std::abs(foundYOut - expectedYOut));
            } else {
                maxDev = 99.0F;
            }
            maxAaPixels = std::max(maxAaPixels, aaCount);
        }
        Check(maxDev < 0.4F, "2:1 slanted A4 contour stays within 0.4 out-px of analytic line");
        Check(maxAaPixels <= 3U, "2:1 slanted A4 contour maintains crisp anti-aliased transition width");
    }

    // 7. LA4 1px black-outlined white glyph preservation (unbroken ~4px outline, zero outer white fringe).
    {
        constexpr uint32_t kW = 24U;
        constexpr uint32_t kH = 24U;
        auto src = MakeRgba(kW, kH, 0U, 0U, 0U, 0U);
        // 1px black outline at [6..17]x[6..17], white core at [7..16]x[7..16].
        for (uint32_t y = 6U; y <= 17U; ++y) {
            for (uint32_t x = 6U; x <= 17U; ++x) {
                const bool core = (x >= 7U && x <= 16U && y >= 7U && y <= 16U);
                const uint8_t l = core ? 255U : 0U;
                const size_t idx = (static_cast<size_t>(y) * kW + x) * 4U;
                src[idx + 0U] = l;
                src[idx + 1U] = l;
                src[idx + 2U] = l;
                src[idx + 3U] = 255U;
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiForFormat(src, 9U, kW, kH, 4U, false, false, out), "LA4 outlined glyph 4x succeeds");
        Check(out.Format == PicaUiUpscaleFormat::Rg8LuminanceAlpha && out.Rgba8.empty() &&
                  out.CompactPixels.size() == (kW * 4U) * (kH * 4U) * 2U,
              "LA4 emits compact Rg8LuminanceAlpha");
        // Measure left and right black outline thickness along the horizontal center row.
        const uint32_t midY = (kH * 4U) / 2U;
        uint32_t leftOutlinePx = 0U;
        uint32_t rightOutlinePx = 0U;
        bool outerWhiteFringe = false;
        for (uint32_t x = 0U; x < kW * 4U; ++x) {
            const size_t p = (static_cast<size_t>(midY) * out.Width + x) * 2U;
            const uint8_t l = out.CompactPixels[p + 0U];
            const uint8_t a = out.CompactPixels[p + 1U];
            if (a >= 128U && l <= 64U) {
                if (x < out.Width / 2U) {
                    ++leftOutlinePx;
                } else {
                    ++rightOutlinePx;
                }
            }
            if ((x < 26U || x >= out.Width - 26U) && a > 0U && l > 16U) {
                outerWhiteFringe = true;
            }
        }
        Check(leftOutlinePx >= 3U && leftOutlinePx <= 5U && rightOutlinePx >= 3U && rightOutlinePx <= 5U,
              "LA4 1px black outline preserves unbroken ~4px width at 4x");
        Check(!outerWhiteFringe, "LA4 outlined glyph has zero outer white fringe");
    }

    // 8. LA4 non-outlined white glyph halo-free check (L >= 248 wherever A > 0).
    {
        constexpr uint32_t kW = 24U;
        constexpr uint32_t kH = 24U;
        auto src = MakeRgba(kW, kH, 0U, 0U, 0U, 0U);
        for (uint32_t y = 6U; y <= 17U; ++y) {
            for (uint32_t x = 6U; x <= 17U; ++x) {
                const bool border = (x == 6U || x == 17U || y == 6U || y == 17U);
                const size_t idx = (static_cast<size_t>(y) * kW + x) * 4U;
                src[idx + 0U] = 255U;
                src[idx + 1U] = 255U;
                src[idx + 2U] = 255U;
                src[idx + 3U] = border ? 136U : 255U;
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiForFormat(src, 9U, kW, kH, 4U, false, false, out), "LA4 white glyph 4x succeeds");
        bool haloFree = true;
        uint32_t visibleCount = 0U;
        for (size_t i = 0U; i < static_cast<size_t>(out.Width) * out.Height; ++i) {
            const uint8_t l = out.CompactPixels[i * 2U + 0U];
            const uint8_t a = out.CompactPixels[i * 2U + 1U];
            if (a > 0U) {
                ++visibleCount;
                if (l < 248U) {
                    haloFree = false;
                    break;
                }
            }
        }
        Check(haloFree && visibleCount > 0U, "LA4 non-outlined white glyph keeps L >= 248 wherever A > 0");
    }

    // 9. RGBA4444 colored outlined digit (smooth contour + unbroken dark outline + smooth interior gradient).
    {
        constexpr uint32_t kW = 24U;
        constexpr uint32_t kH = 24U;
        auto src = MakeRgba(kW, kH, 0U, 0U, 0U, 0U);
        for (uint32_t y = 4U; y <= 19U; ++y) {
            for (uint32_t x = 6U; x <= 17U; ++x) {
                const bool isOutline = (x == 6U || x == 17U || y == 4U || y == 19U);
                const size_t idx = (static_cast<size_t>(y) * kW + x) * 4U;
                if (isOutline) {
                    src[idx + 0U] = 17U;
                    src[idx + 1U] = 17U;
                    src[idx + 2U] = 17U;
                    src[idx + 3U] = 255U;
                } else {
                    const float t = static_cast<float>(y - 5U) / 13.0F;
                    src[idx + 0U] = 255U;
                    src[idx + 1U] = Quantize4Bit(1.0F - 0.55F * t);
                    src[idx + 2U] = 34U;
                    src[idx + 3U] = 255U;
                }
            }
        }
        PicaUiUpscaleResult out;
        Check(UpscalePicaUiForFormat(src, 4U, kW, kH, 4U, false, false, out), "RGBA4444 colored digit 4x succeeds");
        Check(out.Format == PicaUiUpscaleFormat::Rgba8 && out.CompactPixels.empty(),
              "RGBA4444 emits Rgba8 format");
        // Verify unbroken dark outline on left/right edges at mid-height.
        const uint32_t midY = (kH * 4U) / 2U;
        uint32_t leftDark = 0U;
        uint32_t rightDark = 0U;
        for (uint32_t x = 0U; x < out.Width; ++x) {
            const size_t idx = (static_cast<size_t>(midY) * out.Width + x) * 4U;
            const uint8_t r = out.Rgba8[idx + 0U];
            const uint8_t g = out.Rgba8[idx + 1U];
            const uint8_t b = out.Rgba8[idx + 2U];
            const uint8_t a = out.Rgba8[idx + 3U];
            if (a >= 128U && r <= 72U && g <= 72U && b <= 72U) {
                if (x < out.Width / 2U) {
                    ++leftDark;
                } else {
                    ++rightDark;
                }
            }
        }
        Check(leftDark >= 3U && rightDark >= 3U, "RGBA4444 colored digit preserves unbroken dark outline at 4x");
        // Verify smooth monotonic vertical interior green gradient along center column.
        const uint32_t midX = (kW * 4U) / 2U;
        bool smoothGrad = true;
        uint8_t prevG = 255U;
        for (uint32_t y = 26U; y <= 70U; ++y) {
            const size_t idx = (static_cast<size_t>(y) * out.Width + midX) * 4U;
            const uint8_t g = out.Rgba8[idx + 1U];
            if (g > prevG + 2U) {
                smoothGrad = false;
                break;
            }
            prevG = g;
        }
        const uint8_t topG = out.Rgba8[(26U * out.Width + midX) * 4U + 1U];
        const uint8_t botG = out.Rgba8[(70U * out.Width + midX) * 4U + 1U];
        Check(smoothGrad && topG > 220U && botG < 140U,
              "RGBA4444 colored digit preserves smooth interior vertical gradient");
    }

    // 10. Fine detail & soft-feature preservation:
    // - 1x1 dot (> 180 center)
    // - 1px vertical stroke (exact 4px width at 4x)
    // - soft A=90 drop shadow (within +-12)
    // - monotonic smooth gradient
    {
        // 1x1 isolated dot in A4.
        auto dotSrc = MakeRgba(16U, 16U, 0U, 0U, 0U, 0U);
        dotSrc[(8U * 16U + 8U) * 4U + 3U] = 255U;
        PicaUiUpscaleResult dotOut;
        Check(UpscalePicaUiForFormat(dotSrc, 11U, 16U, 16U, 4U, false, false, dotOut), "1x1 dot 4x succeeds");
        const uint8_t dotCenter = dotOut.CompactPixels[(8U * 4U + 1U) * dotOut.Width + (8U * 4U + 1U)];
        Check(dotCenter > 180U, "thin 1x1 dot center preserved > 180 at 4x");

        // 1px vertical stroke in A4.
        auto strokeSrc = MakeRgba(16U, 16U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 0U; y < 16U; ++y) {
            strokeSrc[(y * 16U + 8U) * 4U + 3U] = 255U;
        }
        PicaUiUpscaleResult strokeOut;
        Check(UpscalePicaUiForFormat(strokeSrc, 11U, 16U, 16U, 4U, false, false, strokeOut),
              "1px vertical stroke 4x succeeds");
        uint32_t strokeWidthPx = 0U;
        for (uint32_t x = 0U; x < strokeOut.Width; ++x) {
            if (strokeOut.CompactPixels[32U * strokeOut.Width + x] >= 128U) {
                ++strokeWidthPx;
            }
        }
        Check(strokeWidthPx == 4U, "1px vertical stroke preserves exact 4px width at 4x");

        // Soft A=90 drop shadow preservation (+-12).
        auto shadowSrc = MakeRgba(16U, 16U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 4U; y < 12U; ++y) {
            for (uint32_t x = 4U; x < 12U; ++x) {
                shadowSrc[(y * 16U + x) * 4U + 3U] = 90U;
            }
        }
        PicaUiUpscaleResult shadowOut;
        Check(UpscalePicaUiForFormat(shadowSrc, 8U, 16U, 16U, 4U, false, false, shadowOut),
              "soft drop shadow 4x succeeds");
        bool shadowPreserved = true;
        for (uint32_t y = 22U; y < 42U && shadowPreserved; ++y) {
            for (uint32_t x = 22U; x < 42U; ++x) {
                const uint8_t a = shadowOut.CompactPixels[y * shadowOut.Width + x];
                if (a < 78U || a > 102U) {
                    shadowPreserved = false;
                    break;
                }
            }
        }
        Check(shadowPreserved, "soft A=90 drop shadow preserved within +-12");

        // Monotonic smooth gradient preservation in L8.
        auto gradSrc = MakeRgba(32U, 16U, 0U, 0U, 0U, 255U);
        for (uint32_t y = 0U; y < 16U; ++y) {
            for (uint32_t x = 0U; x < 32U; ++x) {
                const uint8_t v = static_cast<uint8_t>((x * 255U + 15U) / 31U);
                const size_t idx = (y * 32U + x) * 4U;
                gradSrc[idx + 0U] = v;
                gradSrc[idx + 1U] = v;
                gradSrc[idx + 2U] = v;
            }
        }
        PicaUiUpscaleResult gradOut;
        Check(UpscalePicaUiForFormat(gradSrc, 7U, 32U, 16U, 4U, false, false, gradOut),
              "L8 smooth gradient 4x succeeds");
        Check(gradOut.Format == PicaUiUpscaleFormat::R8Luminance, "L8 emits R8Luminance");
        bool monotonic = true;
        for (uint32_t x = 1U; x < gradOut.Width; ++x) {
            const uint8_t prev = gradOut.CompactPixels[32U * gradOut.Width + (x - 1U)];
            const uint8_t cur = gradOut.CompactPixels[32U * gradOut.Width + x];
            if (cur < prev) {
                monotonic = false;
                break;
            }
        }
        Check(monotonic && gradOut.CompactPixels[32U * gradOut.Width] == 0U &&
                  gradOut.CompactPixels[32U * gradOut.Width + gradOut.Width - 1U] == 255U,
              "monotonic smooth gradient preserved without banding or inversion");
    }

    // 11. Mip1 budget rule: 512x512 A4 @ 4x -> 2048x2048 R8 (4 MiB + 1 MiB Mip1 = 5 MiB <= 8 MiB),
    // while 512x512 LA4 @ 4x -> 2048x2048 RG8 (8 MiB base, Mip1 omitted so total stays <= 8 MiB).
    {
        const auto blank = MakeRgba(512U, 512U, 0U, 0U, 0U, 0U);
        PicaUiUpscaleResult a4Big;
        Check(UpscalePicaUiForFormat(blank, 11U, 512U, 512U, 4U, false, false, a4Big),
              "512x512 A4 4x succeeds");
        Check(a4Big.Format == PicaUiUpscaleFormat::R8Alpha && a4Big.CompactPixels.size() == (4ULL << 20) &&
                  a4Big.Mip1Width == 1024U && a4Big.Mip1Height == 1024U && a4Big.Mip1Pixels.size() == (1ULL << 20) &&
                  a4Big.TotalPixelBytes() <= kPicaUiMaxOutputBytes,
              "512x512 A4 4x produces 4 MiB R8 + 1 MiB Mip1");

        PicaUiUpscaleResult la4Big;
        Check(UpscalePicaUiForFormat(blank, 9U, 512U, 512U, 4U, false, false, la4Big),
              "512x512 LA4 4x succeeds");
        Check(la4Big.Format == PicaUiUpscaleFormat::Rg8LuminanceAlpha && la4Big.CompactPixels.size() == (8ULL << 20) &&
                  la4Big.Mip1Width == 0U && la4Big.Mip1Height == 0U && la4Big.Mip1Pixels.empty() &&
                  la4Big.TotalPixelBytes() <= kPicaUiMaxOutputBytes,
              "512x512 LA4 4x produces 8 MiB RG8 and omits Mip1 to stay <= 8 MiB");
    }

    // 12. Setting parser checks.
    Check(ParsePicaUiUpscaleSetting("1\n", false) == true, "parse 1");
    Check(ParsePicaUiUpscaleSetting("0\n", true) == false, "parse 0");
    Check(ParsePicaUiUpscaleSetting("  \n", true) == true, "parse blank fallback");

    // 13. Async background worker: RGBA8 queue, deduplication, compact A4/LA4 dispatch,
    // encoded decode, and failed state.
    {
        PicaUiUpscaleWorker worker;
        const auto waitReady = [&](const PicaUiUpscaleKey& key) {
            for (int i = 0; i < 400; ++i) {
                const auto st = worker.State(key);
                if (st == PicaUiUpscaleState::Ready || st == PicaUiUpscaleState::Failed) {
                    return st;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return worker.State(key);
        };

        const auto src = MakeRgba(16U, 16U, 40U, 120U, 220U, 255U);
        const PicaUiUpscaleKey k1{0x1122334455667788ULL, 16U, 16U, 2U, 0U};
        Check(worker.State(k1) == PicaUiUpscaleState::Missing, "worker starts missing");
        Check(worker.QueueRgba8(k1, src), "worker accepts new RGBA8 job");
        Check(!worker.QueueRgba8(k1, src), "worker deduplicates pending/ready job");
        Check(waitReady(k1) == PicaUiUpscaleState::Ready, "worker completes RGBA8 job asynchronously");
        Check(worker.PeekReadyBytes(k1) == 32U * 32U * 4U + 16U * 16U * 4U,
              "PeekReadyBytes reports exact upscaled mip0 + mip1 byte count");
        PicaUiUpscaleResult res;
        Check(worker.TakeReady(k1, res) && res.Width == 32U && res.Height == 32U && res.Scale == 2U &&
                  res.Format == PicaUiUpscaleFormat::Rgba8 && res.Mip1Width == 16U && res.Mip1Height == 16U,
              "TakeReady returns upscaled RGBA8 image with Mip1");
        Check(worker.State(k1) == PicaUiUpscaleState::Missing, "taken entry is removed from ready cache");

        // Compact A4 format dispatch via QueueRgba8 with nativeFormat = 11.
        const auto a4Src = MakeRgba(16U, 16U, 0U, 0U, 0U, 255U);
        const PicaUiUpscaleKey kA4{0x123456789ABCDEF0ULL, 16U, 16U, 4U, 0U, 11U};
        Check(worker.QueueRgba8(kA4, a4Src, 11U), "worker accepts compact A4 job");
        Check(waitReady(kA4) == PicaUiUpscaleState::Ready, "worker completes compact A4 job");
        Check(worker.PeekReadyBytes(kA4) == 64U * 64U * 1U + 32U * 32U * 1U,
              "PeekReadyBytes reports compact R8 + Mip1 bytes for A4");
        PicaUiUpscaleResult resA4;
        Check(worker.TakeReady(kA4, resA4) && resA4.Format == PicaUiUpscaleFormat::R8Alpha &&
                  resA4.Rgba8.empty() && resA4.BasePixelSpan().size() == 64U * 64U &&
                  resA4.Mip1Pixels.size() == 32U * 32U,
              "TakeReady returns compact R8Alpha result with Mip1");

        // Compact LA4 format dispatch via QueueEncoded with nativeFormat = 9.
        const PicaUiUpscaleKey kLa4{0x5566778899AABBCCULL, 16U, 16U, 4U, 3U, 9U};
        const std::vector<uint8_t> encodedStub{1U, 2U, 3U, 4U};
        const auto la4Decoder = +[](uint8_t fmt, uint32_t w, uint32_t h, std::span<const uint8_t> bytes,
                                    std::vector<uint8_t>& outRgba8) -> bool {
            if (fmt != 9U || bytes.size() != 4U) return false;
            outRgba8 = MakeRgba(w, h, 255U, 255U, 255U, 255U);
            return true;
        };
        Check(worker.QueueEncoded(kLa4, 9U, encodedStub, la4Decoder), "worker accepts encoded LA4 job");
        Check(waitReady(kLa4) == PicaUiUpscaleState::Ready, "worker decodes and upscales LA4 job");
        PicaUiUpscaleResult resLa4;
        Check(worker.TakeReady(kLa4, resLa4) && resLa4.Format == PicaUiUpscaleFormat::Rg8LuminanceAlpha &&
                  resLa4.Rgba8.empty() && resLa4.BasePixelSpan().size() == 64U * 64U * 2U &&
                  resLa4.Mip1Pixels.size() == 32U * 32U * 2U,
              "TakeReady returns compact Rg8LuminanceAlpha result with Mip1");

        // Failed decode is remembered as Failed so render thread does not retry every frame.
        const PicaUiUpscaleKey kFail{0xDEADBEEFULL, 16U, 16U, 2U, 0U, 12U};
        const auto failDecoder = +[](uint8_t, uint32_t, uint32_t, std::span<const uint8_t>,
                                     std::vector<uint8_t>&) -> bool { return false; };
        Check(worker.QueueEncoded(kFail, 12U, encodedStub, failDecoder), "worker accepts failing encoded job");
        Check(waitReady(kFail) == PicaUiUpscaleState::Failed, "failed decode transitions to Failed");
        Check(!worker.QueueEncoded(kFail, 12U, encodedStub, failDecoder), "failed key is not re-queued");
        worker.Clear();
        Check(worker.State(kFail) == PicaUiUpscaleState::Missing, "Clear resets failed keys");
    }

    // 14. World-artwork scale factor policy (<= 512x512, capped at 1024x1024 output, unmipmapped only).
    {
        Check(PicaWorldUpscaleFactor(256U, 128U, 2U, 13U) == 1U, "mipmapped world texture stays 1x");
        Check(PicaWorldUpscaleFactor(8U, 64U, 1U, 13U) == 1U, "tiny world strip stays 1x");
        Check(PicaWorldUpscaleFactor(1024U, 1024U, 1U, 13U) == 1U, "1024x1024 atlas stays 1x");
        Check(PicaWorldUpscaleFactor(64U, 1024U, 1U, 13U) == 1U, "64x1024 >512 side stays 1x");
        Check(PicaWorldUpscaleFactor(16U, 16U, 1U, 13U) == 4U, "16x16 world sprite upscales 4x");
        Check(PicaWorldUpscaleFactor(128U, 32U, 1U, 13U) == 4U, "128x32 background cloud upscales 4x");
        Check(PicaWorldUpscaleFactor(256U, 128U, 1U, 13U) == 4U, "256x128 background sheet upscales 4x");
        Check(PicaWorldUpscaleFactor(256U, 256U, 1U, 13U) == 4U, "256x256 sheet upscales 4x");
        Check(PicaWorldUpscaleFactor(512U, 256U, 1U, 13U) == 2U, "512x256 background sheet upscales 2x");
        Check(PicaWorldUpscaleFactor(512U, 512U, 1U, 13U) == 2U, "512x512 tileset upscales 2x");
        Check(PicaWorldUpscaleFactor(512U, 512U, 1U, 11U) == 2U, "512x512 single-channel world mask caps at 2x (1024x1024)");

        bool worldWithinCaps = true;
        const uint32_t dims[] = {16U, 32U, 64U, 128U, 256U, 512U, 1024U};
        for (uint8_t fmt = 0U; fmt <= 13U; ++fmt) {
            for (const uint32_t w : dims) {
                for (const uint32_t h : dims) {
                    const uint32_t s = PicaWorldUpscaleFactor(w, h, 1U, fmt);
                    if (s > 1U) {
                        const uint32_t outW = w * s;
                        const uint32_t outH = h * s;
                        const uint64_t rgbaBytes = static_cast<uint64_t>(outW) * outH * 4ULL;
                        if (outW > 1024U || outH > 1024U || rgbaBytes > (4ULL << 20)) {
                            worldWithinCaps = false;
                        }
                    }
                }
            }
        }
        Check(worldWithinCaps, "every world upscale output fits <= 1024x1024 and <= 4 MiB base RGBA8");
    }

    // 15. Wrap flag encoding backwards compatibility and MirroredRepeat coordinate reflection.
    {
        Check(PicaUiWrapSFromFlags(0U) == PicaUiWrapMode::Clamp &&
                  PicaUiWrapTFromFlags(0U) == PicaUiWrapMode::Clamp &&
                  PicaUiUpscaleModeFromFlags(0U) == PicaUiUpscaleMode::Ui,
              "legacy WrapFlags=0 decodes Clamp/Clamp/Ui");
        Check(PicaUiWrapSFromFlags(3U) == PicaUiWrapMode::Repeat &&
                  PicaUiWrapTFromFlags(3U) == PicaUiWrapMode::Repeat &&
                  PicaUiUpscaleModeFromFlags(3U) == PicaUiUpscaleMode::Ui,
              "legacy WrapFlags=3 decodes Repeat/Repeat/Ui");
        const uint8_t mirWorld =
            MakePicaUiUpscaleFlags(PicaUiWrapMode::Repeat, PicaUiWrapMode::MirroredRepeat, PicaUiUpscaleMode::WorldArtwork);
        Check(PicaUiWrapSFromFlags(mirWorld) == PicaUiWrapMode::Repeat &&
                  PicaUiWrapTFromFlags(mirWorld) == PicaUiWrapMode::MirroredRepeat &&
                  PicaUiUpscaleModeFromFlags(mirWorld) == PicaUiUpscaleMode::WorldArtwork,
              "MakePicaUiUpscaleFlags round-trips MirroredRepeat and WorldArtwork");

        Check(Detail::WrapCoord(-2, 4, PicaUiWrapMode::MirroredRepeat) == 1 &&
                  Detail::WrapCoord(-1, 4, PicaUiWrapMode::MirroredRepeat) == 0 &&
                  Detail::WrapCoord(0, 4, PicaUiWrapMode::MirroredRepeat) == 0 &&
                  Detail::WrapCoord(3, 4, PicaUiWrapMode::MirroredRepeat) == 3 &&
                  Detail::WrapCoord(4, 4, PicaUiWrapMode::MirroredRepeat) == 3 &&
                  Detail::WrapCoord(5, 4, PicaUiWrapMode::MirroredRepeat) == 2 &&
                  Detail::WrapCoord(7, 4, PicaUiWrapMode::MirroredRepeat) == 0 &&
                  Detail::WrapCoord(8, 4, PicaUiWrapMode::MirroredRepeat) == 0 &&
                  Detail::WrapCoord(-1, 1, PicaUiWrapMode::MirroredRepeat) == 0 &&
                  Detail::WrapCoord(1, 1, PicaUiWrapMode::MirroredRepeat) == 0,
              "WrapCoord MirroredRepeat reflects seamlessly at both ends");
    }

    // 16. MirroredRepeat zero-seam bit-exactness: upscaling a WxH texture with
    // MirroredRepeat on both axes must match the top-left quadrant of upscaling
    // its 2Wx2H mirror-tiled expansion with Repeat on both axes bit-for-bit.
    {
        constexpr uint32_t kW = 16U;
        constexpr uint32_t kH = 16U;
        auto src = MakeRgba(kW, kH, 0U, 0U, 0U, 0U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const bool inside = (x + y / 2U) >= 4U && (x < 13U || y < 10U);
                const size_t i = (static_cast<size_t>(y) * kW + x) * 4U;
                if (inside) {
                    src[i + 0U] = static_cast<uint8_t>(60U + x * 11U);
                    src[i + 1U] = static_cast<uint8_t>(200U - y * 8U);
                    src[i + 2U] = static_cast<uint8_t>(((x + y) & 2U) != 0U ? 230U : 70U);
                    src[i + 3U] = 255U;
                }
            }
        }
        auto tiled = MakeRgba(kW * 2U, kH * 2U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 0U; y < kH * 2U; ++y) {
            const uint32_t sy = (y < kH) ? y : (kH * 2U - 1U - y);
            for (uint32_t x = 0U; x < kW * 2U; ++x) {
                const uint32_t sx = (x < kW) ? x : (kW * 2U - 1U - x);
                const size_t di = (static_cast<size_t>(y) * (kW * 2U) + x) * 4U;
                const size_t si = (static_cast<size_t>(sy) * kW + sx) * 4U;
                for (size_t c = 0U; c < 4U; ++c) {
                    tiled[di + c] = src[si + c];
                }
            }
        }
        for (const uint32_t scale : {2U, 4U}) {
            for (const PicaUiUpscaleMode mode : {PicaUiUpscaleMode::Ui, PicaUiUpscaleMode::WorldArtwork}) {
                PicaUiUpscaleResult mirOut;
                PicaUiUpscaleResult repOut;
                Check(UpscalePicaUiRgba8(src, kW, kH, scale, PicaUiWrapMode::MirroredRepeat,
                                         PicaUiWrapMode::MirroredRepeat, mirOut, mode),
                      "MirroredRepeat upscale succeeds");
                Check(UpscalePicaUiRgba8(tiled, kW * 2U, kH * 2U, scale, PicaUiWrapMode::Repeat,
                                         PicaUiWrapMode::Repeat, repOut, mode),
                      "2x2 mirror-tiled Repeat reference upscale succeeds");
                bool bitExact = true;
                for (uint32_t y = 0U; y < kH * scale && bitExact; ++y) {
                    for (uint32_t x = 0U; x < kW * scale * 4U; ++x) {
                        const uint8_t a = mirOut.Rgba8[static_cast<size_t>(y) * (kW * scale * 4U) + x];
                        const uint8_t b = repOut.Rgba8[static_cast<size_t>(y) * (kW * 2U * scale * 4U) + x];
                        if (a != b) {
                            bitExact = false;
                            break;
                        }
                    }
                }
                Check(bitExact, "MirroredRepeat output matches 2x2 mirror-tiled Repeat reference bit-for-bit");
            }
        }
    }

    // 17. WorldArtwork soft-cloud preservation vs hard-silhouette sharpening:
    // - Soft multi-texel airbrushed alpha ramp stays smoothly feathered (no harsh cutout jump).
    // - Hard 1-texel silhouette gets crisp anti-aliased edge (<= 3 intermediate pixels at 4x).
    {
        // Soft radial airbrushed cloud (3-texel fade from 0 to 255, matching airbrushed sky clouds).
        constexpr uint32_t kCW = 32U;
        constexpr uint32_t kCH = 32U;
        auto cloudSrc = MakeRgba(kCW, kCH, 255U, 255U, 255U, 0U);
        for (uint32_t y = 0U; y < kCH; ++y) {
            for (uint32_t x = 0U; x < kCW; ++x) {
                const float dx = (static_cast<float>(x) + 0.5F - 16.0F) / 10.0F;
                const float dy = (static_cast<float>(y) + 0.5F - 16.0F) / 8.0F;
                const float r = std::sqrt(dx * dx + dy * dy);
                const float a = std::clamp(1.0F - std::max(0.0F, (r - 0.60F) / 0.40F), 0.0F, 1.0F);
                const float smoothA = a * a * (3.0F - 2.0F * a);
                cloudSrc[(static_cast<size_t>(y) * kCW + x) * 4U + 3U] = Quantize4Bit(smoothA);
            }
        }
        PicaUiUpscaleResult cloudUi;
        PicaUiUpscaleResult cloudWorld;
        Check(UpscalePicaUiRgba8(cloudSrc, kCW, kCH, 4U, PicaUiWrapMode::Clamp, PicaUiWrapMode::Clamp, cloudUi,
                                 PicaUiUpscaleMode::Ui),
              "soft cloud Ui upscale succeeds");
        Check(UpscalePicaUiRgba8(cloudSrc, kCW, kCH, 4U, PicaUiWrapMode::Clamp, PicaUiWrapMode::Clamp, cloudWorld,
                                 PicaUiUpscaleMode::WorldArtwork),
              "soft cloud WorldArtwork upscale succeeds");
        const uint32_t midY = (kCH * 4U) / 2U;
        int maxStepUi = 0;
        int maxStepWorld = 0;
        uint32_t softMidCountWorld = 0U;
        for (uint32_t x = 1U; x < kCW * 4U; ++x) {
            const int a0Ui = cloudUi.Rgba8[(static_cast<size_t>(midY) * cloudUi.Width + (x - 1U)) * 4U + 3U];
            const int a1Ui = cloudUi.Rgba8[(static_cast<size_t>(midY) * cloudUi.Width + x) * 4U + 3U];
            const int a0W = cloudWorld.Rgba8[(static_cast<size_t>(midY) * cloudWorld.Width + (x - 1U)) * 4U + 3U];
            const int a1W = cloudWorld.Rgba8[(static_cast<size_t>(midY) * cloudWorld.Width + x) * 4U + 3U];
            maxStepUi = std::max(maxStepUi, std::abs(a1Ui - a0Ui));
            maxStepWorld = std::max(maxStepWorld, std::abs(a1W - a0W));
            if (a1W > 32 && a1W < 224) {
                ++softMidCountWorld;
            }
        }
        Check(maxStepWorld <= 32 && maxStepUi >= maxStepWorld * 2 && softMidCountWorld >= 12U,
              "WorldArtwork keeps soft airbrushed clouds smoothly feathered without Ui-mode cutout edge");

        // Hard 1-texel silhouette (e.g. domed hill / castle wall) still sharpens cleanly in WorldArtwork mode.
        auto hillSrc = MakeRgba(32U, 32U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 0U; y < 32U; ++y) {
            for (uint32_t x = 0U; x < 32U; ++x) {
                const float dx = static_cast<float>(x) + 0.5F - 16.0F;
                const float dy = static_cast<float>(y) + 0.5F - 16.0F;
                if (dx * dx + dy * dy <= 10.0F * 10.0F) {
                    const size_t i = (static_cast<size_t>(y) * 32U + x) * 4U;
                    hillSrc[i + 0U] = 240U;
                    hillSrc[i + 1U] = 210U;
                    hillSrc[i + 2U] = 60U;
                    hillSrc[i + 3U] = 255U;
                }
            }
        }
        PicaUiUpscaleResult hillWorld;
        Check(UpscalePicaUiRgba8(hillSrc, 32U, 32U, 4U, PicaUiWrapMode::Clamp, PicaUiWrapMode::MirroredRepeat,
                                 hillWorld, PicaUiUpscaleMode::WorldArtwork),
              "hard silhouette WorldArtwork upscale succeeds");
        uint32_t leftEdgeAaPx = 0U;
        for (uint32_t x = 0U; x < hillWorld.Width / 2U; ++x) {
            const uint8_t a = hillWorld.Rgba8[(64U * hillWorld.Width + x) * 4U + 3U];
            if (a > 38U && a < 217U) {
                ++leftEdgeAaPx;
            }
        }
        Check(leftEdgeAaPx <= 3U, "WorldArtwork sharpens hard 1-texel silhouette to crisp <= 3px AA at 4x");
    }

    // 18. Worker dispatches MirroredRepeat + WorldArtwork flags identically to direct call.
    {
        PicaUiUpscaleWorker worker;
        auto src = MakeRgba(16U, 16U, 0U, 0U, 0U, 0U);
        for (uint32_t y = 0U; y < 16U; ++y) {
            for (uint32_t x = 0U; x < 16U; ++x) {
                const size_t i = (static_cast<size_t>(y) * 16U + x) * 4U;
                src[i + 0U] = static_cast<uint8_t>(x * 16U);
                src[i + 1U] = static_cast<uint8_t>(y * 16U);
                src[i + 2U] = 180U;
                src[i + 3U] = (x + y >= 10U) ? 255U : 0U;
            }
        }
        const uint8_t flags =
            MakePicaUiUpscaleFlags(PicaUiWrapMode::Clamp, PicaUiWrapMode::MirroredRepeat, PicaUiUpscaleMode::WorldArtwork);
        const PicaUiUpscaleKey kWorld{0xCAFEBABE11223344ULL, 16U, 16U, 4U, flags, 13U};
        Check(worker.QueueRgba8(kWorld, src, 13U), "worker accepts WorldArtwork MirroredRepeat job");
        for (int i = 0; i < 400; ++i) {
            if (worker.State(kWorld) != PicaUiUpscaleState::Pending) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        PicaUiUpscaleResult workerRes;
        PicaUiUpscaleResult directRes;
        Check(worker.TakeReady(kWorld, workerRes), "worker completes WorldArtwork MirroredRepeat job");
        Check(UpscalePicaUiForFormat(src, 13U, 16U, 16U, 4U, PicaUiWrapMode::Clamp, PicaUiWrapMode::MirroredRepeat,
                                     directRes, PicaUiUpscaleMode::WorldArtwork),
              "direct WorldArtwork MirroredRepeat upscale succeeds");
        Check(workerRes.Width == directRes.Width && workerRes.Height == directRes.Height &&
                  workerRes.Rgba8 == directRes.Rgba8 && workerRes.Mip1Pixels == directRes.Mip1Pixels,
              "worker MirroredRepeat + WorldArtwork output matches direct call bit-for-bit");
    }

    // 19. 2-zone bordered A4 font detection, dual-zone contour upscaling, 1-zone
    //     invariance, and 12 MiB Mip1 allowance for 4x 512x1024 R8 fonts.
    {
        constexpr uint32_t kW = 32U;
        constexpr uint32_t kH = 32U;
        auto twoZoneRgba = MakeRgba(kW, kH, 0U, 0U, 0U, 0U);
        std::vector<uint8_t> twoZonePlane(kW * kH, 0U);
        for (uint32_t y = 4U; y < 28U; ++y) {
            for (uint32_t x = 4U; x < 28U; ++x) {
                const bool inBorder = (x >= 6U && x < 26U && y >= 6U && y < 26U);
                const bool inCore = (x >= 10U && x < 22U && y >= 10U && y < 22U);
                const uint8_t a = inCore ? 255U : (inBorder ? 136U : 0U);
                twoZoneRgba[(static_cast<size_t>(y) * kW + x) * 4U + 3U] = a;
                twoZonePlane[static_cast<size_t>(y) * kW + x] = a;
            }
        }
        Check(DetectPicaUiTwoZoneBorderPeak(twoZonePlane) == 136U,
              "2-zone bordered A4 font detects exact mid-range border peak P=136");

        PicaUiUpscaleResult twoZoneOut;
        Check(UpscalePicaUiForFormat(twoZoneRgba, 11U, kW, kH, 4U, PicaUiWrapMode::Clamp, PicaUiWrapMode::Clamp,
                                     twoZoneOut, PicaUiUpscaleMode::Ui),
              "2-zone bordered A4 4x upscale succeeds");
        Check(twoZoneOut.Format == PicaUiUpscaleFormat::R8Alpha && twoZoneOut.Width == 128U &&
                  twoZoneOut.Height == 128U && twoZoneOut.Mip1Width == 64U && twoZoneOut.Mip1Height == 64U,
              "2-zone bordered A4 4x produces R8Alpha with Mip1");
        const auto sampleOut = [&](uint32_t x, uint32_t y) -> uint8_t {
            return twoZoneOut.CompactPixels[static_cast<size_t>(y) * twoZoneOut.Width + x];
        };
        Check(sampleOut(4U, 4U) == 0U && sampleOut(32U, 64U) == 136U && sampleOut(64U, 64U) == 255U,
              "2-zone bordered A4 preserves exact 0 background, 136 border plateau, and 255 core");
        // Verify BOTH transitions (0 -> 136 outer border and 136 -> 255 inner core)
        // are smoothly anti-aliased (9%..91% coverage band has 2..4 px, whereas
        // harsh 0.68 had 0 px) while staying crisp (<= 4 px).
        uint32_t outerAaPx = 0U;
        uint32_t innerAaPx = 0U;
        for (uint32_t x = 0U; x < 64U; ++x) {
            const uint8_t a = sampleOut(x, 64U);
            if (a >= 12U && a <= 124U) {
                ++outerAaPx;
            }
            if (a >= 148U && a <= 243U) {
                ++innerAaPx;
            }
        }
        Check(outerAaPx >= 2U && outerAaPx <= 4U && innerAaPx >= 2U && innerAaPx <= 4U,
              "2-zone bordered A4 softens both outer border (0->136) and inner core (136->255) into crisp 2..4 px AA bands");

        // Curved circular 2-zone bordered glyph: verify the ~29% wider 0.88 half-width
        // produces strictly smoother intermediate AA coverage along curved rims than
        // the harsher 0.68 default half-width while preserving exact 0 / 136 / 255 levels.
        auto curvedRgba = MakeRgba(kW, kH, 0U, 0U, 0U, 0U);
        std::vector<uint8_t> curvedZone0(kW * kH, 0U);
        std::vector<uint8_t> curvedZone1(kW * kH, 0U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const float dx = static_cast<float>(x) + 0.5F - 16.0F;
                const float dy = static_cast<float>(y) + 0.5F - 16.0F;
                const float r = std::sqrt(dx * dx + dy * dy);
                const uint8_t a = (r <= 6.5F) ? 255U : ((r <= 11.5F) ? 136U : 0U);
                curvedRgba[(static_cast<size_t>(y) * kW + x) * 4U + 3U] = a;
                curvedZone0[static_cast<size_t>(y) * kW + x] = (a >= 136U) ? 255U : 0U;
                curvedZone1[static_cast<size_t>(y) * kW + x] = (a == 255U) ? 255U : 0U;
            }
        }
        PicaUiUpscaleResult curvedOut;
        Check(UpscalePicaUiForFormat(curvedRgba, 11U, kW, kH, 4U, PicaUiWrapMode::Clamp, PicaUiWrapMode::Clamp,
                                     curvedOut, PicaUiUpscaleMode::Ui),
              "curved 2-zone bordered A4 4x upscale succeeds");
        std::vector<uint8_t> harshZ0(128U * 128U, 0U);
        std::vector<uint8_t> harshZ1(128U * 128U, 0U);
        Fast::Sm3dl::Detail::UpscaleScalarContour(curvedZone0.data(), kW, kH, 4U, PicaUiWrapMode::Clamp,
                                                  PicaUiWrapMode::Clamp, harshZ0.data(), nullptr,
                                                  PicaUiUpscaleMode::Ui,
                                                  Fast::Sm3dl::Detail::kPicaUiDefaultContourHalfWidth);
        Fast::Sm3dl::Detail::UpscaleScalarContour(curvedZone1.data(), kW, kH, 4U, PicaUiWrapMode::Clamp,
                                                  PicaUiWrapMode::Clamp, harshZ1.data(), nullptr,
                                                  PicaUiUpscaleMode::Ui,
                                                  Fast::Sm3dl::Detail::kPicaUiDefaultContourHalfWidth);
        uint32_t softMidAa = 0U;
        uint32_t harshMidAa = 0U;
        for (size_t i = 0U; i < 128U * 128U; ++i) {
            const uint8_t softV = curvedOut.CompactPixels[i];
            const float harshComb = static_cast<float>(harshZ0[i]) * (136.0F / 255.0F) +
                                    static_cast<float>(harshZ1[i]) * (119.0F / 255.0F);
            const uint8_t harshV = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(harshComb)), 0, 255));
            if ((softV > 14U && softV < 122U) || (softV > 150U && softV < 241U)) {
                ++softMidAa;
            }
            if ((harshV > 14U && harshV < 122U) || (harshV > 150U && harshV < 241U)) {
                ++harshMidAa;
            }
        }
        const auto sampleCurved = [&](uint32_t x, uint32_t y) -> uint8_t {
            return curvedOut.CompactPixels[static_cast<size_t>(y) * curvedOut.Width + x];
        };
        Check(sampleCurved(4U, 4U) == 0U && sampleCurved(64U, 64U) == 255U && sampleCurved(64U, 28U) == 136U &&
                  softMidAa > harshMidAa,
              "curved 2-zone bordered A4 preserves exact plateaus while widening curved-rim AA band over 0.68 default");

        // 1-zone antialiased font (0, smooth AA ramp, 255) must NOT false-trigger 2-zone detection.
        std::vector<uint8_t> oneZonePlane(kW * kH, 0U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const float dx = static_cast<float>(x) + 0.5F - 16.0F;
                const float dy = static_cast<float>(y) + 0.5F - 16.0F;
                const float r = std::sqrt(dx * dx + dy * dy);
                const float t = std::clamp(11.0F - r, 0.0F, 1.0F);
                oneZonePlane[static_cast<size_t>(y) * kW + x] = Quantize4Bit(t);
            }
        }
        Check(DetectPicaUiTwoZoneBorderPeak(oneZonePlane) == 0U,
              "standard 1-zone antialiased A4 font does not trigger 2-zone border detection");

        // 512x1024 A4 at 4x -> 2048x4096 (8 MiB) + Mip1 1024x2048 (2 MiB) = 10 MiB <= 12 MiB.
        auto largeFontRgba = MakeRgba(512U, 1024U, 0U, 0U, 0U, 0U);
        largeFontRgba[(50U * 512U + 50U) * 4U + 3U] = 255U;
        PicaUiUpscaleResult largeFontOut;
        Check(UpscalePicaUiForFormat(largeFontRgba, 11U, 512U, 1024U, 4U, PicaUiWrapMode::Clamp, PicaUiWrapMode::Clamp,
                                     largeFontOut, PicaUiUpscaleMode::Ui),
              "512x1024 A4 4x upscale succeeds");
        Check(largeFontOut.Width == 2048U && largeFontOut.Height == 4096U &&
                  largeFontOut.Mip1Width == 1024U && largeFontOut.Mip1Height == 2048U &&
                  largeFontOut.Mip1Pixels.size() == 1024U * 2048U,
              "4x 512x1024 R8Alpha font retains Mip1 under the 12 MiB single-channel mip budget");
    }

    // 20. Cross-glyph gutter clamping in UpscaleScalarContour: closely packed
    //     font glyphs separated by a 1-texel empty horizontal or vertical gutter
    //     must NEVER bleed into the gutter or into neighboring glyphs at 2x or 4x.
    {
        constexpr uint32_t kW = 24U;
        constexpr uint32_t kH = 24U;
        // 2x2 glyph grid with 1-texel empty gutters at col x=11 and row y=11:
        //   TL glyph: [3..10] x [3..10]
        //   TR glyph: [12..19] x [3..10]
        //   BL glyph: [3..10] x [12..19]
        //   BR glyph: [12..19] x [12..19]
        const auto buildAtlas = [&](uint8_t tlVal, uint8_t neighborVal, bool twoZone, bool altNeighborShape) {
            auto rgba = MakeRgba(kW, kH, 0U, 0U, 0U, 0U);
            const auto paintGlyph = [&](uint32_t x0, uint32_t y0, uint8_t val, bool hollow) {
                for (uint32_t y = y0; y < y0 + 8U; ++y) {
                    for (uint32_t x = x0; x < x0 + 8U; ++x) {
                        if (hollow && x >= x0 + 2U && x < x0 + 6U && y >= y0 + 2U && y < y0 + 6U) {
                            continue;
                        }
                        uint8_t a = val;
                        if (twoZone && val != 0U) {
                            const bool core = (x >= x0 + 2U && x < x0 + 6U && y >= y0 + 2U && y < y0 + 6U);
                            a = core ? 255U : 136U;
                        }
                        const size_t idx = (static_cast<size_t>(y) * kW + x) * 4U;
                        rgba[idx + 0U] = a;
                        rgba[idx + 1U] = a;
                        rgba[idx + 2U] = a;
                        rgba[idx + 3U] = a;
                    }
                }
            };
            paintGlyph(3U, 3U, tlVal, false);
            paintGlyph(12U, 3U, neighborVal, altNeighborShape);
            paintGlyph(3U, 12U, neighborVal, altNeighborShape);
            paintGlyph(12U, 12U, neighborVal, altNeighborShape);
            return rgba;
        };

        for (const uint32_t scale : {2U, 4U}) {
            // Test standard 1-zone A4 (11), 2-zone bordered A4 (11), and LA4 (9).
            for (const int variant : {0, 1, 2}) {
                const uint8_t fmt = (variant == 2) ? 9U : 11U;
                const bool twoZone = (variant == 1);
                const auto atlasFull = buildAtlas(255U, 255U, twoZone, false);
                const auto atlasAltNeighbors = buildAtlas(255U, twoZone ? 255U : 68U, twoZone, true);
                PicaUiUpscaleResult resFull;
                PicaUiUpscaleResult resAlt;
                Check(UpscalePicaUiForFormat(atlasFull, fmt, kW, kH, scale, PicaUiWrapMode::Clamp,
                                             PicaUiWrapMode::Clamp, resFull, PicaUiUpscaleMode::Ui) &&
                          UpscalePicaUiForFormat(atlasAltNeighbors, fmt, kW, kH, scale, PicaUiWrapMode::Clamp,
                                                 PicaUiWrapMode::Clamp, resAlt, PicaUiUpscaleMode::Ui),
                      "gutter-clamped font atlas upscale succeeds");
                const uint32_t outW = kW * scale;
                const uint32_t outH = kH * scale;
                const auto readAlpha = [&](const PicaUiUpscaleResult& r, uint32_t ox, uint32_t oy) -> uint8_t {
                    if (r.Format == PicaUiUpscaleFormat::R8Alpha) {
                        return r.CompactPixels[static_cast<size_t>(oy) * outW + ox];
                    }
                    return r.CompactPixels[(static_cast<size_t>(oy) * outW + ox) * 2U + 1U];
                };
                // 1) Every pixel inside the 1-texel vertical gutter (row y=11) and
                //    horizontal gutter (col x=11) must be strictly 0!
                uint32_t gutterNonZero = 0U;
                for (uint32_t oy = 11U * scale; oy < 12U * scale; ++oy) {
                    for (uint32_t ox = 0U; ox < outW; ++ox) {
                        if (readAlpha(resFull, ox, oy) != 0U) {
                            ++gutterNonZero;
                        }
                    }
                }
                for (uint32_t oy = 0U; oy < outH; ++oy) {
                    for (uint32_t ox = 11U * scale; ox < 12U * scale; ++ox) {
                        if (readAlpha(resFull, ox, oy) != 0U) {
                            ++gutterNonZero;
                        }
                    }
                }
                Check(gutterNonZero == 0U,
                      "1-texel horizontal and vertical font gutters remain strictly zero (zero cross-glyph bleed)");

                // 2) Top-left glyph pixels [3..10] x [3..10] must be bit-identical
                //    regardless of what neighboring glyphs sit across the 1-texel gutter!
                uint32_t crossGlyphDiffs = 0U;
                for (uint32_t oy = 3U * scale; oy < 11U * scale; ++oy) {
                    for (uint32_t ox = 3U * scale; ox < 11U * scale; ++ox) {
                        if (readAlpha(resFull, ox, oy) != readAlpha(resAlt, ox, oy)) {
                            ++crossGlyphDiffs;
                        }
                    }
                }
                Check(crossGlyphDiffs == 0U,
                      "glyph upscaling is bit-exact invariant to neighboring glyphs across a 1-texel gutter");
            }
        }
    }

    if (gFailures != 0) {
        std::fprintf(stderr, "sm3dl_pica_ui_upscale_tests: %d failure(s)\n", gFailures);
        return 1;
    }
    std::puts("sm3dl_pica_ui_upscale_tests: ok");
    return 0;
}
