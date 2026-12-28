#version 460
// Real-time single-pass Maxwell GPU painterly 2D-artwork upscaler.
//
// Designed for illustrated / painterly 2D artwork (postcards, title art,
// large unreplaced 2D panels) where xBRZ contour snapping and low-contrast CAS
// introduce stair-stepping or texture noise. Uses:
// - Premultiplied 4x4 Mitchell-Netravali (B = 1/3, C = 1/3) cubic filter
// - Transparent-border alpha-weighted RGB bleed (prevents dark cutout fringes)
// - 4-neighbor (2x2 center footprint) min/max anti-ringing clamp
// - High-contrast-only edge tightening strictly gated at contrast > 0.14
//   (pure anti-ringed cubic for all low/mid-contrast gradients).
//
// Matches scanout_xbrz_freescale_fsh.glsl uniform/sampler/wrap conventions.
//
// uam safety invariants:
// - Zero early return statements inside main() (single pica_color write + EXIT).
// - Zero TLD4S / textureGather instructions; uses Nearest mip-0 textureLod
//   preserving Repeat / MirroredRepeat / ClampToEdge wrap modes.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform ScaleForceParams {
    vec4 sf_size; // xy: source width/height, zw: 1.0 / source width/height
    vec4 sf_out;  // xy: dst width/height, z: scale (dst/src), w: flip Y (0/1)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

vec4 MitchellWeights(float f) {
    float f2 = f * f;
    float f3 = f2 * f;
    return vec4(
        -7.0 * f3 + 15.0 * f2 - 9.0 * f + 1.0,
        21.0 * f3 - 36.0 * f2 + 16.0,
        -21.0 * f3 + 27.0 * f2 + 9.0 * f + 1.0,
        7.0 * f3 - 6.0 * f2
    ) * (1.0 / 18.0);
}

void main() {
    vec2 uv = pica_uv;
    if (sf_out.w != 0.0) {
        uv.y = 1.0 - uv.y;
    }

    float scale = sf_out.z;
    vec2 dstPx = floor(uv * sf_out.xy) + vec2(0.5);
    vec2 texelPos = dstPx / scale;
    vec2 p = texelPos - vec2(0.5);
    vec2 p0 = floor(p);
    vec2 f = p - p0;
    vec2 baseCoord = (p0 + vec2(0.5)) * sf_size.zw;

    vec4 wx = MitchellWeights(f.x);
    vec4 wy = MitchellWeights(f.y);

    vec4 cubicPm = vec4(0.0);
    vec3 cubicRawRgb = vec3(0.0);
    vec3 bleedSum = vec3(0.0);
    float bleedW = 0.0;
    float maxA = 0.0;

    vec4 c00 = vec4(0.0);
    vec4 c10 = vec4(0.0);
    vec4 c01 = vec4(0.0);
    vec4 c11 = vec4(0.0);

    for (int j = 0; j < 4; ++j) {
        float oy = float(j - 1) * sf_size.w;
        float wyj = (j == 0) ? wy.x : ((j == 1) ? wy.y : ((j == 2) ? wy.z : wy.w));
        vec4 rowPm = vec4(0.0);
        vec3 rowRawRgb = vec3(0.0);
        for (int i = 0; i < 4; ++i) {
            float ox = float(i - 1) * sf_size.z;
            float wxi = (i == 0) ? wx.x : ((i == 1) ? wx.y : ((i == 2) ? wx.z : wx.w));
            vec4 c = textureLod(pica_source, baseCoord + vec2(ox, oy), 0.0);
            maxA = max(maxA, c.a);
            float vis = step(0.002, c.a);
            vec4 pm = vec4(c.rgb * c.a, c.a) * vis;
            rowPm += pm * wxi;
            rowRawRgb += c.rgb * wxi;
            bleedSum += pm.rgb;
            bleedW += pm.a;
            if (j == 1 && i == 1) {
                c00 = c;
            } else if (j == 1 && i == 2) {
                c10 = c;
            } else if (j == 2 && i == 1) {
                c01 = c;
            } else if (j == 2 && i == 2) {
                c11 = c;
            }
        }
        cubicPm += rowPm * wyj;
        cubicRawRgb += rowRawRgb * wyj;
    }

    vec4 res;
    if (maxA < 0.002) {
        // Opaque alpha==0 artwork (e.g. RGB565/ETC1): filter RGB directly and
        // preserve alpha==0 with 2x2 anti-ringing clamp.
        vec3 rgbMin = min(min(c00.rgb, c10.rgb), min(c01.rgb, c11.rgb));
        vec3 rgbMax = max(max(c00.rgb, c10.rgb), max(c01.rgb, c11.rgb));
        vec3 resRgb = clamp(cubicRawRgb, rgbMin, rgbMax);
        vec3 span = rgbMax - rgbMin;
        float contrast = max(span.r, max(span.g, span.b));
        if (contrast > 0.14) {
            float tighten = smoothstep(0.14, 0.34, contrast);
            vec2 fs = clamp((f - vec2(0.5)) * 1.35 + vec2(0.5), vec2(0.0), vec2(1.0));
            vec3 sharpRgb = mix(mix(c00.rgb, c10.rgb, fs.x), mix(c01.rgb, c11.rgb, fs.x), fs.y);
            resRgb = clamp(mix(resRgb, sharpRgb, 0.28 * tighten), rgbMin, rgbMax);
        }
        res = vec4(resRgb, 0.0);
    } else {
        float aMin = min(min(c00.a, c10.a), min(c01.a, c11.a));
        float aMax = max(max(c00.a, c10.a), max(c01.a, c11.a));
        float outA = clamp(cubicPm.a, aMin, aMax);

        vec4 pm00 = vec4(c00.rgb * c00.a, c00.a) * step(0.002, c00.a);
        vec4 pm10 = vec4(c10.rgb * c10.a, c10.a) * step(0.002, c10.a);
        vec4 pm01 = vec4(c01.rgb * c01.a, c01.a) * step(0.002, c01.a);
        vec4 pm11 = vec4(c11.rgb * c11.a, c11.a) * step(0.002, c11.a);
        vec4 bilinPm = mix(mix(pm00, pm10, f.x), mix(pm01, pm11, f.x), f.y);

        vec3 bleed2Sum = pm00.rgb + pm10.rgb + pm01.rgb + pm11.rgb;
        float bleed2W = pm00.a + pm10.a + pm01.a + pm11.a;
        vec3 bleedRgb = (bleed2W >= 0.002) ? (bleed2Sum / bleed2W) : (bleedSum / max(bleedW, 1.0e-6));

        if (outA >= 0.002) {
            vec3 baseRgb = (bilinPm.a >= 0.002) ? (bilinPm.rgb / bilinPm.a) : bleedRgb;
            vec3 rawRgb = (cubicPm.a >= 0.002) ? (cubicPm.rgb / cubicPm.a) : baseRgb;
            // Exclude transparent 2x2 corners from RGB bounds so cutout borders
            // never drag rgbMin toward black.
            vec3 r00 = (c00.a >= 0.002) ? c00.rgb : baseRgb;
            vec3 r10 = (c10.a >= 0.002) ? c10.rgb : baseRgb;
            vec3 r01 = (c01.a >= 0.002) ? c01.rgb : baseRgb;
            vec3 r11 = (c11.a >= 0.002) ? c11.rgb : baseRgb;
            vec3 rgbMin = min(min(r00, r10), min(r01, r11));
            vec3 rgbMax = max(max(r00, r10), max(r01, r11));
            vec3 resRgb = clamp(rawRgb, rgbMin, rgbMax);

            vec3 span = rgbMax - rgbMin;
            float rgbContrast = max(span.r, max(span.g, span.b));
            float alphaContrast = aMax - aMin;
            float contrast = max(rgbContrast, alphaContrast);
            if (contrast > 0.14) {
                vec2 fs = clamp((f - vec2(0.5)) * 1.35 + vec2(0.5), vec2(0.0), vec2(1.0));
                vec4 sharpPm = mix(mix(pm00, pm10, fs.x), mix(pm01, pm11, fs.x), fs.y);
                if (rgbContrast > 0.14 && sharpPm.a >= 0.002) {
                    float rgbTighten = smoothstep(0.14, 0.34, rgbContrast);
                    vec3 sharpRgb = clamp(sharpPm.rgb / sharpPm.a, rgbMin, rgbMax);
                    resRgb = clamp(mix(resRgb, sharpRgb, 0.28 * rgbTighten), rgbMin, rgbMax);
                }
                if (alphaContrast > 0.14) {
                    float aTighten = smoothstep(0.14, 0.34, alphaContrast);
                    outA = clamp(mix(outA, sharpPm.a, 0.28 * aTighten), aMin, aMax);
                }
            }
            res = vec4(resRgb, outA);
        } else {
            res = vec4(bleedRgb, 0.0);
        }
    }

    pica_color = clamp(res, vec4(0.0), vec4(1.0));
}
