#version 460
// Real-time single-pass Maxwell GPU crisp 2D-artwork upscaler.
//
// Designed for illustrated / cartoon-outlined 2D artwork (postcards, title art,
// large unreplaced 2D panels) where xBRZ introduces blotches/banding while soft
// cubic blurs 400x240 outlines. Uses:
// - Premultiplied 4x4 Catmull-Rom (B = 0, C = 0.5) crisp cubic base
// - Transparent-border alpha-weighted RGB bleed (prevents dark cutout fringes)
// - 4-neighbor (2x2 center footprint) min/max anti-ringing clamp
// - Strong directional gradient-aligned outline sharpening strictly gated on
//   bold ink outlines (contrast > 0.18, smoothstep(0.18, 0.36, contrast)):
//   steepens across the 2x2 structure-tensor edge normal while staying smooth
//   along the edge tangent, with up to 0.78 weight on bold ink lines and 0.0
//   weight on smooth gradients and ETC1 shading (contrast <= 0.18).
//
// Matches scanout_xbrz_freescale_fsh.glsl uniform/sampler/wrap conventions.
//
// uam safety invariants:
// - Zero early return statements (single return per helper, single pica_color
//   write + EXIT in main()).
// - Zero TLD4S / textureGather instructions; uses Nearest mip-0 textureLod
//   preserving Repeat / MirroredRepeat / ClampToEdge wrap modes.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform ScaleForceParams {
    vec4 sf_size; // xy: source width/height, zw: 1.0 / source width/height
    vec4 sf_out;  // xy: dst width/height, z: scale (dst/src), w: flip Y (0/1)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

vec4 CatmullRomWeights(float f) {
    float f2 = f * f;
    float f3 = f2 * f;
    return vec4(
        -f3 + 2.0 * f2 - f,
        3.0 * f3 - 5.0 * f2 + 2.0,
        -3.0 * f3 + 4.0 * f2 + f,
        f3 - f2
    ) * 0.5;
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

    vec4 wx = CatmullRomWeights(f.x);
    vec4 wy = CatmullRomWeights(f.y);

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

    vec3 r00 = c00.rgb;
    vec3 r10 = c10.rgb;
    vec3 r01 = c01.rgb;
    vec3 r11 = c11.rgb;
    vec3 resRgb = cubicRawRgb;
    float outA = 0.0;
    bool runRgbOutlineSharp = true;

    if (maxA >= 0.002) {
        float aMin = min(min(c00.a, c10.a), min(c01.a, c11.a));
        float aMax = max(max(c00.a, c10.a), max(c01.a, c11.a));
        outA = clamp(cubicPm.a, aMin, aMax);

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
            resRgb = (cubicPm.a >= 0.002) ? (cubicPm.rgb / cubicPm.a) : baseRgb;
            // Exclude transparent 2x2 corners from RGB bounds so cutout borders
            // never drag rgbMin toward black.
            r00 = (c00.a >= 0.002) ? c00.rgb : baseRgb;
            r10 = (c10.a >= 0.002) ? c10.rgb : baseRgb;
            r01 = (c01.a >= 0.002) ? c01.rgb : baseRgb;
            r11 = (c11.a >= 0.002) ? c11.rgb : baseRgb;

            float alphaContrast = aMax - aMin;
            if (alphaContrast > 0.18) {
                vec2 aGrad = vec2((c10.a - c00.a) + (c11.a - c01.a),
                                  (c01.a - c00.a) + (c11.a - c10.a));
                float aGradLen = length(aGrad);
                if (aGradLen > 1.0e-4) {
                    vec2 aN = aGrad / aGradLen;
                    vec2 aT = vec2(-aN.y, aN.x);
                    float aTighten = smoothstep(0.18, 0.36, alphaContrast);
                    float aCoherence = smoothstep(0.25, 0.60, aGradLen / max(2.0 * alphaContrast, 1.0e-4));
                    float aMean = 0.25 * (c00.a + c10.a + c01.a + c11.a);
                    float aMid = 0.5 * (aMin + aMax);
                    float aDn0 = clamp((aMid - aMean) / max(0.5 * aGradLen, 1.0e-4), -0.35, 0.35);
                    vec2 d = f - vec2(0.5);
                    float aDn = dot(d, aN);
                    float aDt = dot(d, aT);
                    float aSteep = mix(1.0, 2.8, aTighten);
                    float aDnSharp = aDn0 + (aDn - aDn0) * aSteep;
                    vec2 aFs = clamp(vec2(0.5) + aN * aDnSharp + aT * aDt, vec2(0.0), vec2(1.0));
                    float sharpA = mix(mix(c00.a, c10.a, aFs.x), mix(c01.a, c11.a, aFs.x), aFs.y);
                    outA = clamp(mix(outA, sharpA, 0.78 * aTighten * aCoherence), aMin, aMax);
                }
            }
        } else {
            resRgb = bleedRgb;
            outA = 0.0;
            runRgbOutlineSharp = false;
        }
    }

    if (runRgbOutlineSharp) {
        vec3 rgbMin = min(min(r00, r10), min(r01, r11));
        vec3 rgbMax = max(max(r00, r10), max(r01, r11));
        resRgb = clamp(resRgb, rgbMin, rgbMax);

        vec3 span = rgbMax - rgbMin;
        float contrast = max(span.r, max(span.g, span.b));
        if (contrast > 0.18) {
            vec3 dX = (r10 - r00) + (r11 - r01);
            vec3 dY = (r01 - r00) + (r11 - r10);
            float jxx = dot(dX, dX);
            float jyy = dot(dY, dY);
            float jxy = dot(dX, dY);
            float diff = jxx - jyy;
            float eig = 0.5 * (jxx + jyy + sqrt(diff * diff + 4.0 * jxy * jxy));
            vec2 gradN = (jxx >= jyy) ? vec2(eig - jyy, jxy) : vec2(jxy, eig - jxx);
            float gradLen = length(gradN);
            if (gradLen > 1.0e-4) {
                vec2 n = gradN / gradLen;
                vec2 t = vec2(-n.y, n.x);
                vec3 edgeColorDir = dX * n.x + dY * n.y;
                float edgeDirLen = length(edgeColorDir);
                if (edgeDirLen > 1.0e-4) {
                    vec3 u = edgeColorDir / edgeDirLen;
                    float v00 = dot(r00, u);
                    float v10 = dot(r10, u);
                    float v01 = dot(r01, u);
                    float v11 = dot(r11, u);
                    float vMin = min(min(v00, v10), min(v01, v11));
                    float vMax = max(max(v00, v10), max(v01, v11));
                    float vMean = 0.25 * (v00 + v10 + v01 + v11);
                    float vMid = 0.5 * (vMin + vMax);
                    float dn0 = clamp((vMid - vMean) / max(0.5 * edgeDirLen, 1.0e-4), -0.35, 0.35);

                    float tighten = smoothstep(0.18, 0.36, contrast);
                    float coherence = smoothstep(0.25, 0.60, edgeDirLen / max(2.0 * contrast, 1.0e-4));
                    vec2 d = f - vec2(0.5);
                    float dn = dot(d, n);
                    float dt = dot(d, t);
                    float steepen = mix(1.0, 2.8, tighten);
                    float dnSharp = dn0 + (dn - dn0) * steepen;
                    vec2 fs = clamp(vec2(0.5) + n * dnSharp + t * dt, vec2(0.0), vec2(1.0));
                    vec3 sharpRgb = mix(mix(r00, r10, fs.x), mix(r01, r11, fs.x), fs.y);
                    resRgb = clamp(mix(resRgb, sharpRgb, 0.78 * tighten * coherence), rgbMin, rgbMax);
                }
            }
        }
    }

    pica_color = clamp(vec4(resRgb, outA), vec4(0.0), vec4(1.0));
}
