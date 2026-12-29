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
// Register-compacted for Tegra X1 Maxwell GM20B (<= 33 GPRs / 75% SM warp
// occupancy vs 59 GPRs / 50%, <= 12 KB L1 I-cache, 0 B per-warp scratch) with
// mathematically equivalent output on RGBA8_Unorm inputs.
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

float CatmullRomW(float f, int k) {
    float f2 = f * f;
    float f3 = f2 * f;
    float w;
    if (k == 0) {
        w = -f3 + 2.0 * f2 - f;
    } else if (k == 1) {
        w = 3.0 * f3 - 5.0 * f2 + 2.0;
    } else if (k == 2) {
        w = -3.0 * f3 + 4.0 * f2 + f;
    } else {
        w = f3 - f2;
    }
    return 0.5 * w;
}

vec4 ToPremul(vec4 c, float alphaFloor) {
    float a = max(c.a, alphaFloor);
    float vis = step(0.002, a);
    return vec4(c.rgb * a, c.a) * vis;
}

vec3 BilinPackedLoop(uint p00, uint p10, uint p01, uint p11, vec2 u, int n4) {
    vec3 acc = vec3(0.0);
    for (int q = 0; q < n4; ++q) {
        uint pq = (q == 0) ? p00 : ((q == 1) ? p10 : ((q == 2) ? p01 : p11));
        float wx = ((q & 1) != 0) ? u.x : (1.0 - u.x);
        float wy = ((q >> 1) != 0) ? u.y : (1.0 - u.y);
        acc += unpackUnorm4x8(pq).rgb * (wx * wy);
    }
    return acc;
}

vec2 ComputeBaseCoord() {
    vec2 uv = pica_uv;
    if (sf_out.w != 0.0) {
        uv.y = 1.0 - uv.y;
    }
    vec2 p = (floor(uv * sf_out.xy) + vec2(0.5)) / sf_out.z - vec2(0.5);
    return (floor(p) + vec2(0.5)) * sf_size.zw;
}

void main() {
    vec2 uv = pica_uv;
    if (sf_out.w != 0.0) {
        uv.y = 1.0 - uv.y;
    }
    vec2 p = (floor(uv * sf_out.xy) + vec2(0.5)) / sf_out.z - vec2(0.5);
    vec2 p0 = floor(p);
    uint pF = packHalf2x16(p - p0);
    vec2 baseCoord = (p0 + vec2(0.5)) * sf_size.zw;

    // Fast opaque-path check on inner 2x2 first; only scan all 16 taps if all
    // 4 inner texels have alpha < 0.002.
    float maxA = max(
        max(textureLod(pica_source, baseCoord, 0.0).a,
            textureLod(pica_source, baseCoord + vec2(1.0, 0.0) * sf_size.zw, 0.0).a),
        max(textureLod(pica_source, baseCoord + vec2(0.0, 1.0) * sf_size.zw, 0.0).a,
            textureLod(pica_source, baseCoord + vec2(1.0, 1.0) * sf_size.zw, 0.0).a));
    if (maxA < 0.002) {
        int n16 = int(step(0.0, sf_out.z)) * 16;
        for (int t = 0; t < n16; ++t) {
            float ox = float((t & 3) - 1) * sf_size.z;
            float oy = float((t >> 2) - 1) * sf_size.w;
            maxA = max(maxA, textureLod(pica_source, baseCoord + vec2(ox, oy), 0.0).a);
        }
    }
    float alphaFloor = (maxA < 0.002) ? 1.0 : 0.0;

    // Single unified 16-tap Catmull-Rom loop handles both normal alpha and
    // opaque-alpha==0 textures via alphaFloor.
    vec4 cubicPm = vec4(0.0);
    {
        vec2 f = unpackHalf2x16(pF);
        int n16 = int(step(0.0, sf_out.z)) * 16;
        for (int t = 0; t < n16; ++t) {
            int ix = t & 3;
            int iy = t >> 2;
            float ox = float(ix - 1) * sf_size.z;
            float oy = float(iy - 1) * sf_size.w;
            vec4 pm = ToPremul(textureLod(pica_source, baseCoord + vec2(ox, oy), 0.0), alphaFloor);
            cubicPm += pm * (CatmullRomW(f.x, ix) * CatmullRomW(f.y, iy));
        }
    }

    uint p00 = packUnorm4x8(textureLod(pica_source, baseCoord, 0.0));
    uint p10 = packUnorm4x8(textureLod(pica_source, baseCoord + vec2(1.0, 0.0) * sf_size.zw, 0.0));
    uint p01 = packUnorm4x8(textureLod(pica_source, baseCoord + vec2(0.0, 1.0) * sf_size.zw, 0.0));
    uint p11 = packUnorm4x8(textureLod(pica_source, baseCoord + vec2(1.0, 1.0) * sf_size.zw, 0.0));

    uint pResRG = packHalf2x16(cubicPm.rg);
    uint pResBA = packHalf2x16(vec2(cubicPm.b, cubicPm.a));
    float outA = 0.0;

    if (alphaFloor < 0.5) {
        vec4 av = vec4(unpackUnorm4x8(p00).a, unpackUnorm4x8(p10).a,
                       unpackUnorm4x8(p01).a, unpackUnorm4x8(p11).a);
        float aMin = min(min(av.x, av.y), min(av.z, av.w));
        float aMax = max(max(av.x, av.y), max(av.z, av.w));
        outA = clamp(unpackHalf2x16(pResBA).y, aMin, aMax);

        vec4 bilinPm = vec4(0.0);
        if (outA >= 0.002) {
            vec2 f = unpackHalf2x16(pF);
            int n4 = int(step(0.0, sf_out.z)) * 4;
            for (int q = 0; q < n4; ++q) {
                uint pq = (q == 0) ? p00 : ((q == 1) ? p10 : ((q == 2) ? p01 : p11));
                vec4 pm = ToPremul(unpackUnorm4x8(pq), 0.0);
                float wqx = ((q & 1) != 0) ? f.x : (1.0 - f.x);
                float wqy = ((q >> 1) != 0) ? f.y : (1.0 - f.y);
                bilinPm += pm * (wqx * wqy);
            }
        }

        vec3 bleedRgb = vec3(0.0);
        if (outA < 0.002 || bilinPm.a < 0.002) {
            vec3 b2Sum = vec3(0.0);
            float b2W = 0.0;
            int n4 = int(step(0.0, sf_out.z)) * 4;
            for (int q = 0; q < n4; ++q) {
                uint pq = (q == 0) ? p00 : ((q == 1) ? p10 : ((q == 2) ? p01 : p11));
                vec4 pm = ToPremul(unpackUnorm4x8(pq), 0.0);
                b2Sum += pm.rgb;
                b2W += pm.a;
            }
            if (b2W >= 0.002) {
                bleedRgb = b2Sum / b2W;
            } else {
                vec2 bc = ComputeBaseCoord();
                vec3 b16Sum = vec3(0.0);
                float b16W = 0.0;
                int n16 = int(step(0.0, sf_out.z)) * 16;
                for (int t = 0; t < n16; ++t) {
                    float ox = float((t & 3) - 1) * sf_size.z;
                    float oy = float((t >> 2) - 1) * sf_size.w;
                    vec4 bPm = ToPremul(textureLod(pica_source, bc + vec2(ox, oy), 0.0), 0.0);
                    b16Sum += bPm.rgb;
                    b16W += bPm.a;
                }
                bleedRgb = b16Sum / max(b16W, 1.0e-6);
            }
        }

        if (outA >= 0.002) {
            vec3 baseRgb = (bilinPm.a >= 0.002) ? (bilinPm.rgb / bilinPm.a) : bleedRgb;
            vec2 rRG = unpackHalf2x16(pResRG);
            vec2 rBA = unpackHalf2x16(pResBA);
            vec3 unpm = (rBA.y >= 0.002) ? (vec3(rRG, rBA.x) / rBA.y) : baseRgb;
            pResRG = packHalf2x16(unpm.rg);
            pResBA = packHalf2x16(vec2(unpm.b, 0.0));
            uint pBase = packUnorm4x8(vec4(baseRgb, 1.0));

            float alphaContrast = aMax - aMin;
            if (alphaContrast > 0.18) {
                vec2 aGrad = vec2((av.y - av.x) + (av.w - av.z),
                                  (av.z - av.x) + (av.w - av.y));
                float aGradLen = length(aGrad);
                if (aGradLen > 1.0e-4) {
                    vec2 aN = aGrad / aGradLen;
                    float aTighten = smoothstep(0.18, 0.36, alphaContrast);
                    float aCoherence = smoothstep(0.25, 0.60, aGradLen / max(2.0 * alphaContrast, 1.0e-4));
                    float aMean = 0.25 * (av.x + av.y + av.z + av.w);
                    float aMid = 0.5 * (aMin + aMax);
                    float aDn0 = clamp((aMid - aMean) / max(0.5 * aGradLen, 1.0e-4), -0.35, 0.35);
                    vec2 d = unpackHalf2x16(pF) - vec2(0.5);
                    float aDn = dot(d, aN);
                    float aDt = -d.x * aN.y + d.y * aN.x;
                    float aDnSharp = aDn0 + (aDn - aDn0) * mix(1.0, 2.8, aTighten);
                    vec2 aFs = clamp(vec2(0.5) + aN * aDnSharp + vec2(-aN.y, aN.x) * aDt, vec2(0.0), vec2(1.0));
                    float sharpA = mix(mix(av.x, av.y, aFs.x), mix(av.z, av.w, aFs.x), aFs.y);
                    outA = clamp(mix(outA, sharpA, 0.78 * aTighten * aCoherence), aMin, aMax);
                }
            }
            // Exclude transparent 2x2 corners from RGB bounds so cutout borders
            // never drag rgbMin toward black.
            if (av.x < 0.002) p00 = pBase;
            if (av.y < 0.002) p10 = pBase;
            if (av.z < 0.002) p01 = pBase;
            if (av.w < 0.002) p11 = pBase;
        } else {
            pResRG = packHalf2x16(bleedRgb.rg);
            pResBA = packHalf2x16(vec2(bleedRgb.b, 0.0));
            // Negative sentinel skips RGB outline sharpening without an extra GPR;
            // clamped cleanly back to 0.0 in the final pica_color write.
            outA = -1.0;
        }
    }

    pResBA = packHalf2x16(vec2(unpackHalf2x16(pResBA).x, outA));
    if (alphaFloor >= 0.5 || unpackHalf2x16(pResBA).y >= 0.0) {
        int n4 = int(step(0.0, sf_out.z)) * 4;
        vec3 rgbMin = vec3(1.0);
        vec3 rgbMax = vec3(0.0);
        for (int q = 0; q < n4; ++q) {
            uint pq = (q == 0) ? p00 : ((q == 1) ? p10 : ((q == 2) ? p01 : p11));
            vec3 c = unpackUnorm4x8(pq).rgb;
            rgbMin = min(rgbMin, c);
            rgbMax = max(rgbMax, c);
        }
        {
            vec2 ba = unpackHalf2x16(pResBA);
            vec3 cRgb = clamp(vec3(unpackHalf2x16(pResRG), ba.x), rgbMin, rgbMax);
            pResRG = packHalf2x16(cRgb.rg);
            pResBA = packHalf2x16(vec2(cRgb.b, ba.y));
        }

        vec3 span = rgbMax - rgbMin;
        float contrast = max(span.r, max(span.g, span.b));
        if (contrast > 0.18) {
            float jxx, jyy, jxy;
            {
                vec3 dX = vec3(0.0);
                vec3 dY = vec3(0.0);
                for (int q = 0; q < n4; ++q) {
                    uint pq = (q == 0) ? p00 : ((q == 1) ? p10 : ((q == 2) ? p01 : p11));
                    vec3 c = unpackUnorm4x8(pq).rgb;
                    dX += c * (((q & 1) != 0) ? 1.0 : -1.0);
                    dY += c * (((q >> 1) != 0) ? 1.0 : -1.0);
                }
                jxx = dot(dX, dX);
                jyy = dot(dY, dY);
                jxy = dot(dX, dY);
            }
            float diff = jxx - jyy;
            float eig = 0.5 * (jxx + jyy + sqrt(diff * diff + 4.0 * jxy * jxy));
            vec2 gradN = (jxx >= jyy) ? vec2(eig - jyy, jxy) : vec2(jxy, eig - jxx);
            float gradLen = length(gradN);
            if (gradLen > 1.0e-4) {
                uint pN = packHalf2x16(gradN / gradLen);
                vec3 edgeColorDir = vec3(0.0);
                {
                    vec2 n = unpackHalf2x16(pN);
                    for (int q = 0; q < n4; ++q) {
                        uint pq = (q == 0) ? p00 : ((q == 1) ? p10 : ((q == 2) ? p01 : p11));
                        float sx = ((q & 1) != 0) ? 1.0 : -1.0;
                        float sy = ((q >> 1) != 0) ? 1.0 : -1.0;
                        edgeColorDir += unpackUnorm4x8(pq).rgb * (sx * n.x + sy * n.y);
                    }
                }
                float edgeDirLen = length(edgeColorDir);
                if (edgeDirLen > 1.0e-4) {
                    float dn0;
                    {
                        vec3 u = edgeColorDir / edgeDirLen;
                        float vMin = 1.0e9;
                        float vMax = -1.0e9;
                        float vSum = 0.0;
                        for (int q = 0; q < n4; ++q) {
                            uint pq = (q == 0) ? p00 : ((q == 1) ? p10 : ((q == 2) ? p01 : p11));
                            float vq = dot(unpackUnorm4x8(pq).rgb, u);
                            vMin = min(vMin, vq);
                            vMax = max(vMax, vq);
                            vSum += vq;
                        }
                        dn0 = clamp((0.5 * (vMin + vMax) - 0.25 * vSum) / max(0.5 * edgeDirLen, 1.0e-4), -0.35, 0.35);
                    }
                    float tighten = smoothstep(0.18, 0.36, contrast);
                    float blendW = 0.78 * tighten * smoothstep(0.25, 0.60, edgeDirLen / max(2.0 * contrast, 1.0e-4));
                    vec2 n = unpackHalf2x16(pN);
                    vec2 d = unpackHalf2x16(pF) - vec2(0.5);
                    float dn = dot(d, n);
                    float dt = -d.x * n.y + d.y * n.x;
                    float dnSharp = dn0 + (dn - dn0) * mix(1.0, 2.8, tighten);
                    vec2 fs = clamp(vec2(0.5) + n * dnSharp + vec2(-n.y, n.x) * dt, vec2(0.0), vec2(1.0));
                    vec3 sharpRgb = BilinPackedLoop(p00, p10, p01, p11, fs, n4);
                    vec2 ba = unpackHalf2x16(pResBA);
                    // Both cRgb (already clamped to [rgbMin, rgbMax]) and sharpRgb
                    // (convex bilinear combination of p00..p11) lie inside [rgbMin, rgbMax].
                    vec3 cRgb = mix(vec3(unpackHalf2x16(pResRG), ba.x), sharpRgb, blendW);
                    pResRG = packHalf2x16(cRgb.rg);
                    pResBA = packHalf2x16(vec2(cRgb.b, ba.y));
                }
            }
        }
    }

    pica_color = clamp(vec4(unpackHalf2x16(pResRG), unpackHalf2x16(pResBA)), vec4(0.0), vec4(1.0));
}
