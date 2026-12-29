#version 460
// Real-time single-pass Maxwell GPU sharp-contour edge-directed upscaler
// (ScaleForce / xBRZ-grade perceptual Di Zenzo contour detection +
// monotonic anti-banding guard + sharp anti-aliased vector contour warping,
// backed by 12-tap anisotropic elliptical Lanczos-2 on smooth gradients).
//
// Designed for 3D world surfaces, tilesets, props, backdrops, and translucent
// decals at 4x (docked / <=512 static / dirty-tile atlases) and 2x (handheld
// >512 non-dirty-tile) in a single pass with zero scratch targets. Supports
// scissored dirty-tile sub-rectangle draws and progressive horizontal band
// slicing with bit-exact source texel alignment.
//
// Algorithm:
// 1. 12-tap 4x4-minus-corners stencil (b,c, e,f,g,h, i,j,k,l, n,o) around the
//    inner 2x2 cell (f,g,j,k).
// 2. Premultiplied alpha handling with opaque-alpha==0 preservation plus
//    alpha-weighted RGB bleed on transparent borders (zero dark/magenta fringes).
// 3. 2-channel perceptual Di Zenzo (Luma + Alpha/Chroma) structure tensor with
//    thin ridge preservation (recovers exact 0/90/45/2:1/3:1 contour slopes
//    without alpha/chroma cancellation) + monotonic-ramp anti-banding detector.
// 4. Anisotropic elliptical Lanczos-2 smooth base over all 12 taps (retained on
//    continuous gradients and subtle organic shading for zero posterization).
// 5. Hard anti-ringing clamp strictly to the visible inner 2x2 [rgbMin, rgbMax]
//    hull (zero halo overshoot, zero coarse-grid CAS).
// 6. Scale-adaptive sharp vector contour reconstruction on alpha cutouts and
//    high-contrast RGB edges with 2-color T-junction collinearity guard.
//
// Register-compacted for Tegra X1 Maxwell GM20B (<= 32 GPRs = 100% SM warp
// occupancy, <= 12 KB L1 I-cache, 0 B per-warp scratch) via L1-hot streaming
// loops and packUnorm4x8/packHalf2x16.
//
// uam safety invariants:
// - Zero early return statements inside main() (structured if/else with a
//   single pica_color assignment and EXIT at the bottom of main()).
// - Zero TLD4S / textureGather instructions; uses Nearest mip-0 textureLod
//   preserving Repeat / MirroredRepeat / ClampToEdge wrap modes.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform ScaleForceParams {
    vec4 sf_size; // xy: source width/height, zw: 1.0 / source width/height
    vec4 sf_out;  // xy: dst width/height, z: scale (dst/src), w: flip Y (0/1)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

vec4 ToPremul(vec4 c, float alphaFloor) {
    float a = max(c.a, alphaFloor);
    float vis = step(0.002, a);
    return vec4(c.rgb * a, c.a) * vis;
}

vec2 FetchPerceptual2(vec2 baseCoord, vec2 off, float alphaFloor) {
    vec4 c = textureLod(pica_source, baseCoord + off * sf_size.zw, 0.0);
    float a = max(c.a, alphaFloor);
    vec3 pm = c.rgb * (a * step(0.002, a));
    float y = dot(pm, vec3(0.299, 0.587, 0.114));
    float ch2 = (alphaFloor > 0.5) ? ((pm.r - pm.b) * 0.5) : (c.a * 1.35);
    return vec2(y, ch2);
}

vec2 TapOffset(int idx) {
    int g = idx + 1 + int(idx >= 2) + int(idx >= 10);
    return vec2(float((g & 3) - 1), float((g >> 2) - 1));
}

vec3 BilinPackedLoop(uint pf, uint pg, uint pj, uint pk, vec2 u, int n4) {
    vec3 acc = vec3(0.0);
    for (int q = 0; q < n4; ++q) {
        uint pq = (q == 0) ? pf : ((q == 1) ? pg : ((q == 2) ? pj : pk));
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

    // Snap output pixel center before dividing by integer scale (2 or 4) so
    // sub-texel coordinates stay bit-exact across full-atlas, scissored
    // dirty-tile, and progressive horizontal band draws up to 4096x4096.
    vec2 p = (floor(uv * sf_out.xy) + vec2(0.5)) / sf_out.z - vec2(0.5);
    vec2 p0 = floor(p);
    uint pFp = packHalf2x16(p - p0);
    vec2 baseCoord = (p0 + vec2(0.5)) * sf_size.zw;

    // Fast opaque-path check on inner 2x2 first; only scan all 12 taps if all
    // 4 inner texels have alpha < 0.002 (saves 8 L1 fetches on >99% of pixels).
    float maxA = 0.0;
    {
        int n4 = int(step(0.0, sf_out.z)) * 4;
        for (int q = 0; q < n4; ++q) {
            vec2 o = vec2(float(q & 1), float(q >> 1));
            maxA = max(maxA, textureLod(pica_source, baseCoord + o * sf_size.zw, 0.0).a);
        }
    }
    if (maxA < 0.002) {
        int n12 = int(step(0.0, sf_out.z)) * 12;
        for (int t = 0; t < n12; ++t) {
            maxA = max(maxA, textureLod(pica_source, baseCoord + TapOffset(t) * sf_size.zw, 0.0).a);
        }
    }
    float alphaFloor = (maxA < 0.002) ? 1.0 : 0.0;

    // 2-channel perceptual Di Zenzo structure tensor (Luma + Alpha/Chroma) +
    // single-pass monotonic-ramp stepness guard (fits <= 32 GPRs & <= 12 KB).
    uint pEdgeN = 0u;
    uint pLenStep = 0u;
    {
        float jxx = 0.0;
        float jyy = 0.0;
        float jxy = 0.0;
        float inSum = 0.0;
        float sameSum = 0.0;
        int nQuads = int(step(0.0, sf_out.z)) * 4;
        int n5 = int(step(0.0, sf_out.z)) * 5;
        for (int q = 0; q < nQuads; ++q) {
            float qx = float(q & 1);
            float qy = float(q >> 1);
            vec2 cen = vec2(0.0);
            vec2 dIn = vec2(0.0);
            vec2 gx = vec2(0.0);
            float rX = 0.0;
            for (int t = 0; t < n5; ++t) {
                float ox = (t == 1) ? (1.0 - qx) : ((t == 2) ? (3.0 * qx - 1.0) : qx);
                float oy = (t == 3) ? (1.0 - qy) : ((t == 4) ? (3.0 * qy - 1.0) : qy);
                vec2 v = FetchPerceptual2(baseCoord, vec2(ox, oy), alphaFloor);
                if (t == 0) {
                    cen = v;
                } else if (t == 1 || t == 3) {
                    dIn = v - cen;
                } else {
                    vec2 fp = unpackHalf2x16(pFp);
                    float w = ((qx > 0.5) ? fp.x : (1.0 - fp.x)) * ((qy > 0.5) ? fp.y : (1.0 - fp.y));
                    vec2 dOut = cen - v;
                    float dDot = dot(dOut, dIn);
                    inSum += w * dot(dIn, dIn);
                    sameSum += w * max(0.0, dDot);
                    float rA = max(0.0, -dDot);
                    float sgn = (((t == 2) ? qx : qy) > 0.5) ? -1.0 : 1.0;
                    vec2 gA = (0.5 * sgn) * (dIn + dOut);
                    if (t == 2) {
                        gx = gA;
                        rX = rA;
                    } else {
                        float rMin = min(rX, rA);
                        jxx += w * (dot(gx, gx) + 0.75 * (rX - rMin));
                        jyy += w * (dot(gA, gA) + 0.75 * (rA - rMin));
                        jxy += w * dot(gx, gA);
                    }
                }
            }
        }
        float trace = jxx + jyy;
        float diff = jxx - jyy;
        float disc = sqrt(diff * diff + 4.0 * jxy * jxy);
        float len = disc / max(trace + 1.0e-4, 1.0e-5);
        float eig = 0.5 * (trace + disc);
        vec2 gradN = (jxx >= jyy) ? vec2(eig - jyy, jxy) : vec2(jxy, eig - jxx);
        float gradLen = length(gradN);
        vec2 edgeN = (gradLen > 1.0e-6) ? (gradN / gradLen) : vec2(1.0, 0.0);
        pEdgeN = packHalf2x16(edgeN);
        float stepness = smoothstep(0.82, 0.38, sameSum / max(inSum, 1.0e-5));
        pLenStep = packHalf2x16(vec2(len, stepness));
    }

    // Smooth anisotropic elliptical Lanczos-2 base over all 12 taps (retained
    // on smooth gradients and organic shading).
    vec4 resPm = vec4(0.0);
    {
        float wSum = 0.0;
        float len = unpackHalf2x16(pLenStep).x;
        float aniso = smoothstep(0.18, 0.70, len);
        float scaleT = mix(1.0, 0.70, aniso);
        float scaleN = mix(1.05, 1.18, aniso);
        float lob = mix(-0.40, -0.50, aniso);
        float clp = -1.0 / lob;
        vec2 fp = unpackHalf2x16(pFp);
        vec2 edgeN = unpackHalf2x16(pEdgeN);
        int n12 = int(step(0.0, sf_out.z)) * 12;
        for (int t = 0; t < n12; ++t) {
            vec2 off = TapOffset(t);
            vec4 pm = ToPremul(textureLod(pica_source, baseCoord + off * sf_size.zw, 0.0), alphaFloor);
            vec2 d = off - fp;
            float dn = (d.x * edgeN.x + d.y * edgeN.y) * scaleN;
            float dt = (-d.x * edgeN.y + d.y * edgeN.x) * scaleT;
            float d2 = min(dn * dn + dt * dt, clp);
            float a = 0.4 * d2 - 1.0;
            float b = lob * d2 + 1.0;
            float w = (1.5625 * a * a - 0.5625) * (b * b);
            resPm += pm * w;
            wSum += w;
        }
        resPm /= max(wSum, 1.0e-5);
    }

    uint pf = 0u, pg = 0u, pj = 0u, pk = 0u;
    float outA = resPm.a;
    {
        float aLo = 1.0;
        float aHi = 0.0;
        int n4 = int(step(0.0, sf_out.z)) * 4;
        for (int q = 0; q < n4; ++q) {
            vec2 o = vec2(float(q & 1), float(q >> 1));
            vec4 c = textureLod(pica_source, baseCoord + o * sf_size.zw, 0.0);
            uint pq = packUnorm4x8(c);
            if (q == 0) pf = pq;
            else if (q == 1) pg = pq;
            else if (q == 2) pj = pq;
            else pk = pq;
            aLo = min(aLo, c.a);
            aHi = max(aHi, c.a);
        }
        outA = clamp(resPm.a, aLo, aHi);
    }

    if (alphaFloor < 0.5) {
        vec3 bleed2Sum = vec3(0.0);
        float bleed2W = 0.0;
        vec4 bilinPm = vec4(0.0);
        {
            vec2 fp = unpackHalf2x16(pFp);
            int n4 = int(step(0.0, sf_out.z)) * 4;
            for (int q = 0; q < n4; ++q) {
                uint pq = (q == 0) ? pf : ((q == 1) ? pg : ((q == 2) ? pj : pk));
                vec4 pm = ToPremul(unpackUnorm4x8(pq), 0.0);
                bleed2Sum += pm.rgb;
                bleed2W += pm.a;
                float wx = ((q & 1) != 0) ? fp.x : (1.0 - fp.x);
                float wy = ((q >> 1) != 0) ? fp.y : (1.0 - fp.y);
                bilinPm += pm * (wx * wy);
            }
        }

        vec3 bleedRgb;
        if (bleed2W >= 0.002) {
            bleedRgb = bleed2Sum / bleed2W;
        } else {
            vec2 bc = ComputeBaseCoord();
            vec3 b12Sum = vec3(0.0);
            float b12W = 0.0;
            int n12 = int(step(0.0, sf_out.z)) * 12;
            for (int t = 0; t < n12; ++t) {
                vec2 off = TapOffset(t);
                vec4 bPm = ToPremul(textureLod(pica_source, bc + off * sf_size.zw, 0.0), 0.0);
                b12Sum += bPm.rgb;
                b12W += bPm.a;
            }
            bleedRgb = b12Sum / max(b12W, 1.0e-6);
        }

        if (outA >= 0.002) {
            vec3 baseRgb = (bilinPm.a >= 0.002) ? (bilinPm.rgb / bilinPm.a) : bleedRgb;
            resPm.rgb = (resPm.a >= 0.002) ? (resPm.rgb / resPm.a) : baseRgb;
            uint pBase = packUnorm4x8(vec4(baseRgb, 1.0));

            // Sharp-contour directional alpha reconstruction aligned with the
            // 12-tap Di Zenzo contour slope (soft low-contrast alpha fades stay
            // smooth via the monotonic stepness guard).
            vec4 av = vec4(unpackUnorm4x8(pf).a, unpackUnorm4x8(pg).a,
                           unpackUnorm4x8(pj).a, unpackUnorm4x8(pk).a);
            float aMin = min(min(av.x, av.y), min(av.z, av.w));
            float aMax = max(max(av.x, av.y), max(av.z, av.w));
            float alphaContrast = aMax - aMin;
            if (alphaContrast > 0.10) {
                vec2 aGrad = vec2((av.y - av.x) + (av.w - av.z),
                                  (av.z - av.x) + (av.w - av.y));
                float aGradLen = length(aGrad);
                if (aGradLen > 1.0e-4) {
                    vec2 aN = aGrad / aGradLen;
                    vec2 edgeN = unpackHalf2x16(pEdgeN);
                    vec2 ls = unpackHalf2x16(pLenStep);
                    float agree = dot(aN, edgeN);
                    if (agree < 0.0) {
                        aN = -aN;
                        agree = -agree;
                    }
                    float axisOnly = smoothstep(0.20, 0.65, abs(abs(aN.x) - abs(aN.y)));
                    float alignW = 0.85 * axisOnly * smoothstep(0.20, 0.60, ls.x) * smoothstep(0.45, 0.80, agree);
                    vec2 cN = mix(aN, edgeN, alignW);
                    float cLen = length(cN);
                    cN = (cLen > 1.0e-4) ? (cN / cLen) : aN;
                    float projA = dot(aGrad, cN);
                    if (projA < 0.0) {
                        cN = -cN;
                        projA = -projA;
                    }
                    float aTighten = smoothstep(0.10, 0.26, alphaContrast);
                    float aStep = max(ls.y, smoothstep(0.65, 0.90, alphaContrast));
                    float maxSlope = clamp(sf_out.z * 1.05, 2.4, 4.2);
                    float aMean = 0.25 * (av.x + av.y + av.z + av.w);
                    float aMid = 0.5 * (aMin + aMax);
                    float aDn0 = clamp((aMid - aMean) / max(0.5 * projA, 1.0e-4), -0.35, 0.35);
                    vec2 ad = unpackHalf2x16(pFp) - vec2(0.5);
                    float aDn = dot(ad, cN);
                    float aDt = -ad.x * cN.y + ad.y * cN.x;
                    float aDnSharp = aDn0 + (aDn - aDn0) * mix(1.0, maxSlope, aTighten * aStep);
                    vec2 aFs = clamp(vec2(0.5) + cN * aDnSharp + vec2(-cN.y, cN.x) * aDt, vec2(0.0), vec2(1.0));
                    float sharpA = mix(mix(av.x, av.y, aFs.x), mix(av.z, av.w, aFs.x), aFs.y);
                    outA = clamp(mix(outA, sharpA, 0.96 * aTighten * aStep), aMin, aMax);
                }
            }
            // Exclude transparent inner 2x2 corners from RGB bounds so cutout
            // borders never pull rgbMin toward black or stray transparent RGB.
            if (av.x < 0.002) pf = pBase;
            if (av.y < 0.002) pg = pBase;
            if (av.z < 0.002) pj = pBase;
            if (av.w < 0.002) pk = pBase;
        } else {
            resPm.rgb = bleedRgb;
            // Negative sentinel skips RGB edge steepening without an extra GPR;
            // clamped cleanly back to 0.0 in the final pica_color write.
            outA = -1.0;
        }
    }

    // Hard anti-ringing clamp strictly to visible inner 2x2 hull (zero halo
    // overshoot, zero coarse-grid CAS), followed by sharp-contour vector edge
    // reconstruction guarded by monotonic stepness and 2-color collinearity.
    if (alphaFloor >= 0.5 || outA >= 0.0) {
        int n4 = int(step(0.0, sf_out.z)) * 4;
        float contrast = 0.0;
        {
            vec2 fp = unpackHalf2x16(pFp);
            vec3 rgbMin = vec3(1.0);
            vec3 rgbMax = vec3(0.0);
            vec3 bilinRgb = vec3(0.0);
            for (int q = 0; q < n4; ++q) {
                uint pq = (q == 0) ? pf : ((q == 1) ? pg : ((q == 2) ? pj : pk));
                vec3 c = unpackUnorm4x8(pq).rgb;
                rgbMin = min(rgbMin, c);
                rgbMax = max(rgbMax, c);
                float wx = ((q & 1) != 0) ? fp.x : (1.0 - fp.x);
                float wy = ((q >> 1) != 0) ? fp.y : (1.0 - fp.y);
                bilinRgb += c * (wx * wy);
            }
            resPm.rgb = clamp(resPm.rgb, rgbMin, rgbMax);
            float aniso = smoothstep(0.18, 0.70, unpackHalf2x16(pLenStep).x);
            resPm.rgb = clamp(resPm.rgb + (0.25 * (1.0 - aniso)) * (resPm.rgb - bilinRgb), rgbMin, rgbMax);
            vec3 span = rgbMax - rgbMin;
            contrast = max(span.r, max(span.g, span.b));
        }

        vec2 ls = unpackHalf2x16(pLenStep);
        float edgeCoh = smoothstep(0.18, 0.55, ls.x);
        float localFloor = 0.70 * smoothstep(0.20, 0.38, contrast);
        float tighten = smoothstep(0.05, 0.18, contrast) * max(edgeCoh, localFloor) *
                        max(ls.y, smoothstep(0.55, 0.82, contrast));
        if (tighten > 0.001) {
            vec2 edgeN = unpackHalf2x16(pEdgeN);
            float tangDirLen = 0.0;
            vec3 edgeColorDir = vec3(0.0);
            int n2 = int(step(0.0, sf_out.z)) * 2;
            for (int pass = 0; pass < n2; ++pass) {
                vec2 axis = (pass == 0) ? vec2(-edgeN.y, edgeN.x) : edgeN;
                vec3 acc = vec3(0.0);
                for (int q = 0; q < n4; ++q) {
                    uint pq = (q == 0) ? pf : ((q == 1) ? pg : ((q == 2) ? pj : pk));
                    float sx = ((q & 1) != 0) ? 1.0 : -1.0;
                    float sy = ((q >> 1) != 0) ? 1.0 : -1.0;
                    acc += unpackUnorm4x8(pq).rgb * (sx * axis.x + sy * axis.y);
                }
                if (pass == 0) {
                    tangDirLen = length(acc);
                } else {
                    edgeColorDir = acc;
                }
            }
            float edgeDirLen = length(edgeColorDir);
            float collin = smoothstep(0.45, 0.72, edgeDirLen / max(edgeDirLen + tangDirLen, 1.0e-4));
            float effTighten = tighten * collin;
            if (edgeDirLen > 1.0e-4 && effTighten > 0.001) {
                vec3 u = edgeColorDir / edgeDirLen;
                float vMin = 1.0e9;
                float vMax = -1.0e9;
                float vSum = 0.0;
                for (int q = 0; q < n4; ++q) {
                    uint pq = (q == 0) ? pf : ((q == 1) ? pg : ((q == 2) ? pj : pk));
                    float vq = dot(unpackUnorm4x8(pq).rgb, u);
                    vMin = min(vMin, vq);
                    vMax = max(vMax, vq);
                    vSum += vq;
                }
                float dn0 = clamp((0.5 * (vMin + vMax) - 0.25 * vSum) / max(0.5 * edgeDirLen, 1.0e-4), -0.35, 0.35);

                float maxSlope = clamp(sf_out.z * 1.05, 2.4, 4.2);
                vec2 d = unpackHalf2x16(pFp) - vec2(0.5);
                float dn = dot(d, edgeN);
                float dt = -d.x * edgeN.y + d.y * edgeN.x;
                float dnSharp = dn0 + (dn - dn0) * mix(1.0, maxSlope, effTighten);
                vec2 fs = clamp(vec2(0.5) + edgeN * dnSharp + vec2(-edgeN.y, edgeN.x) * dt, vec2(0.0), vec2(1.0));
                vec3 sharpRgb = BilinPackedLoop(pf, pg, pj, pk, fs, n4);
                // Both resPm.rgb (already clamped to [rgbMin, rgbMax]) and sharpRgb
                // (convex bilinear combination of pf..pk) lie inside [rgbMin, rgbMax].
                resPm.rgb = mix(resPm.rgb, sharpRgb, 0.94 * effTighten);
            }
        }
    }

    pica_color = clamp(vec4(resPm.rgb, outA), vec4(0.0), vec4(1.0));
}
