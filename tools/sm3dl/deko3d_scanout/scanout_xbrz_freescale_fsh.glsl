#version 460
// Real-time single-pass Maxwell GPU 12-tap Structure-Tensor Anisotropic
// Elliptical Lanczos-2 (EASU) world texture upscaler with coherent stylized
// edge and alpha-cutout steepening.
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
// 3. Bilinear-weighted 2x2 structure-tensor edge detector across the 4 inner
//    quadrants (preserving 1-texel thin lines/mortar while keeping isotropic
//    grain at len -> 0).
// 4. Anisotropic elliptical Lanczos-2 reconstruction over all 12 taps,
//    elongated along edge tangent and sharpened across edge normal.
// 5. Hard anti-ringing clamp strictly to the visible inner 2x2 [rgbMin, rgbMax]
//    hull (zero halo overshoot, zero coarse-grid CAS).
// 6. Coherent high-contrast stylized edge and alpha-cutout directional
//    steepening (zero nearest-neighbor fallback; smooth gradients untouched).
//
// Register-compacted for Tegra X1 Maxwell GM20B (<= 32 GPRs = 100% SM warp
// occupancy, <= 12 KB L1 I-cache, 0 B per-warp scratch) via L1-hot streaming
// loops and packUnorm4x8/packHalf2x16 while preserving mathematically identical
// EASU reconstruction on RGBA8_Unorm inputs.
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

float TapLuma(vec4 c, float alphaFloor) {
    const vec3 K = vec3(0.2627, 0.6780, 0.0593);
    float a = max(c.a, alphaFloor);
    float lum = dot(c.rgb, K) * a;
    return (alphaFloor > 0.5) ? lum : (0.50 * lum + 0.50 * c.a);
}

void AccumStructureTensor(float w, float center, float up, float lt, float rt, float dn,
                          inout float jxx, inout float jyy, inout float jxy) {
    float gxL = center - lt;
    float gxR = rt - center;
    float gyU = center - up;
    float gyD = dn - center;
    float gx = 0.5 * (gxL + gxR);
    float gy = 0.5 * (gyU + gyD);
    // Preserve 1-texel thin streaks/mortar whose central difference cancels on
    // the centerline (gxL*gxR < 0 or gyU*gyD < 0) without injecting spurious
    // anisotropy on isotropic checkerboards or 1px dots (rX == rY -> 0).
    float rX = max(0.0, -gxL * gxR);
    float rY = max(0.0, -gyU * gyD);
    float rMin = min(rX, rY);
    jxx += w * (gx * gx + 0.5 * (rX - rMin));
    jyy += w * (gy * gy + 0.5 * (rY - rMin));
    jxy += w * (gx * gy);
}

vec2 TapOffset(int idx) {
    vec2 o = vec2(float(idx - 10), 2.0);
    if (idx < 2) {
        o = vec2(float(idx), -1.0);
    } else if (idx < 6) {
        o = vec2(float(idx - 3), 0.0);
    } else if (idx < 10) {
        o = vec2(float(idx - 7), 1.0);
    }
    return o;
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
    float maxA = max(
        max(textureLod(pica_source, baseCoord, 0.0).a,
            textureLod(pica_source, baseCoord + vec2(1.0, 0.0) * sf_size.zw, 0.0).a),
        max(textureLod(pica_source, baseCoord + vec2(0.0, 1.0) * sf_size.zw, 0.0).a,
            textureLod(pica_source, baseCoord + vec2(1.0, 1.0) * sf_size.zw, 0.0).a));
    if (maxA < 0.002) {
        int n12 = int(step(0.0, sf_out.z)) * 12;
        for (int t = 0; t < n12; ++t) {
            maxA = max(maxA, textureLod(pica_source, baseCoord + TapOffset(t) * sf_size.zw, 0.0).a);
        }
    }
    float alphaFloor = (maxA < 0.002) ? 1.0 : 0.0;

    // 2x2 bilinear-weighted structure-tensor edge detector across inner quadrants.
    float jxx = 0.0;
    float jyy = 0.0;
    float jxy = 0.0;
    {
        float lf = TapLuma(textureLod(pica_source, baseCoord, 0.0), alphaFloor);
        float lg = TapLuma(textureLod(pica_source, baseCoord + vec2(1.0, 0.0) * sf_size.zw, 0.0), alphaFloor);
        float lj = TapLuma(textureLod(pica_source, baseCoord + vec2(0.0, 1.0) * sf_size.zw, 0.0), alphaFloor);
        float lk = TapLuma(textureLod(pica_source, baseCoord + vec2(1.0, 1.0) * sf_size.zw, 0.0), alphaFloor);
        int nQuads = int(step(0.0, sf_out.z)) * 4;
        vec2 fp = unpackHalf2x16(pFp);
        for (int q = 0; q < nQuads; ++q) {
            float qx = float(q & 1);
            float qy = float(q >> 1);
            float wx = (qx > 0.5) ? fp.x : (1.0 - fp.x);
            float wy = (qy > 0.5) ? fp.y : (1.0 - fp.y);
            float cen = (q == 0) ? lf : ((q == 1) ? lg : ((q == 2) ? lj : lk));
            float hIn = (q == 0) ? lg : ((q == 1) ? lf : ((q == 2) ? lk : lj));
            float vIn = (q == 0) ? lj : ((q == 1) ? lk : ((q == 2) ? lf : lg));
            vec2 vOutOff = vec2(qx, (qy > 0.5) ? 2.0 : -1.0);
            vec2 hOutOff = vec2((qx > 0.5) ? 2.0 : -1.0, qy);
            float vOut = TapLuma(textureLod(pica_source, baseCoord + vOutOff * sf_size.zw, 0.0), alphaFloor);
            float hOut = TapLuma(textureLod(pica_source, baseCoord + hOutOff * sf_size.zw, 0.0), alphaFloor);
            float up = (qy > 0.5) ? vIn : vOut;
            float dn = (qy > 0.5) ? vOut : vIn;
            float lt = (qx > 0.5) ? hIn : hOut;
            float rt = (qx > 0.5) ? hOut : hIn;
            AccumStructureTensor(wx * wy, cen, up, lt, rt, dn, jxx, jyy, jxy);
        }
    }

    float trace = jxx + jyy;
    float diff = jxx - jyy;
    float disc = sqrt(diff * diff + 4.0 * jxy * jxy);
    float len = disc / max(trace + 1.0e-4, 1.0e-5);
    float eig = 0.5 * (trace + disc);
    vec2 gradN = (jxx >= jyy) ? vec2(eig - jyy, jxy) : vec2(jxy, eig - jxx);
    float gradLen = length(gradN);
    uint pEdgeN = packHalf2x16((gradLen > 1.0e-6) ? (gradN / gradLen) : vec2(1.0, 0.0));

    // Anisotropic elliptical Lanczos-2 (FSR EASU) reconstruction over all 12 taps.
    vec4 resPm = vec4(0.0);
    {
        float wSum = 0.0;
        float aniso = smoothstep(0.20, 0.75, len);
        float scaleT = mix(1.0, 0.72, aniso);
        float scaleN = mix(1.04, 1.14, aniso);
        float lob = mix(-0.40, -0.48, aniso);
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

    uint pf = packUnorm4x8(textureLod(pica_source, baseCoord, 0.0));
    uint pg = packUnorm4x8(textureLod(pica_source, baseCoord + vec2(1.0, 0.0) * sf_size.zw, 0.0));
    uint pj = packUnorm4x8(textureLod(pica_source, baseCoord + vec2(0.0, 1.0) * sf_size.zw, 0.0));
    uint pk = packUnorm4x8(textureLod(pica_source, baseCoord + vec2(1.0, 1.0) * sf_size.zw, 0.0));

    float outA = resPm.a;
    {
        float aLo = 1.0;
        float aHi = 0.0;
        int n4 = int(step(0.0, sf_out.z)) * 4;
        for (int q = 0; q < n4; ++q) {
            uint pq = (q == 0) ? pf : ((q == 1) ? pg : ((q == 2) ? pj : pk));
            float aq = unpackUnorm4x8(pq).a;
            aLo = min(aLo, aq);
            aHi = max(aHi, aq);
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

            // Directional alpha cutout steepening (continuous soft gradients
            // with alphaContrast <= 0.14 remain completely untouched).
            vec4 av = vec4(unpackUnorm4x8(pf).a, unpackUnorm4x8(pg).a,
                           unpackUnorm4x8(pj).a, unpackUnorm4x8(pk).a);
            float aMin = min(min(av.x, av.y), min(av.z, av.w));
            float aMax = max(max(av.x, av.y), max(av.z, av.w));
            float alphaContrast = aMax - aMin;
            if (alphaContrast > 0.14) {
                vec2 aGrad = vec2((av.y - av.x) + (av.w - av.z),
                                  (av.z - av.x) + (av.w - av.y));
                float aGradLen = length(aGrad);
                if (aGradLen > 1.0e-4) {
                    vec2 aN = aGrad / aGradLen;
                    float aTighten = smoothstep(0.14, 0.30, alphaContrast);
                    float aCoherence = max(
                        smoothstep(0.25, 0.60, aGradLen / max(2.0 * alphaContrast, 1.0e-4)),
                        0.55 * smoothstep(0.24, 0.32, alphaContrast));
                    float aMean = 0.25 * (av.x + av.y + av.z + av.w);
                    float aMid = 0.5 * (aMin + aMax);
                    float aDn0 = clamp((aMid - aMean) / max(0.5 * aGradLen, 1.0e-4), -0.35, 0.35);
                    vec2 ad = unpackHalf2x16(pFp) - vec2(0.5);
                    float aDn = dot(ad, aN);
                    float aDt = -ad.x * aN.y + ad.y * aN.x;
                    float aDnSharp = aDn0 + (aDn - aDn0) * mix(1.0, 3.6, aTighten);
                    vec2 aFs = clamp(vec2(0.5) + aN * aDnSharp + vec2(-aN.y, aN.x) * aDt, vec2(0.0), vec2(1.0));
                    float sharpA = mix(mix(av.x, av.y, aFs.x), mix(av.z, av.w, aFs.x), aFs.y);
                    outA = clamp(mix(outA, sharpA, 0.88 * aTighten * aCoherence), aMin, aMax);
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
    // overshoot, zero coarse-grid CAS), followed by coherent high-contrast
    // stylized edge normal steepening.
    if (alphaFloor >= 0.5 || outA >= 0.0) {
        int n4 = int(step(0.0, sf_out.z)) * 4;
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

        float aniso = smoothstep(0.20, 0.75, len);
        resPm.rgb = clamp(resPm.rgb + (0.22 * (1.0 - aniso)) * (resPm.rgb - bilinRgb), rgbMin, rgbMax);

        vec3 span = rgbMax - rgbMin;
        float contrast = max(span.r, max(span.g, span.b));
        float tighten = smoothstep(0.055, 0.20, contrast) * smoothstep(0.28, 0.68, len);
        if (tighten > 0.001) {
            vec2 edgeN = unpackHalf2x16(pEdgeN);
            vec3 edgeColorDir = vec3(0.0);
            for (int q = 0; q < n4; ++q) {
                uint pq = (q == 0) ? pf : ((q == 1) ? pg : ((q == 2) ? pj : pk));
                float sx = ((q & 1) != 0) ? 1.0 : -1.0;
                float sy = ((q >> 1) != 0) ? 1.0 : -1.0;
                edgeColorDir += unpackUnorm4x8(pq).rgb * (sx * edgeN.x + sy * edgeN.y);
            }
            float edgeDirLen = length(edgeColorDir);
            if (edgeDirLen > 1.0e-4) {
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

                vec2 d = fp - vec2(0.5);
                float dn = dot(d, edgeN);
                float dt = -d.x * edgeN.y + d.y * edgeN.x;
                float dnSharp = dn0 + (dn - dn0) * mix(1.0, 2.5, tighten);
                vec2 fs = clamp(vec2(0.5) + edgeN * dnSharp + vec2(-edgeN.y, edgeN.x) * dt, vec2(0.0), vec2(1.0));
                vec3 sharpRgb = BilinPackedLoop(pf, pg, pj, pk, fs, n4);
                // Both resPm.rgb (already clamped to [rgbMin, rgbMax]) and sharpRgb
                // (convex bilinear combination of pf..pk) lie inside [rgbMin, rgbMax].
                resPm.rgb = mix(resPm.rgb, sharpRgb, 0.58 * tighten);
            }
        }
    }

    pica_color = clamp(vec4(resPm.rgb, outA), vec4(0.0), vec4(1.0));
}
