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
    return (alphaFloor > 0.5) ? lum : (0.75 * lum + 0.25 * c.a);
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

float Lanczos2AnisoWeight(vec2 tapOff, vec2 fp, vec2 edgeN, vec2 edgeT,
                          float scaleN, float scaleT, float lob, float clp) {
    vec2 d = tapOff - fp;
    float dn = dot(d, edgeN) * scaleN;
    float dt = dot(d, edgeT) * scaleT;
    float d2 = min(dn * dn + dt * dt, clp);
    float a = 0.4 * d2 - 1.0;
    float b = lob * d2 + 1.0;
    return (1.5625 * a * a - 0.5625) * (b * b);
}

void main() {
    vec2 uv = pica_uv;
    if (sf_out.w != 0.0) {
        uv.y = 1.0 - uv.y;
    }

    // Snap output pixel center before dividing by integer scale (2 or 4) so
    // sub-texel coordinates stay bit-exact across full-atlas, scissored
    // dirty-tile, and progressive horizontal band draws up to 4096x4096.
    float scale = sf_out.z;
    vec2 dstPx = floor(uv * sf_out.xy) + vec2(0.5);
    vec2 texelPos = dstPx / scale;
    vec2 p = texelPos - vec2(0.5);
    vec2 p0 = floor(p);
    vec2 fp = p - p0;
    vec2 baseCoord = (p0 + vec2(0.5)) * sf_size.zw;

    // 12-tap 4x4-minus-corners stencil around inner 2x2 (f, g, j, k):
    //       b(0,-1)  c(1,-1)
    // e(-1,0) f(0,0) g(1,0) h(2,0)
    // i(-1,1) j(0,1) k(1,1) l(2,1)
    //       n(0,2)  o(1,2)
    vec4 b = textureLod(pica_source, baseCoord + vec2( 0.0, -1.0) * sf_size.zw, 0.0);
    vec4 c = textureLod(pica_source, baseCoord + vec2( 1.0, -1.0) * sf_size.zw, 0.0);
    vec4 e = textureLod(pica_source, baseCoord + vec2(-1.0,  0.0) * sf_size.zw, 0.0);
    vec4 f = textureLod(pica_source, baseCoord, 0.0);
    vec4 g = textureLod(pica_source, baseCoord + vec2( 1.0,  0.0) * sf_size.zw, 0.0);
    vec4 h = textureLod(pica_source, baseCoord + vec2( 2.0,  0.0) * sf_size.zw, 0.0);
    vec4 i = textureLod(pica_source, baseCoord + vec2(-1.0,  1.0) * sf_size.zw, 0.0);
    vec4 j = textureLod(pica_source, baseCoord + vec2( 0.0,  1.0) * sf_size.zw, 0.0);
    vec4 k = textureLod(pica_source, baseCoord + vec2( 1.0,  1.0) * sf_size.zw, 0.0);
    vec4 l = textureLod(pica_source, baseCoord + vec2( 2.0,  1.0) * sf_size.zw, 0.0);
    vec4 n = textureLod(pica_source, baseCoord + vec2( 0.0,  2.0) * sf_size.zw, 0.0);
    vec4 o = textureLod(pica_source, baseCoord + vec2( 1.0,  2.0) * sf_size.zw, 0.0);

    float maxA = max(max(max(b.a, c.a), max(e.a, f.a)),
                     max(max(max(g.a, h.a), max(i.a, j.a)),
                         max(max(k.a, l.a), max(n.a, o.a))));
    float alphaFloor = (maxA < 0.002) ? 1.0 : 0.0;

    vec4 pmb = ToPremul(b, alphaFloor);
    vec4 pmc = ToPremul(c, alphaFloor);
    vec4 pme = ToPremul(e, alphaFloor);
    vec4 pmf = ToPremul(f, alphaFloor);
    vec4 pmg = ToPremul(g, alphaFloor);
    vec4 pmh = ToPremul(h, alphaFloor);
    vec4 pmi = ToPremul(i, alphaFloor);
    vec4 pmj = ToPremul(j, alphaFloor);
    vec4 pmk = ToPremul(k, alphaFloor);
    vec4 pml = ToPremul(l, alphaFloor);
    vec4 pmn = ToPremul(n, alphaFloor);
    vec4 pmo = ToPremul(o, alphaFloor);

    // 2x2 bilinear-weighted structure-tensor edge detector across inner quadrants.
    float lb = TapLuma(b, alphaFloor);
    float lc = TapLuma(c, alphaFloor);
    float le = TapLuma(e, alphaFloor);
    float lf = TapLuma(f, alphaFloor);
    float lg = TapLuma(g, alphaFloor);
    float lh = TapLuma(h, alphaFloor);
    float li = TapLuma(i, alphaFloor);
    float lj = TapLuma(j, alphaFloor);
    float lk = TapLuma(k, alphaFloor);
    float ll = TapLuma(l, alphaFloor);
    float ln = TapLuma(n, alphaFloor);
    float lo = TapLuma(o, alphaFloor);

    float jxx = 0.0;
    float jyy = 0.0;
    float jxy = 0.0;
    AccumStructureTensor((1.0 - fp.x) * (1.0 - fp.y), lf, lb, le, lg, lj, jxx, jyy, jxy);
    AccumStructureTensor(fp.x * (1.0 - fp.y),         lg, lc, lf, lh, lk, jxx, jyy, jxy);
    AccumStructureTensor((1.0 - fp.x) * fp.y,         lj, lf, li, lk, ln, jxx, jyy, jxy);
    AccumStructureTensor(fp.x * fp.y,                 lk, lg, lj, ll, lo, jxx, jyy, jxy);

    float trace = jxx + jyy;
    float diff = jxx - jyy;
    float disc = sqrt(diff * diff + 4.0 * jxy * jxy);
    float len = disc / max(trace + 1.0e-4, 1.0e-5);
    float eig = 0.5 * (trace + disc);
    vec2 gradN = (jxx >= jyy) ? vec2(eig - jyy, jxy) : vec2(jxy, eig - jxx);
    float gradLen = length(gradN);
    vec2 edgeN = (gradLen > 1.0e-6) ? (gradN / gradLen) : vec2(1.0, 0.0);
    vec2 edgeT = vec2(-edgeN.y, edgeN.x);

    // Anisotropic elliptical Lanczos-2 (FSR EASU) reconstruction over all 12 taps:
    // moderates tangent elongation (scaleT -> 0.72) and tightens the normal &
    // negative sharpening lobes (scaleN 1.04..1.14, lob -0.40..-0.48) so stone/
    // sandstone micro-grain stays crisp without painterly smearing.
    float aniso = smoothstep(0.20, 0.75, len);
    float scaleT = mix(1.0, 0.72, aniso);
    float scaleN = mix(1.04, 1.14, aniso);
    float lob = mix(-0.40, -0.48, aniso);
    float clp = -1.0 / lob;

    vec4 accumPm = vec4(0.0);
    float wSum = 0.0;
    float w;
    w = Lanczos2AnisoWeight(vec2( 0.0, -1.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmb * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 1.0, -1.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmc * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2(-1.0,  0.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pme * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 0.0,  0.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmf * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 1.0,  0.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmg * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 2.0,  0.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmh * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2(-1.0,  1.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmi * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 0.0,  1.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmj * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 1.0,  1.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmk * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 2.0,  1.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pml * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 0.0,  2.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmn * w; wSum += w;
    w = Lanczos2AnisoWeight(vec2( 1.0,  2.0), fp, edgeN, edgeT, scaleN, scaleT, lob, clp); accumPm += pmo * w; wSum += w;
    vec4 resPm = accumPm / max(wSum, 1.0e-5);

    float aMin = min(min(f.a, g.a), min(j.a, k.a));
    float aMax = max(max(f.a, g.a), max(j.a, k.a));
    float outA = clamp(resPm.a, aMin, aMax);

    vec3 rf = f.rgb;
    vec3 rg = g.rgb;
    vec3 rj = j.rgb;
    vec3 rk = k.rgb;
    vec3 resRgb = resPm.rgb;
    bool runRgbEdgeSteepen = true;

    if (alphaFloor < 0.5) {
        vec3 bleed2Sum = pmf.rgb + pmg.rgb + pmj.rgb + pmk.rgb;
        float bleed2W = pmf.a + pmg.a + pmj.a + pmk.a;
        vec3 bleed12Sum = pmb.rgb + pmc.rgb + pme.rgb + pmf.rgb + pmg.rgb + pmh.rgb +
                          pmi.rgb + pmj.rgb + pmk.rgb + pml.rgb + pmn.rgb + pmo.rgb;
        float bleed12W = pmb.a + pmc.a + pme.a + pmf.a + pmg.a + pmh.a +
                         pmi.a + pmj.a + pmk.a + pml.a + pmn.a + pmo.a;
        vec3 bleedRgb = (bleed2W >= 0.002) ? (bleed2Sum / bleed2W) : (bleed12Sum / max(bleed12W, 1.0e-6));

        if (outA >= 0.002) {
            vec4 bilinPm = mix(mix(pmf, pmg, fp.x), mix(pmj, pmk, fp.x), fp.y);
            vec3 baseRgb = (bilinPm.a >= 0.002) ? (bilinPm.rgb / bilinPm.a) : bleedRgb;
            resRgb = (resPm.a >= 0.002) ? (resPm.rgb / resPm.a) : baseRgb;
            // Exclude transparent inner 2x2 corners from RGB bounds so cutout
            // borders never pull rgbMin toward black or stray transparent RGB.
            rf = (f.a >= 0.002) ? f.rgb : baseRgb;
            rg = (g.a >= 0.002) ? g.rgb : baseRgb;
            rj = (j.a >= 0.002) ? j.rgb : baseRgb;
            rk = (k.a >= 0.002) ? k.rgb : baseRgb;

            // Directional alpha cutout steepening (continuous soft gradients
            // with alphaContrast <= 0.18 remain completely untouched).
            float alphaContrast = aMax - aMin;
            if (alphaContrast > 0.18) {
                vec2 aGrad = vec2((g.a - f.a) + (k.a - j.a),
                                  (j.a - f.a) + (k.a - g.a));
                float aGradLen = length(aGrad);
                if (aGradLen > 1.0e-4) {
                    vec2 aN = aGrad / aGradLen;
                    vec2 aT = vec2(-aN.y, aN.x);
                    float aTighten = smoothstep(0.18, 0.36, alphaContrast);
                    float aCoherence = smoothstep(0.25, 0.60, aGradLen / max(2.0 * alphaContrast, 1.0e-4));
                    float aMean = 0.25 * (f.a + g.a + j.a + k.a);
                    float aMid = 0.5 * (aMin + aMax);
                    float aDn0 = clamp((aMid - aMean) / max(0.5 * aGradLen, 1.0e-4), -0.35, 0.35);
                    vec2 ad = fp - vec2(0.5);
                    float aDn = dot(ad, aN);
                    float aDt = dot(ad, aT);
                    float aSteep = mix(1.0, 2.8, aTighten);
                    float aDnSharp = aDn0 + (aDn - aDn0) * aSteep;
                    vec2 aFs = clamp(vec2(0.5) + aN * aDnSharp + aT * aDt, vec2(0.0), vec2(1.0));
                    float sharpA = mix(mix(f.a, g.a, aFs.x), mix(j.a, k.a, aFs.x), aFs.y);
                    outA = clamp(mix(outA, sharpA, 0.78 * aTighten * aCoherence), aMin, aMax);
                }
            }
        } else {
            resRgb = bleedRgb;
            outA = 0.0;
            runRgbEdgeSteepen = false;
        }
    }

    // Hard anti-ringing clamp strictly to visible inner 2x2 hull (zero halo
    // overshoot, zero coarse-grid CAS), followed by coherent high-contrast
    // stylized edge normal steepening.
    if (runRgbEdgeSteepen) {
        vec3 rgbMin = min(min(rf, rg), min(rj, rk));
        vec3 rgbMax = max(max(rf, rg), max(rj, rk));
        resRgb = clamp(resRgb, rgbMin, rgbMax);

        vec3 bilinRgb = mix(mix(rf, rg, fp.x), mix(rj, rk, fp.x), fp.y);
        resRgb = clamp(resRgb + (0.22 * (1.0 - aniso)) * (resRgb - bilinRgb), rgbMin, rgbMax);

        vec3 span = rgbMax - rgbMin;
        float contrast = max(span.r, max(span.g, span.b));
        float tighten = smoothstep(0.07, 0.24, contrast) * smoothstep(0.32, 0.72, len);
        if (tighten > 0.001) {
            vec3 dX = (rg - rf) + (rk - rj);
            vec3 dY = (rj - rf) + (rk - rg);
            vec3 edgeColorDir = dX * edgeN.x + dY * edgeN.y;
            float edgeDirLen = length(edgeColorDir);
            if (edgeDirLen > 1.0e-4) {
                vec3 u = edgeColorDir / edgeDirLen;
                float vf = dot(rf, u);
                float vg = dot(rg, u);
                float vj = dot(rj, u);
                float vk = dot(rk, u);
                float vMin = min(min(vf, vg), min(vj, vk));
                float vMax = max(max(vf, vg), max(vj, vk));
                float vMean = 0.25 * (vf + vg + vj + vk);
                float vMid = 0.5 * (vMin + vMax);
                float dn0 = clamp((vMid - vMean) / max(0.5 * edgeDirLen, 1.0e-4), -0.35, 0.35);

                vec2 d = fp - vec2(0.5);
                float dn = dot(d, edgeN);
                float dt = dot(d, edgeT);
                float steepen = mix(1.0, 2.2, tighten);
                float dnSharp = dn0 + (dn - dn0) * steepen;
                vec2 fs = clamp(vec2(0.5) + edgeN * dnSharp + edgeT * dt, vec2(0.0), vec2(1.0));
                vec3 sharpRgb = mix(mix(rf, rg, fs.x), mix(rj, rk, fs.x), fs.y);
                resRgb = clamp(mix(resRgb, sharpRgb, 0.50 * tighten), rgbMin, rgbMax);
            }
        }
    }

    pica_color = clamp(vec4(resRgb, outA), vec4(0.0), vec4(1.0));
}
