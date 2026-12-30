#version 460
// Compile-time specialization macros (defaults build the full fallback shader):
// - POST_ENABLE_AO:        1 = half-res Bilateral Depth AO + convex shine
// - POST_ENABLE_DEBUG:     1 = AO / depth debug views (pica_post3.w)
// - POST_ENABLE_LIGHTROOM: 1 = 7-band Lightroom hue/sat adjustment
// - POST_ENABLE_FAR_CAS:   1 = depth-attenuated CAS (casfar)
// - POST_ENABLE_GAMMA:     1 = non-unit pow() gamma inside Grade()
// - POST_GI_MODE:          0 = GI off, 1 = legacy additive GI only,
//                          2 = Glamayre multiplicative GI only, 3 = dynamic both
// - POST_COMPACT_CAS:      1 = unrolled 4-tap back-to-back TLD CAS + inlined SMAA
//                              blend taps keeping GM20B GPRs <= 28 (100% occupancy)
// - POST_GRADE_VIB_ONLY:   1 = straight-line clamp + vibrance Grade() fast path
//                              (selected only when Grade!=0, Exposure==1, Gamma==1,
//                              Saturation==0, Lift==1)
#ifndef POST_ENABLE_AO
#define POST_ENABLE_AO 1
#endif
#ifndef POST_ENABLE_DEBUG
#define POST_ENABLE_DEBUG 1
#endif
#ifndef POST_ENABLE_LIGHTROOM
#define POST_ENABLE_LIGHTROOM 1
#endif
#ifndef POST_ENABLE_FAR_CAS
#define POST_ENABLE_FAR_CAS 1
#endif
#ifndef POST_ENABLE_GAMMA
#define POST_ENABLE_GAMMA 1
#endif
#ifndef POST_GI_MODE
#define POST_GI_MODE 3
#endif
#ifndef POST_COMPACT_CAS
#define POST_COMPACT_CAS 0
#endif
#ifndef POST_GRADE_VIB_ONLY
#define POST_GRADE_VIB_ONLY 0
#endif

// Fused SMAA 1x neighborhood blend + 3D remaster post pass for deko3d
// (CAS + casfar on non-SMAA-blended pixels, filmic Grade, Bloom + Fake GI,
// half-res Bilateral Depth AO + Shine, and Lightroom).
//
// Replaces the standalone SMAA Pass 3 (scanout_smaa_blend_fsh.glsl) + separate
// post pass (scanout_post_fsh.glsl) whenever SMAA 1x and 3D post effects both
// run on a 1x target: reads pre-AA 1x color (binding 0), bloom (binding 1),
// depth (binding 2), half-res AO (binding 3), and SMAA Pass 2 weights
// (binding 4, RGBA8_Unorm) in ONE full-screen pass, eliminating 1 full-screen
// RGBA8 write, 1 full-screen RGBA8 read, 1 DkBarrier_Full, and 1 target swap.
//
// Reuses PicaScanoutPostParams verbatim:
//   pica_post10.zw = max valid pixel coordinate (contentW - 1, contentH - 1)
//
// uam safety invariants:
// - Zero early return statements inside main() (single pica_color write + single EXIT).
// - No TLD4S / textureGather, 0 B scratch, <= 12,288 B DKSH / Maxwell code size.
layout(binding = 0) uniform sampler2D pica_scanout;
layout(binding = 1) uniform sampler2D pica_bloom;
#if POST_ENABLE_AO || POST_ENABLE_FAR_CAS
layout(binding = 2) uniform sampler2D pica_depth;
#endif
#if POST_ENABLE_AO
layout(binding = 3) uniform sampler2D pica_ao;
#endif
layout(binding = 4) uniform sampler2D pica_smaa_weights;
layout(binding = 5) uniform sampler2D pica_smaa_edges;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params; // x: flip (0/1), y: 1=in-target identity UV, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
    vec4 pica_post0;  // x: fxaa (unused), y: sharpen strength [0,1], z: sharpen max change, w: grade (0/1)
    vec4 pica_post1;  // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_post2;  // x: mid-tone lift k, y: bloom mix (0 = off), z: lightroom (0/1), w: AO distance fade
    vec4 pica_lr_hue[2];
    vec4 pica_lr_sat[2];
    vec4 pica_post3;  // x: fake GI strength (0 = off), y: GI saturation [0,1], z: GI black-fade, w: debug view (0 off, 1 AO, 2 depth)
    vec4 pica_post4;  // x: AO strength (0 = off), y: bilateral 1/tolRel, z: max relative depth gap, w: AO light reduce
    vec4 pica_post5;  // xy: half-res AO content scale (0.5*contentW, 0.5*contentH), z: far depth pivot, w: depth sign
    vec4 pica_post6;  // xy: unused here, zw: (1/aoAllocW, 1/aoAllocH)
    vec4 pica_post7;  // xy: active bloom sub-rect UV scale, zw: active bloom max UV (min = xy - zw)
    vec4 pica_post8;  // x: precomputed CAS peak, y: 1/max(GiBlackFade,1/256), z: AO far invSpan, w: AO farLo
    vec4 pica_post9;  // x: Glamayre GI contrast/multiplicative mode, y: AO convex shine, z: CAS far depth atten, w: CAS far depth ref
    vec4 pica_post10; // xy: unused here, zw: max valid pixel coord (contentW - 1, contentH - 1)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

vec3 CasRgbSum(vec3 c, vec3 cSum, vec3 mn, vec3 mx) {
    vec3 span = mx - mn;
    vec3 res = vec3(0.0);
    if (max(span.r, max(span.g, span.b)) > 0.0) {
        vec3 amp = sqrt(clamp(min(mn, vec3(1.0) - mx) / max(mx, vec3(1.0 / 256.0)), vec3(0.0), vec3(1.0)));
        vec3 wt = amp * pica_post8.x;
        vec3 delta = ((cSum - 4.0 * c) * wt) / (vec3(1.0) + 4.0 * wt);
        res = clamp(delta, vec3(-pica_post0.z), vec3(pica_post0.z));
    }
    return res;
}

float Luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

vec3 Grade(vec3 c) {
#if POST_GRADE_VIB_ONLY
    c = clamp(c, 0.0, 1.0);
    float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    float luma = Luma(c);
    return clamp(c + (c - vec3(luma)) * (pica_post1.w * (1.0 - sat)), 0.0, 1.0);
#else
    c = clamp(c * pica_post1.x, 0.0, 1.0);
#if POST_ENABLE_GAMMA
    if (pica_post1.y != 1.0) {
        c = pow(c, vec3(pica_post1.y));
    }
#endif
    if (pica_post1.z != 0.0) {
        vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_post1.z;
        c = (c + diff) / (vec3(1.0) + diff);
    }
    if (pica_post1.w != 0.0) {
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float luma = Luma(c);
        c = clamp(c + (c - vec3(luma)) * (pica_post1.w * (1.0 - sat)), 0.0, 1.0);
    }
    float k = pica_post2.x;
    if (k != 1.0) {
        c = (c * k) / (vec3(1.0) + (k - 1.0) * c);
    }
    return c;
#endif
}

#if POST_ENABLE_LIGHTROOM
vec3 HueUnitOffset(float h) {
    float h6 = h * 6.0;
    return clamp(vec3(abs(h6 - 3.0) - 1.0, 2.0 - abs(h6 - 2.0), 2.0 - abs(h6 - 4.0)), 0.0, 1.0) - 0.5;
}

vec3 Lightroom(vec3 c) {
    vec4 p = (c.g < c.b) ? vec4(c.bg, -1.0, 2.0 / 3.0) : vec4(c.gb, 0.0, -1.0 / 3.0);
    vec4 q = (c.r < p.x) ? vec4(p.xyw, c.r) : vec4(c.r, p.yzx);
    float chroma = q.x - min(q.w, q.y);
    if (chroma <= 1.0e-4) {
        return c;
    }
    float h = abs((q.w - q.y) / (6.0 * chroma + 1e-6) + q.z);
    float l = q.x - chroma * 0.5;
    float cRange = 1.0 - abs(l * 2.0 - 1.0);
    float x = (h < 2.0 / 12.0) ? (h * 12.0) : (h * 6.0 + 1.0);
    float seg = min(floor(x), 6.0);
    float t = clamp(x - seg, 0.0, 1.0);

    bool hiA = seg >= 4.0;
    float fa = hiA ? (seg - 4.0) : seg;
    vec4 laneA = clamp(vec4(1.0) - abs(vec4(fa) - vec4(0.0, 1.0, 2.0, 3.0)), 0.0, 1.0);
    float ha = dot(hiA ? pica_lr_hue[1] : pica_lr_hue[0], laneA);
    float sa = dot(hiA ? pica_lr_sat[1] : pica_lr_sat[0], laneA);
    vec3 ca = HueUnitOffset(ha) * min(chroma * sa, cRange);

    vec4 laneB = laneA.wxyz;
    bool hiB = seg >= 3.0;
    float hb = dot(hiB ? pica_lr_hue[1] : pica_lr_hue[0], laneB);
    float sb = dot(hiB ? pica_lr_sat[1] : pica_lr_sat[0], laneB);
    vec3 cb = HueUnitOffset(hb) * min(chroma * sb, cRange);

    return mix(ca, cb, t) + l;
}
#endif

#if POST_ENABLE_AO
vec2 BilateralAo(float d0, vec2 bUv) {
    float signedE0 = (d0 - pica_post5.z) * pica_post5.w;
    float e0 = abs(signedE0);
    if (pica_post8.z > 0.0 && e0 <= pica_post8.w) {
        return vec2(0.0);
    }
    vec2 halfContent = pica_post5.xy;
    vec2 maxIdx = max(vec2(0.0), floor(halfContent + 0.5) - 2.0);
    vec2 tc = bUv * halfContent - 0.25;
    vec2 i0 = clamp(floor(tc), vec2(0.0), maxIdx);
    vec2 f = clamp(tc - i0, vec2(0.0), vec2(1.0));

    vec2 uv00 = (i0 + vec2(0.5, 0.5)) * pica_post6.zw;
    vec2 uv11 = uv00 + pica_post6.zw;
    vec3 t01 = texture(pica_ao, vec2(uv00.x, uv11.y)).rgb;
    vec3 t11 = texture(pica_ao, uv11).rgb;
    vec3 t10 = texture(pica_ao, vec2(uv11.x, uv00.y)).rgb;
    vec3 t00 = texture(pica_ao, uv00).rgb;
    vec4 occs = vec4(t01.r, t11.r, t10.r, t00.r);
    vec4 es = vec4(t01.g, t11.g, t10.g, t00.g);
    vec4 cvxs = vec4(t01.b, t11.b, t10.b, t00.b);

    vec2 f1 = vec2(1.0) - f;
    vec4 spatialW = vec4(f1.x * f.y, f.x * f.y, f.x * f1.y, f1.x * f1.y);
    float invTol = pica_post4.y / max(e0, 1.0e-6);
    vec4 diff = abs(es - vec4(signedE0));
    vec4 u = clamp(vec4(1.0) - diff * invTol, vec4(0.0), vec4(1.0));
    vec4 w = spatialW * (u * u);
    float wSum = dot(w, vec4(1.0));
    if (wSum > 1.0e-4) {
        return vec2(dot(occs, w), dot(cvxs, w)) / wSum;
    }
    float minDiff = min(min(diff.x, diff.y), min(diff.z, diff.w));
    if (minDiff * invTol >= 2.0) {
        return vec2(0.0);
    }
    vec4 best = vec4(equal(diff, vec4(minDiff)));
    float bestCount = max(dot(best, vec4(1.0)), 1.0);
    return vec2(dot(occs, best), dot(cvxs, best)) / bestCount;
}
#endif

void main() {
    ivec2 maxCoord = ivec2(pica_post10.zw);
    ivec2 p = min(ivec2(gl_FragCoord.xy), maxCoord);

    // Exact SMAA 1x Pass 3 directional neighborhood blend in place of center fetch.
    // Pass 2 writes non-zero weights at q only where Edges(q) != (0, 0), so one
    // bilinear tap at (p + 1) / alloc covers {p, p+(1,0), p+(0,1), p+(1,1)} and
    // skips all three weight fetches losslessly on ~80%+ non-edge pixels.
    float wTop = 0.0;
    float wLeft = 0.0;
    float wBot = 0.0;
    float wRight = 0.0;
    vec2 e2x2 = textureLod(pica_smaa_edges, (vec2(p) + vec2(1.0)) * pica_clamp.zw, 0.0).rg;
    if (e2x2.r + e2x2.g > 0.0) {
        vec4 wCur = texelFetch(pica_smaa_weights, p, 0);
        wTop = wCur.r;
        wLeft = wCur.b;
        wBot = (p.y < maxCoord.y) ? texelFetch(pica_smaa_weights, ivec2(p.x, min(p.y + 1, maxCoord.y)), 0).g : 0.0;
        wRight = (p.x < maxCoord.x) ? texelFetch(pica_smaa_weights, ivec2(min(p.x + 1, maxCoord.x), p.y), 0).a : 0.0;
    }

    float maxV = max(wTop, wBot);
    float maxH = max(wLeft, wRight);
    float maxW = max(maxV, maxH);

#if POST_ENABLE_AO || POST_ENABLE_FAR_CAS
    float centerDepth = -1.0;
#endif
    vec4 rgbaM;
    if (maxW < 1.0e-4) {
        rgbaM = texelFetch(pica_scanout, p, 0);
    } else if (maxH > 1.0e-4 && maxV > 1.0e-4) {
        vec2 baseUv = clamp((vec2(p) + vec2(0.5)) * pica_clamp.zw, pica_offset.zw, pica_clamp.xy);
#if POST_COMPACT_CAS
        vec4 cH = (wRight * texture(pica_scanout, clamp(baseUv + vec2(pica_clamp.z * wRight, 0.0), pica_offset.zw, pica_clamp.xy)) +
                   wLeft * texture(pica_scanout, clamp(baseUv - vec2(pica_clamp.z * wLeft, 0.0), pica_offset.zw, pica_clamp.xy))) /
                  max(wRight + wLeft, 1.0e-5);
        vec4 cV = (wBot * texture(pica_scanout, clamp(baseUv + vec2(0.0, pica_clamp.w * wBot), pica_offset.zw, pica_clamp.xy)) +
                   wTop * texture(pica_scanout, clamp(baseUv - vec2(0.0, pica_clamp.w * wTop), pica_offset.zw, pica_clamp.xy))) /
                  max(wBot + wTop, 1.0e-5);
        rgbaM = (maxH * cH + maxV * cV) / max(maxH + maxV, 1.0e-5);
#else
        vec4 cR = texture(pica_scanout, clamp(baseUv + vec2(pica_clamp.z * wRight, 0.0), pica_offset.zw, pica_clamp.xy));
        vec4 cL = texture(pica_scanout, clamp(baseUv - vec2(pica_clamp.z * wLeft, 0.0), pica_offset.zw, pica_clamp.xy));
        vec4 cH = (wRight * cR + wLeft * cL) / max(wRight + wLeft, 1.0e-5);
        vec4 cB = texture(pica_scanout, clamp(baseUv + vec2(0.0, pica_clamp.w * wBot), pica_offset.zw, pica_clamp.xy));
        vec4 cT = texture(pica_scanout, clamp(baseUv - vec2(0.0, pica_clamp.w * wTop), pica_offset.zw, pica_clamp.xy));
        vec4 cV = (wBot * cB + wTop * cT) / max(wBot + wTop, 1.0e-5);
        rgbaM = (maxH * cH + maxV * cV) / max(maxH + maxV, 1.0e-5);
#endif
    } else {
        vec2 baseUv = clamp((vec2(p) + vec2(0.5)) * pica_clamp.zw, pica_offset.zw, pica_clamp.xy);
        bool horiz = maxH > maxV;
        float wNeg = horiz ? wLeft : wTop;
        float wPos = horiz ? wRight : wBot;
        vec2 stepUv = horiz ? vec2(pica_clamp.z, 0.0) : vec2(0.0, pica_clamp.w);
        vec4 cPos = texture(pica_scanout, clamp(baseUv + stepUv * wPos, pica_offset.zw, pica_clamp.xy));
        vec4 cNeg = texture(pica_scanout, clamp(baseUv - stepUv * wNeg, pica_offset.zw, pica_clamp.xy));
        rgbaM = (wPos * cPos + wNeg * cNeg) / max(wPos + wNeg, 1.0e-5);
    }

    // Smoothly attenuate CAS across weak SMAA edges (maxW in [0, 0.125)) instead
    // of a hard binary cutoff at maxW == 0, preventing 1px foliage/grass detail
    // from popping between 0% and 100% CAS frame-to-frame while keeping
    // antialiased silhouettes (maxW >= 0.125) free of re-sharpening.
    if (maxW < 0.125 && pica_clamp.z > 0.0 && pica_clamp.w > 0.0 && pica_post0.y > 0.0) {
        vec3 color0 = rgbaM.rgb;
#if POST_COMPACT_CAS
        vec3 cN = texelFetch(pica_scanout, ivec2(p.x, max(p.y - 1, 0)), 0).rgb;
        vec3 cS = texelFetch(pica_scanout, ivec2(p.x, min(p.y + 1, maxCoord.y)), 0).rgb;
        vec3 cW = texelFetch(pica_scanout, ivec2(max(p.x - 1, 0), p.y), 0).rgb;
        vec3 cE = texelFetch(pica_scanout, ivec2(min(p.x + 1, maxCoord.x), p.y), 0).rgb;
        vec3 rgbMin = min(min(min(min(color0, cN), cS), cW), cE);
        vec3 rgbMax = max(max(max(max(color0, cN), cS), cW), cE);
        vec3 cSum = ((cN + cS) + cW) + cE;
#else
        ivec2 casMax = ivec2(pica_post10.zw);
        vec3 cN = texelFetch(pica_scanout, clamp(p + ivec2(0, -1), ivec2(0), casMax), 0).rgb;
        vec3 rgbMin = min(color0, cN);
        vec3 rgbMax = max(color0, cN);
        vec3 cSum = cN;
        vec3 cS = texelFetch(pica_scanout, clamp(p + ivec2(0, 1), ivec2(0), casMax), 0).rgb;
        rgbMin = min(rgbMin, cS);
        rgbMax = max(rgbMax, cS);
        cSum += cS;
        vec3 cW = texelFetch(pica_scanout, clamp(p + ivec2(-1, 0), ivec2(0), casMax), 0).rgb;
        rgbMin = min(rgbMin, cW);
        rgbMax = max(rgbMax, cW);
        cSum += cW;
        vec3 cE = texelFetch(pica_scanout, clamp(p + ivec2(1, 0), ivec2(0), casMax), 0).rgb;
        rgbMin = min(rgbMin, cE);
        rgbMax = max(rgbMax, cE);
        cSum += cE;
#endif
        vec3 casDelta = CasRgbSum(color0, cSum, rgbMin, rgbMax);
        float casLumaRange = Luma(rgbMax) - Luma(rgbMin);
        float casEdgeDamp = 1.0 - smoothstep(0.35, 0.70, casLumaRange);
        float casSmaaDamp = 1.0 - smoothstep(0.0, 0.125, maxW);
        casDelta *= casEdgeDamp * casSmaaDamp;
#if POST_ENABLE_FAR_CAS
        if (pica_post9.z > 0.0) {
            centerDepth = texelFetch(pica_depth, p, 0).r;
            float centerE0 = abs((centerDepth - pica_post5.z) * pica_post5.w);
            float nt = clamp(centerE0 / max(pica_post9.w, 1.0e-6) - 0.2, 0.0, 1.0);
            float nearW = nt * nt * (3.0 - 2.0 * nt);
            casDelta *= (1.0 - pica_post9.z * (1.0 - nearW));
        }
#endif
        rgbaM.rgb = color0 + casDelta;
    }

    vec3 color = rgbaM.rgb;

#if POST_GI_MODE == 1 || POST_GI_MODE == 2
    vec2 bUv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
    if (pica_params.x != 0.0) bUv.y = 1.0 - bUv.y;
    vec2 bloomMin = pica_post7.xy - pica_post7.zw;
    vec2 bloomUv = clamp(bUv * pica_post7.xy, bloomMin, pica_post7.zw);
    vec4 bloom = texture(pica_bloom, bloomUv);
#endif

#if POST_GRADE_VIB_ONLY
    color = Grade(color);
#else
    if (pica_post0.w != 0.0) {
        color = Grade(color);
    }
#endif

#if POST_ENABLE_AO && POST_ENABLE_DEBUG
    bool debugOverride = false;
    vec3 debugRgb = vec3(0.0);
#endif
#if POST_GI_MODE == 3
    bool wantGi = pica_post3.x > 0.0 || pica_post9.x > 0.0;
#endif
#if POST_ENABLE_AO
    bool wantAoPass = pica_post4.x > 0.0 || pica_post9.y > 0.0;
#endif
#if POST_GI_MODE == 1 || POST_GI_MODE == 2
    {
        color = clamp(color, 0.0, 1.0);
        float luma = Luma(color);
        float localLuma = clamp(bloom.a, 0.0, 1.0);
        float ft = clamp(luma * pica_post8.y, 0.0, 1.0);
        float fade = ft * ft * (3.0 - 2.0 * ft);
        float invLuma = 1.0 - luma;
        float baseFill = pica_post3.x * localLuma * invLuma * fade;
#if POST_GI_MODE == 2
        float bloomMax = max(bloom.r, max(bloom.g, bloom.b));
        float contrastGain = clamp(1.0 + pica_post9.x * (luma - localLuma) * 2.0, 0.5, 1.5);
        bool hasHue = bloomMax > 1.0 / 256.0;
        float bounceSat = hasHue ? (baseFill * pica_post3.y / bloomMax) : 0.0;
        float bounceBase = contrastGain + baseFill * (hasHue ? (1.0 - pica_post3.y) : 1.0);
        color = clamp(color * (vec3(bounceBase) + bloom.rgb * bounceSat), 0.0, 1.0);
#else
        float fill = baseFill * invLuma;
        float peak = max(color.r, max(color.g, color.b));
        float giSat = pica_post3.y;
        float fillHue = (fill * giSat) / max(peak, 1.0 / 256.0);
        color = color * (1.0 + fillHue) + vec3(fill * (1.0 - giSat));
#endif
#if POST_ENABLE_AO
        if (wantAoPass) {
            float d0 = (centerDepth >= 0.0) ? centerDepth : texelFetch(pica_depth, p, 0).r;
#if POST_ENABLE_DEBUG
            if (pica_post3.w == 2.0) {
                debugOverride = true;
                debugRgb = vec3(d0, fract(d0 * 32.0), clamp(abs(d0 - pica_post5.z) * 16.0, 0.0, 1.0));
            } else
#endif
            {
                vec2 aoVal = BilateralAo(d0, bUv);
#if POST_ENABLE_DEBUG
                if (pica_post3.w == 1.0) {
                    debugOverride = true;
                    debugRgb = vec3(1.0 - aoVal.x);
                } else
#endif
                {
                    color = clamp(color, 0.0, 1.0);
                    float aoLuma = Luma(color);
                    if (pica_post4.x > 0.0 && aoVal.x > 0.0) {
                        float ao = pica_post4.x * aoVal.x * (1.0 - pica_post4.w * aoLuma);
                        color *= 1.0 - clamp(ao, 0.0, 1.0);
                    }
                    if (pica_post9.y > 0.0 && aoVal.y > 0.0) {
                        float lumaGuard = clamp(aoLuma * 4.0, 0.0, 1.0) * (1.0 - 0.5 * aoLuma);
                        color = clamp(color * (1.0 + pica_post9.y * aoVal.y * lumaGuard), 0.0, 1.0);
                    }
                }
            }
        }
#endif
#if POST_ENABLE_AO && POST_ENABLE_DEBUG
        if (!debugOverride && pica_post2.y > 0.0) {
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
#else
        if (pica_post2.y > 0.0) {
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
#endif
    }
#elif POST_GI_MODE == 0
#if POST_ENABLE_AO
    if (pica_post2.y > 0.0 || wantAoPass) {
        vec2 bUv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
        if (pica_params.x != 0.0) bUv.y = 1.0 - bUv.y;
        vec4 bloom = vec4(0.0);
        if (pica_post2.y > 0.0) {
            vec2 bloomMin = pica_post7.xy - pica_post7.zw;
            vec2 bloomUv = clamp(bUv * pica_post7.xy, bloomMin, pica_post7.zw);
            bloom = texture(pica_bloom, bloomUv);
        }
        if (wantAoPass) {
            float d0 = (centerDepth >= 0.0) ? centerDepth : texelFetch(pica_depth, p, 0).r;
#if POST_ENABLE_DEBUG
            if (pica_post3.w == 2.0) {
                debugOverride = true;
                debugRgb = vec3(d0, fract(d0 * 32.0), clamp(abs(d0 - pica_post5.z) * 16.0, 0.0, 1.0));
            } else
#endif
            {
                vec2 aoVal = BilateralAo(d0, bUv);
#if POST_ENABLE_DEBUG
                if (pica_post3.w == 1.0) {
                    debugOverride = true;
                    debugRgb = vec3(1.0 - aoVal.x);
                } else
#endif
                {
                    color = clamp(color, 0.0, 1.0);
                    float aoLuma = Luma(color);
                    if (pica_post4.x > 0.0 && aoVal.x > 0.0) {
                        float ao = pica_post4.x * aoVal.x * (1.0 - pica_post4.w * aoLuma);
                        color *= 1.0 - clamp(ao, 0.0, 1.0);
                    }
                    if (pica_post9.y > 0.0 && aoVal.y > 0.0) {
                        float lumaGuard = clamp(aoLuma * 4.0, 0.0, 1.0) * (1.0 - 0.5 * aoLuma);
                        color = clamp(color * (1.0 + pica_post9.y * aoVal.y * lumaGuard), 0.0, 1.0);
                    }
                }
            }
        }
#if POST_ENABLE_DEBUG
        if (!debugOverride && pica_post2.y > 0.0) {
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
#else
        if (pica_post2.y > 0.0) {
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
#endif
    }
#else
    if (pica_post2.y > 0.0) {
        vec2 bUv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
        if (pica_params.x != 0.0) bUv.y = 1.0 - bUv.y;
        vec2 bloomMin = pica_post7.xy - pica_post7.zw;
        vec2 bloomUv = clamp(bUv * pica_post7.xy, bloomMin, pica_post7.zw);
        vec4 bloom = texture(pica_bloom, bloomUv);
        color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
    }
#endif
#else
#if POST_ENABLE_AO
    if (pica_post2.y > 0.0 || wantGi || wantAoPass) {
#else
    if (pica_post2.y > 0.0 || wantGi) {
#endif
        vec2 bUv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
        if (pica_params.x != 0.0) bUv.y = 1.0 - bUv.y;
        vec4 bloom = vec4(0.0);
        if (pica_post2.y > 0.0 || wantGi) {
            vec2 bloomMin = pica_post7.xy - pica_post7.zw;
            vec2 bloomUv = clamp(bUv * pica_post7.xy, bloomMin, pica_post7.zw);
            bloom = texture(pica_bloom, bloomUv);
        }
        if (wantGi) {
            color = clamp(color, 0.0, 1.0);
            float luma = Luma(color);
            float localLuma = clamp(bloom.a, 0.0, 1.0);
            float ft = clamp(luma * pica_post8.y, 0.0, 1.0);
            float fade = ft * ft * (3.0 - 2.0 * ft);
            float invLuma = 1.0 - luma;
            float baseFill = pica_post3.x * localLuma * invLuma * fade;
            if (pica_post9.x > 0.0) {
                float bloomMax = max(bloom.r, max(bloom.g, bloom.b));
                float contrastGain = clamp(1.0 + pica_post9.x * (luma - localLuma) * 2.0, 0.5, 1.5);
                bool hasHue = bloomMax > 1.0 / 256.0;
                float bounceSat = hasHue ? (baseFill * pica_post3.y / bloomMax) : 0.0;
                float bounceBase = contrastGain + baseFill * (hasHue ? (1.0 - pica_post3.y) : 1.0);
                color = clamp(color * (vec3(bounceBase) + bloom.rgb * bounceSat), 0.0, 1.0);
            } else {
                float fill = baseFill * invLuma;
                float peak = max(color.r, max(color.g, color.b));
                float giSat = pica_post3.y;
                float fillHue = (fill * giSat) / max(peak, 1.0 / 256.0);
                color = color * (1.0 + fillHue) + vec3(fill * (1.0 - giSat));
            }
        }
#if POST_ENABLE_AO
        if (wantAoPass) {
            float d0 = (centerDepth >= 0.0) ? centerDepth : texelFetch(pica_depth, p, 0).r;
#if POST_ENABLE_DEBUG
            if (pica_post3.w == 2.0) {
                debugOverride = true;
                debugRgb = vec3(d0, fract(d0 * 32.0), clamp(abs(d0 - pica_post5.z) * 16.0, 0.0, 1.0));
            } else
#endif
            {
                vec2 aoVal = BilateralAo(d0, bUv);
#if POST_ENABLE_DEBUG
                if (pica_post3.w == 1.0) {
                    debugOverride = true;
                    debugRgb = vec3(1.0 - aoVal.x);
                } else
#endif
                {
                    color = clamp(color, 0.0, 1.0);
                    float aoLuma = Luma(color);
                    if (pica_post4.x > 0.0 && aoVal.x > 0.0) {
                        float ao = pica_post4.x * aoVal.x * (1.0 - pica_post4.w * aoLuma);
                        color *= 1.0 - clamp(ao, 0.0, 1.0);
                    }
                    if (pica_post9.y > 0.0 && aoVal.y > 0.0) {
                        float lumaGuard = clamp(aoLuma * 4.0, 0.0, 1.0) * (1.0 - 0.5 * aoLuma);
                        color = clamp(color * (1.0 + pica_post9.y * aoVal.y * lumaGuard), 0.0, 1.0);
                    }
                }
            }
        }
#endif
#if POST_ENABLE_AO && POST_ENABLE_DEBUG
        if (!debugOverride && pica_post2.y > 0.0) {
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
#else
        if (pica_post2.y > 0.0) {
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
#endif
    }
#endif

#if POST_ENABLE_LIGHTROOM
#if POST_ENABLE_AO && POST_ENABLE_DEBUG
    if (!debugOverride && pica_post2.z != 0.0) {
        color = Lightroom(clamp(color, 0.0, 1.0));
    }
#else
    if (pica_post2.z != 0.0) {
        color = Lightroom(clamp(color, 0.0, 1.0));
    }
#endif
#endif

#if POST_ENABLE_AO && POST_ENABLE_DEBUG
    pica_color = vec4(debugOverride ? debugRgb : color, rgbaM.a);
#else
    pica_color = vec4(color, rgbaM.a);
#endif
}
