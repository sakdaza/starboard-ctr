#version 460
// 3D-only "remaster" post pass for deko3d (config/post_grade). One full-screen
// pass that runs where the FXAA pass runs (before the first 2D UI draw, or at
// scanout when the frame has no UI), so the HUD and text are never touched:
//   1. optional FXAA 3.11 edge smoothing (same as scanout_fxaa_fsh.glsl),
//   2. contrast-adaptive sharpening (AMD CAS cross pattern) on non-edge
//      pixels, with the per-channel change limited like Glamarye's
//      max_sharp_diff so 4K pack textures gain detail without halos,
//   3. a filmic tone-map grade (exposure, gamma, saturation) plus a
//      vibrance term and a mid-tone lift that keeps 0 and 1 fixed (stands in
//      for the brightening of bloom / Fake GI stages without clipping
//      highlights),
//   4. a depth-free fake GI shadow fill (stands in for Glamarye's Fake GI of
//      the same preset): the bloom image's alpha is the blurred local luma
//      of the graded scene, and dark pixels next to lit areas get
//      strength * local * (1 - luma)^2 of fill in a mix of neutral grey and
//      their own hue; the fill fades out under the black-fade luma so blacks
//      stay black (no extra texture fetch: the bloom tap is shared),
//   5. the PD80_02_Bloom.fx composite: screen blend of the small blurred
//      bloom image (scanout_bloom_{down,blur}_fsh.glsl) mixed by BloomMix,
//   6. the qUINT_lightroom.fx palette of the same preset (per-hue-band hue
//      targets and saturation scales, evaluated on the two bands a hue sits
//      between, which is exactly what its 7-band weighted sum reduces to).
//   7. (in the 3D target only, pica_post4.x > 0) a depth crease AO standing
//      in for Glamarye's depth AO: the scene depth (still intact before the
//      first HUD draw) at binding 2, four opposite tap pairs; a pair darkens
//      the centre by how far the centre lies behind the pair's mean, in the
//      buffer's own z/w (affine across a plane: flat surfaces give 0) over
//      the distance to the far pivot; pairs that straddle a large depth gap
//      are dropped so silhouettes get no halo. Applied after the GI fill and
//      before the bloom, like the preset's order (Glamarye, then PD80).
//      Must match PicaAoPairOcclusion in gfx_deko3d_pica_pipeline.h.
//      Tegra X1 variants (pica_post6): x = 1 takes the two diagonal pairs at
//      the full axis step (5 depth fetches instead of 9, -44.4% depth fetches,
//      PicaAoDiagonalCreaseOcclusion); y > 0 drops a pair by its one-sided step
//      (eliminates the silhouette halo round foreground blocks).
// Neighbour taps clamp to [minUv, maxUv] so padded or dynamic-resolution
// targets never bleed outside valid pixels.
layout(binding = 0) uniform sampler2D pica_scanout;
layout(binding = 1) uniform sampler2D pica_bloom;
layout(binding = 2) uniform sampler2D pica_depth;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params; // x: flip (0/1), y: 0=transpose scanout, 1=in-target identity UV, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
    vec4 pica_post0;  // x: fxaa (0/1), y: sharpen strength [0,1], z: sharpen max change, w: grade (0/1)
    vec4 pica_post1;  // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_post2;  // x: mid-tone lift k (c * k / (1 + (k - 1) * c)), 1 = off, y: bloom mix (0 = off), z: lightroom (0/1), w: AO distance fade (0 = off)
    vec4 pica_lr_hue[2]; // target hue of the bands red, orange, yellow, green, aqua, blue, magenta
    vec4 pica_lr_sat[2]; // saturation scale (1 + LIGHTROOM_*_SATURATION) of the same bands
    vec4 pica_post3;  // x: fake GI strength (0 = off), y: GI saturation [0,1], z: GI black-fade luma, w: debug view (0 off, 1 AO, 2 depth)
    vec4 pica_post4;  // x: AO strength (0 = off), y: crease gain, z: max relative depth gap, w: AO reduction at luma 1
    vec4 pica_post5;  // xy: AO tap radius in uv, z: far depth pivot, w: depth sign (+1: larger is farther)
    vec4 pica_post6;  // x: AO pairs (0: four, 1: two diagonal), y: AO one-sided step limit (0 = off), zw: reserved
    vec4 pica_post7;  // xy: active bloom sub-rect UV scale, zw: active bloom max UV (min = xy - zw)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

float Luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

vec4 SampleClamped(vec2 uv) {
    return texture(pica_scanout, clamp(uv, pica_offset.zw, pica_clamp.xy));
}

// The stages whose uniform makes them the identity (gamma 1, saturation 0,
// lift 1: config/post_tune look=neutral) are skipped on a uniform branch:
// no warp divergence, and the three pow() (6 MUFU) and the divides go away.
vec3 Grade(vec3 c) {
    c = clamp(c * pica_post1.x, 0.0, 1.0);
    if (pica_post1.y != 1.0) {
        c = pow(c, vec3(pica_post1.y));
    }
    if (pica_post1.z != 0.0) {
        // Tonemap.fx saturation: (c + d * s) / (1 + d * s), d = c - mean(c).
        vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_post1.z;
        c = (c + diff) / (vec3(1.0) + diff);
    }
    // Vibrance: lift the saturation of muted colours more than vivid ones.
    if (pica_post1.w != 0.0) {
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float luma = Luma(c);
        c = clamp(mix(vec3(luma), c, 1.0 + pica_post1.w * (1.0 - sat)), 0.0, 1.0);
    }
    float k = pica_post2.x;
    if (k != 1.0) {
        c = c * k / (vec3(1.0) + (k - 1.0) * c);
    }
    return c;
}

// No dynamic vec4 component indexing: uam drops the component of v[i][j]
// on uniform arrays (every band read .x), so select with a lane mask.
float Pick(vec4 lo, vec4 hi, int i) {
    vec4 v = (i < 4) ? lo : hi;
    vec4 lane = vec4(equal(ivec4(i & 3), ivec4(0, 1, 2, 3)));
    return dot(v, lane);
}

float BandHue(int i) {
    return Pick(pica_lr_hue[0], pica_lr_hue[1], i);
}

float BandSat(int i) {
    return Pick(pica_lr_sat[0], pica_lr_sat[1], i);
}

vec3 HslToRgbRange(float h, float s, float l, float cRange) {
    vec3 rgb = clamp(vec3(abs(h * 6.0 - 3.0) - 1.0, 2.0 - abs(h * 6.0 - 2.0), 2.0 - abs(h * 6.0 - 4.0)), 0.0, 1.0);
    return (rgb - 0.5) * (cRange * s) + l;
}

vec3 Lightroom(vec3 c) {
    // RGB -> HSL (branch-free HCV form used by the PD80/qUINT shaders).
    vec4 p = (c.g < c.b) ? vec4(c.bg, -1.0, 2.0 / 3.0) : vec4(c.gb, 0.0, -1.0 / 3.0);
    vec4 q = (c.r < p.x) ? vec4(p.xyw, c.r) : vec4(c.r, p.yzx);
    float chroma = q.x - min(q.w, q.y);
    // Neutral / black / white pixels have zero saturation so hue shifts are identity.
    if (chroma <= 1.0e-4) {
        return c;
    }
    float h = abs((q.w - q.y) / (6.0 * chroma + 1e-6) + q.z);
    float l = q.x - chroma * 0.5;
    float cRange = 1.0 - abs(l * 2.0 - 1.0);
    float s = chroma / (cRange + 1e-6);
    // Band centres 0, 1/12, 2/12, 4/12, 6/12, 8/12, 10/12 (then red again).
    float seg;
    float t;
    if (h < 2.0 / 12.0) {
        float x = h * 12.0;
        seg = floor(x);
        t = x - seg;
    } else {
        float x = (h - 2.0 / 12.0) * 6.0;
        seg = min(2.0 + floor(x), 6.0);
        t = x - (seg - 2.0);
    }
    int a = int(seg);
    int b = (a == 6) ? 0 : a + 1;
    vec3 ca = HslToRgbRange(BandHue(a), clamp(s * BandSat(a), 0.0, 1.0), l, cRange);
    vec3 cb = HslToRgbRange(BandHue(b), clamp(s * BandSat(b), 0.0, 1.0), l, cRange);
    return mix(ca, cb, clamp(t, 0.0, 1.0));
}

float DepthAt(vec2 uv) {
    return texture(pica_depth, clamp(uv, pica_offset.zw, pica_clamp.xy)).r;
}

float AoPair(float d0, float depthScale, float halfGap, float invHalfGap, float halfAsym, float invHalfAsym,
             vec2 uv, vec2 off) {
    float ra = (DepthAt(uv + off) - d0) * depthScale;
    float rb = (DepthAt(uv - off) - d0) * depthScale;
    float crease = -(ra + rb) * 0.5;
    float gap = max(abs(ra), abs(rb));
    float gt = clamp((gap - halfGap) * invHalfGap, 0.0, 1.0);
    float range = 1.0 - gt * gt * (3.0 - 2.0 * gt);
    // Uniform branch: no divergence, nothing when aoasym is off.
    if (pica_post6.y > 0.0) {
        float hi = max(-ra, -rb);
        float lo = min(-ra, -rb);
        float stepRel = hi - max(lo, 0.0);
        float ut = clamp((stepRel - halfAsym) * invHalfAsym, 0.0, 1.0);
        range *= 1.0 - ut * ut * (3.0 - 2.0 * ut);
    }
    return clamp(crease * pica_post4.y, 0.0, 1.0) * range;
}

// Occlusion [0, 1] before the strength.
float CreaseAo(vec2 uv) {
    float d0 = DepthAt(uv);
    float e0 = abs(d0 - pica_post5.z);
    // Distance fade (PicaAoFarWeight): the sky dome and the far town get none.
    // Where it is 0 the result is 0 whatever the taps say, so the depth
    // fetches and their ALU are skipped there (most of a sky picture).
    float farW = pica_post2.w > 0.0 ? smoothstep(pica_post2.w * 0.4, pica_post2.w, e0) : 1.0;
    if (farW <= 0.0) {
        return 0.0;
    }
    float depthScale = pica_post5.w / max(e0, 1.0e-6);
    float halfGap = pica_post4.z * 0.5;
    float invHalfGap = 1.0 / max(halfGap, 1.0e-6);
    float halfAsym = pica_post6.y * 0.5;
    float invHalfAsym = 1.0 / max(halfAsym, 1.0e-6);
    vec2 r = pica_post5.xy;
    if (pica_post6.x != 0.0) {
        // Two diagonal pairs at the full axis step (kPicaAoTwoPairWeight).
        float sum2 = AoPair(d0, depthScale, halfGap, invHalfGap, halfAsym, invHalfAsym, uv, r) +
                     AoPair(d0, depthScale, halfGap, invHalfGap, halfAsym, invHalfAsym, uv, vec2(r.x, -r.y));
        return clamp(sum2 * 0.40236893, 0.0, 1.0) * farW;
    }
    vec2 d = r * 0.70710678;
    float sum = AoPair(d0, depthScale, halfGap, invHalfGap, halfAsym, invHalfAsym, uv, vec2(r.x, 0.0)) +
                AoPair(d0, depthScale, halfGap, invHalfGap, halfAsym, invHalfAsym, uv, vec2(0.0, r.y)) +
                AoPair(d0, depthScale, halfGap, invHalfGap, halfAsym, invHalfAsym, uv, d) +
                AoPair(d0, depthScale, halfGap, invHalfGap, halfAsym, invHalfAsym, uv, vec2(d.x, -d.y));
    return clamp(sum * (1.0 / 3.0), 0.0, 1.0) * farW;
}

void main() {
    vec2 uv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 baseUv = clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy);
    vec2 rcp = pica_clamp.zw;

    // baseUv is already inside [minUv, maxUv]: no second clamp.
    vec4 rgbaM = texture(pica_scanout, baseUv);
    vec3 color = rgbaM.rgb;
    // Skip all 4 cardinal fetches when both FXAA and CAS sharpening are off.
    // When FXAA is off and CAS is on, skip the 5 luma/min/max ops too.
    if (rcp.x > 0.0 && rcp.y > 0.0 && (pica_post0.x != 0.0 || pica_post0.y > 0.0)) {
        vec3 cN = SampleClamped(baseUv + vec2(0.0, -rcp.y)).rgb;
        vec3 cS = SampleClamped(baseUv + vec2(0.0,  rcp.y)).rgb;
        vec3 cW = SampleClamped(baseUv + vec2(-rcp.x, 0.0)).rgb;
        vec3 cE = SampleClamped(baseUv + vec2( rcp.x, 0.0)).rgb;
        bool edge = false;
        float lumaMin = 0.0;
        float lumaMax = 0.0;
        if (pica_post0.x != 0.0) {
            float lumaM = Luma(color);
            float lumaN = Luma(cN);
            float lumaS = Luma(cS);
            float lumaW = Luma(cW);
            float lumaE = Luma(cE);
            lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
            lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
            edge = (lumaMax - lumaMin) >= max(0.0625, lumaMax * 0.125);
        }
        if (edge) {
            float lumaNW = Luma(SampleClamped(baseUv + vec2(-rcp.x, -rcp.y)).rgb);
            float lumaNE = Luma(SampleClamped(baseUv + vec2( rcp.x, -rcp.y)).rgb);
            float lumaSW = Luma(SampleClamped(baseUv + vec2(-rcp.x,  rcp.y)).rgb);
            float lumaSE = Luma(SampleClamped(baseUv + vec2( rcp.x,  rcp.y)).rgb);
            vec2 dir;
            dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
            dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));
            float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * 0.125), 1.0 / 128.0);
            float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
            dir = clamp(dir * rcpDirMin, vec2(-6.0), vec2(6.0)) * rcp;
            vec3 rgbA = 0.5 * (
                SampleClamped(baseUv + dir * (1.0 / 3.0 - 0.5)).rgb +
                SampleClamped(baseUv + dir * (2.0 / 3.0 - 0.5)).rgb
            );
            vec3 rgbB = rgbA * 0.5 + 0.25 * (
                SampleClamped(baseUv + dir * -0.5).rgb +
                SampleClamped(baseUv + dir *  0.5).rgb
            );
            float lumaB = Luma(rgbB);
            float rangeMin = min(lumaMin, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
            float rangeMax = max(lumaMax, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
            color = (lumaB < rangeMin || lumaB > rangeMax) ? rgbA : rgbB;
        } else if (pica_post0.y > 0.0) {
            vec3 mn = min(color, min(min(cN, cS), min(cW, cE)));
            vec3 mx = max(color, max(max(cN, cS), max(cW, cE)));
            vec3 amp = sqrt(clamp(min(mn, vec3(1.0) - mx) / max(mx, vec3(1.0 / 256.0)), 0.0, 1.0));
            vec3 w = amp * (-1.0 / mix(8.0, 5.0, clamp(pica_post0.y, 0.0, 1.0)));
            vec3 sharp = (color + (cN + cS + cW + cE) * w) / (vec3(1.0) + 4.0 * w);
            color += clamp(sharp - color, -pica_post0.z, pica_post0.z);
        }
    }
    if (pica_post0.w != 0.0) {
        color = Grade(color);
    }
    if (pica_post2.y > 0.0 || pica_post3.x > 0.0 || pica_post4.x > 0.0) {
        vec4 bloom = vec4(0.0);
        if (pica_post2.y > 0.0 || pica_post3.x > 0.0) {
            vec2 normBloomUv = (baseUv - pica_offset.xy) / pica_params.zw;
            vec2 bloomMin = pica_post7.xy - pica_post7.zw;
            vec2 bloomUv = clamp(normBloomUv * pica_post7.xy, bloomMin, pica_post7.zw);
            bloom = texture(pica_bloom, bloomUv);
        }
        if (pica_post3.x > 0.0) {
            color = clamp(color, 0.0, 1.0);
            float luma = Luma(color);
            float shadow = (1.0 - luma) * (1.0 - luma);
            float fade = smoothstep(0.0, max(pica_post3.z, 1.0 / 256.0), luma);
            float fill = pica_post3.x * clamp(bloom.a, 0.0, 1.0) * shadow * fade;
            float peak = max(color.r, max(color.g, color.b));
            vec3 hue = color / max(peak, 1.0 / 256.0);
            color += fill * mix(vec3(1.0), hue, clamp(pica_post3.y, 0.0, 1.0));
        }
        if (pica_post4.x > 0.0) {
            float occ = CreaseAo(baseUv);
            if (pica_post3.w == 1.0) {
                pica_color = vec4(vec3(1.0 - occ), rgbaM.a);
                return;
            }
            if (pica_post3.w == 2.0) {
                float dv = DepthAt(baseUv);
                pica_color = vec4(dv, fract(dv * 32.0), clamp(abs(dv - pica_post5.z) * 16.0, 0.0, 1.0), rgbaM.a);
                return;
            }
            color = clamp(color, 0.0, 1.0);
            float ao = pica_post4.x * occ * (1.0 - pica_post4.w * Luma(color));
            color *= 1.0 - clamp(ao, 0.0, 1.0);
        }
        if (pica_post2.y > 0.0) {
            vec3 screened = vec3(1.0) - (vec3(1.0) - color) * (vec3(1.0) - bloom.rgb);
            color = mix(color, screened, pica_post2.y);
        }
    }
    if (pica_post2.z != 0.0) {
        color = Lightroom(clamp(color, 0.0, 1.0));
    }
    pica_color = vec4(color, rgbaM.a);
}
