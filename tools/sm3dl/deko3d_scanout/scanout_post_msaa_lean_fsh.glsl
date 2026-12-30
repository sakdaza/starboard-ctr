#version 460
// Lean 100%-SM-occupancy 2x MSAA resolve + CAS + Grade + Bloom/Fake GI post
// pass for deko3d (<= 28 GPRs, < 6 KB code, 0 B scratch). Used right after the
// 9-GPR resolve+grade fast path whenever AO / convex shine, EdgeAA, Lightroom,
// depth-attenuated CAS (casfar), and debug views are all disabled.
// Center pixel performs full 2x MSAA resolve (samples 0 + 1); the 4 cardinal
// CAS neighbors read sample 0 only (6 2DMS fetches/pixel instead of 10), as
// casEdgeDamp already attenuates CAS on high-contrast MSAA silhouettes.
//
// Reuses PicaScanoutPostParams verbatim:
//   pica_post10.zw = max valid pixel coordinate (contentW - 1, contentH - 1)
//
// uam safety invariants:
// - Zero early return statements inside main() (single pica_color write + single EXIT).
// - No TLD4S / textureGather, 0 B scratch, <= 28 GPRs, < 6,144 B code size.
#ifndef POST_MSAA_ENABLE_GI
#define POST_MSAA_ENABLE_GI 1
#endif
#ifndef POST_MSAA_GRADE_VIB_ONLY
#define POST_MSAA_GRADE_VIB_ONLY 0
#endif
layout(binding = 0) uniform sampler2DMS pica_color_ms;
layout(binding = 1) uniform sampler2D pica_bloom;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params; // x: flip (0/1), y: 1=in-target identity UV, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
    vec4 pica_post0;  // x: fxaa (unused), y: sharpen strength [0,1], z: sharpen max change, w: grade (0/1)
    vec4 pica_post1;  // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_post2;  // x: mid-tone lift k, y: bloom mix (0 = off), z: lightroom (unused), w: AO distance fade (unused)
    vec4 pica_lr_hue[2];
    vec4 pica_lr_sat[2];
    vec4 pica_post3;  // x: fake GI strength (0 = off), y: GI saturation [0,1], z: GI black-fade, w: debug view (unused)
    vec4 pica_post4;  // unused here (AO disabled)
    vec4 pica_post5;  // unused here (AO/casfar disabled)
    vec4 pica_post6;  // unused here (AO disabled)
    vec4 pica_post7;  // xy: active bloom sub-rect UV scale, zw: active bloom max UV (min = xy - zw)
    vec4 pica_post8;  // x: precomputed CAS peak, y: 1/max(GiBlackFade,1/256), z: AO far invSpan, w: AO farLo
    vec4 pica_post9;  // x: Glamayre GI contrast/multiplicative mode, y: AO shine (unused), z/w: CAS far (unused)
    vec4 pica_post10; // x: EdgeAA (unused), y: subpix (unused), zw: max valid pixel coord (contentW - 1, contentH - 1)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

vec4 Resolve2(ivec2 q) {
    return 0.5 * (texelFetch(pica_color_ms, q, 0) + texelFetch(pica_color_ms, q, 1));
}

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

#if POST_MSAA_GRADE_VIB_ONLY
vec3 Grade(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    if (pica_post1.w != 0.0) {
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float luma = Luma(c);
        c = clamp(c + (c - vec3(luma)) * (pica_post1.w * (1.0 - sat)), 0.0, 1.0);
    }
    return c;
}
#else
vec3 Grade(vec3 c) {
    c = clamp(c * pica_post1.x, 0.0, 1.0);
    if (pica_post1.y != 1.0) {
        c = pow(c, vec3(pica_post1.y));
    }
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
}
#endif

void main() {
    ivec2 maxCoord = ivec2(pica_post10.zw);
    ivec2 p = min(ivec2(gl_FragCoord.xy), maxCoord);
    vec4 rgbaM = Resolve2(p);
    vec3 color = rgbaM.rgb;

    if (pica_post0.y > 0.0) {
        // Uniform-bounded 4-cardinal loop keeps only 1 neighbor vec3 live at a time.
        // Reading sample 0 for CAS neighbors cuts 2DMS traffic from 10 to 6 fetches/px
        // while keeping full 2x MSAA center resolve (casEdgeDamp damps silhouettes).
        vec3 rgbMin = color;
        vec3 rgbMax = color;
        vec3 cSum = vec3(0.0);
        float lumaM = Luma(color);
        float lumaMin = lumaM;
        float lumaMax = lumaM;
        for (int i = 0; i < int(step(0.0, pica_post0.y)) * 4; ++i) {
            ivec2 off = (i < 2) ? ivec2(0, i * 2 - 1) : ivec2((i - 2) * 2 - 1, 0);
            ivec2 q = clamp(p + off, ivec2(0), maxCoord);
            vec3 cn = texelFetch(pica_color_ms, q, 0).rgb;
            rgbMin = min(rgbMin, cn);
            rgbMax = max(rgbMax, cn);
            cSum += cn;
            float ln = Luma(cn);
            lumaMin = min(lumaMin, ln);
            lumaMax = max(lumaMax, ln);
        }
        float casEdgeDamp = 1.0 - smoothstep(0.18, 0.42, lumaMax - lumaMin);
        color += CasRgbSum(color, cSum, rgbMin, rgbMax) * casEdgeDamp;
    }

    if (pica_post0.w != 0.0) {
        color = Grade(color);
    }

#if POST_MSAA_ENABLE_GI
    bool wantGi = pica_post3.x > 0.0 || pica_post9.x > 0.0;
    if (pica_post2.y > 0.0 || wantGi) {
        vec2 bUv = pica_uv;
        if (pica_params.x != 0.0) bUv.y = 1.0 - bUv.y;
        vec2 bloomMin = pica_post7.xy - pica_post7.zw;
        vec2 bloomUv = clamp(bUv * pica_post7.xy, bloomMin, pica_post7.zw);
        vec4 bloom = texture(pica_bloom, bloomUv);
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
        if (pica_post2.y > 0.0) {
            color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
        }
    }
#else
    if (pica_post2.y > 0.0) {
        vec2 bUv = pica_uv;
        if (pica_params.x != 0.0) bUv.y = 1.0 - bUv.y;
        vec2 bloomMin = pica_post7.xy - pica_post7.zw;
        vec2 bloomUv = clamp(bUv * pica_post7.xy, bloomMin, pica_post7.zw);
        vec4 bloom = texture(pica_bloom, bloomUv);
        color += (bloom.rgb * pica_post2.y) * (vec3(1.0) - color);
    }
#endif

    pica_color = vec4(color, rgbaM.a);
}
