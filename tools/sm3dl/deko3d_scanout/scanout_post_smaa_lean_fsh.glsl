#version 460
// Lean <= 24-GPR (100% GM20B SM warp occupancy) fused SMAA 1x neighborhood
// blend + CAS + Grade (unit gamma) + Bloom + Fake GI post pass for deko3d.
//
// Selected automatically whenever AO / convex shine, Lightroom, depth-attenuated
// CAS (casfar), non-unit gamma, and debug views are all inactive, producing
// identical output to scanout_post_smaa_fsh.glsl at full Maxwell warp occupancy.
//
// Reuses PicaScanoutPostParams verbatim:
//   pica_post10.zw = max valid pixel coordinate (contentW - 1, contentH - 1)
//
// uam safety invariants:
// - Zero early return statements inside main() (single pica_color write + EXIT).
// - No TLD4S / textureGather, 0 B scratch, <= 24 GPRs.
layout(binding = 0) uniform sampler2D pica_scanout;
layout(binding = 1) uniform sampler2D pica_bloom;
layout(binding = 4) uniform sampler2D pica_smaa_weights;
layout(binding = 5) uniform sampler2D pica_smaa_edges;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params; // x: flip (0/1), y: 1=in-target identity UV, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
    vec4 pica_post0;  // x: fxaa (unused), y: sharpen strength [0,1], z: sharpen max change, w: grade (0/1)
    vec4 pica_post1;  // x: exposure multiplier, y: gamma (1.0 here), z: saturation, w: vibrance
    vec4 pica_post2;  // x: mid-tone lift k, y: bloom mix (0 = off), z: lightroom (0 here), w: unused
    vec4 pica_lr_hue[2];
    vec4 pica_lr_sat[2];
    vec4 pica_post3;  // x: fake GI strength (0 = off), y: GI saturation [0,1], z: GI black-fade, w: debug (0 here)
    vec4 pica_post4;  // unused here (AO disabled)
    vec4 pica_post5;  // unused here (AO/casfar disabled)
    vec4 pica_post6;  // unused here (AO disabled)
    vec4 pica_post7;  // xy: active bloom sub-rect UV scale, zw: active bloom max UV (min = xy - zw)
    vec4 pica_post8;  // x: precomputed CAS peak, y: 1/max(GiBlackFade,1/256), z/w: unused
    vec4 pica_post9;  // x: Glamayre GI contrast/multiplicative mode, y: AO shine (0 here), z/w: CAS far (0 here)
    vec4 pica_post10; // xy: unused here, zw: max valid pixel coord (contentW - 1, contentH - 1)
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

float Luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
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

vec3 GradeLean(vec3 c) {
    c = clamp(c * pica_post1.x, 0.0, 1.0);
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

void main() {
    ivec2 maxCoord = ivec2(pica_post10.zw);
    ivec2 p = min(ivec2(gl_FragCoord.xy), maxCoord);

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

    vec4 rgbaM;
    if (maxW < 1.0e-4) {
        rgbaM = texelFetch(pica_scanout, p, 0);
    } else if (maxH > 1.0e-4 && maxV > 1.0e-4) {
        vec2 baseUv = clamp((vec2(p) + vec2(0.5)) * pica_clamp.zw, pica_offset.zw, pica_clamp.xy);
        vec4 cH = (wRight * texture(pica_scanout, clamp(baseUv + vec2(pica_clamp.z * wRight, 0.0), pica_offset.zw, pica_clamp.xy)) +
                   wLeft * texture(pica_scanout, clamp(baseUv - vec2(pica_clamp.z * wLeft, 0.0), pica_offset.zw, pica_clamp.xy))) /
                  max(wRight + wLeft, 1.0e-5);
        vec4 cV = (wBot * texture(pica_scanout, clamp(baseUv + vec2(0.0, pica_clamp.w * wBot), pica_offset.zw, pica_clamp.xy)) +
                   wTop * texture(pica_scanout, clamp(baseUv - vec2(0.0, pica_clamp.w * wTop), pica_offset.zw, pica_clamp.xy))) /
                  max(wBot + wTop, 1.0e-5);
        rgbaM = (maxH * cH + maxV * cV) / max(maxH + maxV, 1.0e-5);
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

    if (maxW < 0.125 && pica_clamp.z > 0.0 && pica_clamp.w > 0.0 && pica_post0.y > 0.0) {
        vec3 color0 = rgbaM.rgb;
        vec3 rgbMin = color0;
        vec3 rgbMax = color0;
        vec3 cSum = vec3(0.0);
        for (int i = 0; i < int(step(0.0, pica_post0.y)) * 4; ++i) {
            ivec2 ioff = (i < 2) ? ivec2(0, i * 2 - 1) : ivec2((i - 2) * 2 - 1, 0);
            vec3 cn = texelFetch(pica_scanout, clamp(p + ioff, ivec2(0), ivec2(pica_post10.zw)), 0).rgb;
            rgbMin = min(rgbMin, cn);
            rgbMax = max(rgbMax, cn);
            cSum += cn;
        }
        float casEdgeDamp = 1.0 - smoothstep(0.35, 0.70, Luma(rgbMax) - Luma(rgbMin));
        float casSmaaDamp = 1.0 - smoothstep(0.0, 0.125, maxW);
        rgbaM.rgb = color0 + CasRgbSum(color0, cSum, rgbMin, rgbMax) * (casEdgeDamp * casSmaaDamp);
    }

    vec3 color = rgbaM.rgb;

    if (pica_post0.w != 0.0) {
        color = GradeLean(color);
    }

    bool wantGi = pica_post3.x > 0.0 || pica_post9.x > 0.0;
    if (pica_post2.y > 0.0 || wantGi) {
        vec2 bUv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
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

    pica_color = vec4(color, rgbaM.a);
}
