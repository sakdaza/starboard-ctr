#version 460
// Direct 2x MSAA bloom stage 1 of the 3D-only remaster pass (config/post_bloom):
// threshold + box downsample directly from a 2DMS RGBA8 color target
// (pica_source_ms) into the 1/8 RGBA16F bloom image without a standalone
// full-resolution MSAA color resolve pass. Reads sample 0 per tap (16 fetches
// instead of 32 per 1/8-res texel; invisible behind separable Gaussian blur).
//
// Reuses PicaBloomPassParams verbatim:
//   pica_params.x:  flip (0/1)
//   pica_params.zw: active content UV scale (contentW/allocW, contentH/allocH)
//   pica_offset.xy: active content UV offset
//   pica_offset.zw: min valid texel-center UV ((minX + 0.5)/allocW, (minY + 0.5)/allocH)
//   pica_clamp.xy:  max valid texel-center UV ((maxX + 0.5)/allocW, (maxY + 0.5)/allocH)
//   pica_clamp.zw:  reciprocal alloc size (1/allocW, 1/allocH)
//
// uam safety invariants:
// - Zero early return statements inside main() (single pica_color write + single EXIT).
// - No TLD4S / textureGather, 0 B scratch, <= 8,192 B DKSH, <= 32 GPRs.
layout(binding = 0) uniform sampler2DMS pica_source_ms;
layout(std140, binding = 0) uniform BloomParams {
    vec4 pica_params;       // x: flip (0/1), y: 1 (identity UV), zw: uv scale of the source content
    vec4 pica_offset;       // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;        // xy: max uv clamp, zw: source texel size (uv)
    vec4 pica_bloom0;       // x: threshold, y: gain, z: blur sigma (texels), w: grade (0/1)
    vec4 pica_bloom1;       // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_bloom2;       // x: mid-tone lift k, yz: blur step (uv), w: blur centre weight (unused here)
    vec4 pica_blur_off[3];  // blur offsets (unused here)
    vec4 pica_blur_w[3];    // blur weights (unused here)
    vec4 pica_bloom3;       // x: pair count (8.0), y: lift - 1.0, z: gain / 16.0, w: scene-adaptive threshold weight [0..1]
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

vec3 SatStep(vec3 c) {
    vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_bloom1.z;
    return (c + diff) / (vec3(1.0) + diff);
}

vec3 VibStep(vec3 c) {
    float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    float luma = dot(c, vec3(0.299, 0.587, 0.114));
    return clamp(c + (c - vec3(luma)) * (pica_bloom1.w * (1.0 - sat)), 0.0, 1.0);
}

vec3 LiftStep(vec3 c) {
    return (c * pica_bloom2.x) / (vec3(1.0) + pica_bloom3.y * c);
}

void main() {
    vec2 uv = pica_uv;
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 srcSize = vec2(1.0) / pica_clamp.zw;
    ivec2 minCoord = ivec2(max(floor(pica_offset.zw * srcSize), vec2(0.0)));
    ivec2 maxCoord = ivec2(max(floor(pica_clamp.xy * srcSize), vec2(0.0)));
    vec2 centerPx = (uv * pica_params.zw + pica_offset.xy) * srcSize;

    // Hoist the 4 X pixel coordinates once outside the loop (centered symmetrically
    // over the 8x8 source footprint with zero half-pixel bias).
    int x0 = clamp(int(floor(centerPx.x - 3.5)), minCoord.x, maxCoord.x);
    int x1 = clamp(int(floor(centerPx.x - 1.5)), minCoord.x, maxCoord.x);
    int x2 = clamp(int(floor(centerPx.x + 1.5)), minCoord.x, maxCoord.x);
    int x3 = clamp(int(floor(centerPx.x + 3.5)), minCoord.x, maxCoord.x);

    float effThreshold = pica_bloom0.x;
    float effGainScale = pica_bloom3.z;
    if (pica_bloom3.w > 0.0) {
        float adapt = clamp(pica_bloom3.w, 0.0, 1.0);
        vec2 contentPx = pica_params.zw * srcSize;
        vec2 offsetPx = pica_offset.xy * srcSize;
        int cx0 = clamp(int(floor((1.0 / 6.0) * contentPx.x + offsetPx.x)), minCoord.x, maxCoord.x);
        int cx1 = clamp(int(floor(0.5 * contentPx.x + offsetPx.x)), minCoord.x, maxCoord.x);
        int cx2 = clamp(int(floor((5.0 / 6.0) * contentPx.x + offsetPx.x)), minCoord.x, maxCoord.x);
        int coarseRows = int(step(0.0, pica_bloom3.w)) * 3;
        vec3 coarseSum = vec3(0.0);
        for (int gy = 0; gy < coarseRows; ++gy) {
            float sv = (float(gy) + 0.5) * (1.0 / 3.0);
            int cy = clamp(int(floor(sv * contentPx.y + offsetPx.y)), minCoord.y, maxCoord.y);
            vec3 s0 = texelFetch(pica_source_ms, ivec2(cx0, cy), 0).rgb;
            vec3 s1 = texelFetch(pica_source_ms, ivec2(cx1, cy), 0).rgb;
            vec3 s2 = texelFetch(pica_source_ms, ivec2(cx2, cy), 0).rgb;
            if (pica_bloom0.w != 0.0) {
                s0 = clamp(s0 * pica_bloom1.x, 0.0, 1.0);
                s1 = clamp(s1 * pica_bloom1.x, 0.0, 1.0);
                s2 = clamp(s2 * pica_bloom1.x, 0.0, 1.0);
            }
            coarseSum += s0 + s1 + s2;
        }
        float sceneMeanLuma = dot(coarseSum, vec3(0.299 / 9.0, 0.587 / 9.0, 0.114 / 9.0));
        if (pica_bloom0.w != 0.0) {
            if (pica_bloom1.y != 1.0) {
                sceneMeanLuma = pow(max(sceneMeanLuma, 0.0), pica_bloom1.y);
            }
            if (pica_bloom2.x != 1.0) {
                sceneMeanLuma = (sceneMeanLuma * pica_bloom2.x) / (1.0 + pica_bloom3.y * sceneMeanLuma);
            }
        }
        float adaptedTh = clamp(max(pica_bloom0.x, sceneMeanLuma * 0.92), 0.10, 0.92);
        effThreshold = mix(pica_bloom0.x, adaptedTh, adapt);
        float adaptedGainScale = (0.333 / 16.0) / max(effThreshold * (1.0 - effThreshold), 0.04);
        effGainScale = mix(pica_bloom3.z, adaptedGainScale, adapt);
    }

    int pairs = int(pica_bloom3.x);
    vec3 sum = vec3(0.0);
    float lumaSum = 0.0;

    for (int p = 0; p < pairs; ++p) {
        int row = p >> 1;
        bool hi = (p & 1) != 0;
        int vy = clamp(int(floor(centerPx.y + float(row) * (7.0 / 3.0) - 3.5)), minCoord.y, maxCoord.y);
        int xa = hi ? x2 : x0;
        int xb = hi ? x3 : x1;
        vec3 c0 = texelFetch(pica_source_ms, ivec2(xa, vy), 0).rgb;
        vec3 c1 = texelFetch(pica_source_ms, ivec2(xb, vy), 0).rgb;

        if (pica_bloom0.w != 0.0) {
            c0 = clamp(c0 * pica_bloom1.x, 0.0, 1.0);
            c1 = clamp(c1 * pica_bloom1.x, 0.0, 1.0);
            if (pica_bloom1.y != 1.0) {
                c0 = pow(c0, vec3(pica_bloom1.y));
                c1 = pow(c1, vec3(pica_bloom1.y));
            }
            if (pica_bloom1.z != 0.0) {
                c0 = SatStep(c0);
                c1 = SatStep(c1);
            }
            if (pica_bloom1.w != 0.0) {
                c0 = VibStep(c0);
                c1 = VibStep(c1);
            }
            if (pica_bloom2.x != 1.0) {
                c0 = LiftStep(c0);
                c1 = LiftStep(c1);
            }
        }

        // Luma is linear: summing before dot halves DP3 ops across all 16 taps.
        lumaSum += dot(c0 + c1, vec3(0.299, 0.587, 0.114));
        sum += max(c0 - vec3(effThreshold), vec3(0.0)) +
               max(c1 - vec3(effThreshold), vec3(0.0));
    }
    pica_color = vec4(sum * effGainScale, lumaSum * (1.0 / 16.0));
}
