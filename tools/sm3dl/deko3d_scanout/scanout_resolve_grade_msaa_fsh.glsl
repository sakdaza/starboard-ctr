#version 460
// Fast 2x MSAA resolve + Grade-only fragment shader for deko3d.
// Used when fused 2x MSAA post only applies color grading (no EdgeAA, CAS,
// Bloom/GI, Depth AO, or Lightroom). Reuses PicaScanoutPostParams verbatim
// at ~12 GPRs (100% Maxwell SM occupancy vs ~40 GPRs for scanout_post_msaa_fsh).
//
// uam safety invariants:
// - Zero early return statements inside main() (single pica_color write + single EXIT).
// - Pure texelFetch on sampler2DMS (no TLD4S / textureGather, 0 B scratch, <= 12,288 B).
layout(binding = 0) uniform sampler2DMS pica_color_ms;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params;
    vec4 pica_offset;
    vec4 pica_clamp;
    vec4 pica_post0;  // w: grade (0/1)
    vec4 pica_post1;  // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_post2;  // x: mid-tone lift k
    vec4 pica_lr_hue[2];
    vec4 pica_lr_sat[2];
    vec4 pica_post3;
    vec4 pica_post4;
    vec4 pica_post5;
    vec4 pica_post6;
    vec4 pica_post7;
    vec4 pica_post8;
    vec4 pica_post9;
    vec4 pica_post10; // zw: max valid pixel coord (contentW - 1, contentH - 1)
};
layout(location = 0) out vec4 pica_color;

void main() {
    ivec2 maxCoord = ivec2(pica_post10.zw);
    ivec2 p = min(ivec2(gl_FragCoord.xy), maxCoord);
    vec4 rgbaM = 0.5 * (texelFetch(pica_color_ms, p, 0) + texelFetch(pica_color_ms, p, 1));
    vec3 c = clamp(rgbaM.rgb * pica_post1.x, 0.0, 1.0);
    if (pica_post1.y != 1.0) {
        c = pow(c, vec3(pica_post1.y));
    }
    if (pica_post1.z != 0.0) {
        vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_post1.z;
        c = (c + diff) / (vec3(1.0) + diff);
    }
    if (pica_post1.w != 0.0) {
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float luma = dot(c, vec3(0.299, 0.587, 0.114));
        c = clamp(c + (c - vec3(luma)) * (pica_post1.w * (1.0 - sat)), 0.0, 1.0);
    }
    float k = pica_post2.x;
    if (k != 1.0) {
        c = (c * k) / (vec3(1.0) + (k - 1.0) * c);
    }
    pica_color = vec4(c, rgbaM.a);
}
