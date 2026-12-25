#version 460
// Bloom stage 1 of the 3D-only remaster pass (config/post_grade): threshold +
// box downsample of the 3D target into a small RGBA16F image (about 1/8 of the
// target per axis). Port of PD80_02_Bloom.fx PS_BloomIn as configured by
// HenrikoMagnifico_Ultra_v8.ini: the graded colour minus the scene threshold,
// rescaled by 1 / (1 - threshold) and exposed by GreyValue / threshold. The
// 16 bilinear taps cover the whole 8x8 source footprint of each output texel,
// so small highlights do not shimmer. Runs before the first 2D UI draw, so
// the HUD never feeds the bloom. Alpha carries the mean luma of the graded
// taps (before the threshold): the blur passes spread it into the local
// scene brightness the post pass uses for its fake GI shadow fill.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform BloomParams {
    vec4 pica_params; // x: flip (0/1), y: 1 (identity UV), zw: uv scale of the source content
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: source texel size (uv)
    vec4 pica_bloom0; // x: threshold, y: gain, z: blur sigma (texels), w: grade (0/1)
    vec4 pica_bloom1; // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_bloom2; // x: mid-tone lift k, yz: blur step (uv), w: unused
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

// Match scanout_post_fsh.glsl uniform identity early-outs so neutral look
// skips 48 pow() (96 MUFU ops) and 96 divides per bloom texel across the 4x4 tap loop.
vec3 Grade(vec3 c) {
    c = clamp(c * pica_bloom1.x, 0.0, 1.0);
    if (pica_bloom1.y != 1.0) {
        c = pow(c, vec3(pica_bloom1.y));
    }
    if (pica_bloom1.z != 0.0) {
        vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_bloom1.z;
        c = (c + diff) / (vec3(1.0) + diff);
    }
    if (pica_bloom1.w != 0.0) {
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float luma = dot(c, vec3(0.299, 0.587, 0.114));
        c = clamp(mix(vec3(luma), c, 1.0 + pica_bloom1.w * (1.0 - sat)), 0.0, 1.0);
    }
    float k = pica_bloom2.x;
    if (k != 1.0) {
        c = c * k / (vec3(1.0) + (k - 1.0) * c);
    }
    return c;
}

void main() {
    vec2 uv = pica_uv;
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 center = uv * pica_params.zw + pica_offset.xy;
    vec2 texel = pica_clamp.zw;
    vec3 sum = vec3(0.0);
    float lumaSum = 0.0;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            vec2 o = vec2(float(i) * 2.0 - 3.0, float(j) * 2.0 - 3.0) * texel;
            vec3 c = texture(pica_source, clamp(center + o, pica_offset.zw, pica_clamp.xy)).rgb;
            if (pica_bloom0.w != 0.0) c = Grade(c);
            lumaSum += dot(c, vec3(0.299, 0.587, 0.114));
            sum += max(c - vec3(pica_bloom0.x), vec3(0.0));
        }
    }
    pica_color = vec4(sum * (pica_bloom0.y * (1.0 / 16.0)), lumaSum * (1.0 / 16.0));
}
