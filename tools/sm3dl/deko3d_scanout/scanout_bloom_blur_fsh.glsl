#version 460
// Bloom stage 2/3 of the 3D-only remaster pass: one axis of a separable
// Gaussian (PD80_02_Bloom.fx PS_GaussianH/V, BlurSigma 30 px at 1080p) on the
// small bloom image. 25 taps: the centre plus 12 bilinear pairs per side
// (offsets up to 24 texels = 3 sigma at the planned 8-texel cap). All four
// channels are blurred: alpha holds the local luma for the fake GI fill.
layout(binding = 0) uniform sampler2D pica_source;
layout(std140, binding = 0) uniform BloomParams {
    vec4 pica_params; // x: flip (0/1), y: 1 (identity UV), zw: uv scale (1)
    vec4 pica_offset; // xy: uv offset (0), zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: texel size (uv)
    vec4 pica_bloom0; // x: threshold, y: gain, z: blur sigma (texels), w: grade (0/1)
    vec4 pica_bloom1; // grade (unused here)
    vec4 pica_bloom2; // x: lift (unused here), yz: blur step (uv per texel along the axis), w: unused
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

void main() {
    vec2 uv = pica_uv;
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 base = clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy);
    vec2 stepUv = pica_bloom2.yz;
    float sigma = max(pica_bloom0.z, 0.5);
    float k = -0.5 / (sigma * sigma);
    // Uniform 3-sigma cutoff: avoids sampling near-zero tail weights on
    // handheld / DRS-scaled bloom sub-rects (cuts blur fetches & exp() by ~50%).
    float maxRadius = sigma * 3.0 + 1.0;
    vec4 sum = texture(pica_source, base);
    float wsum = 1.0;
    for (int i = 0; i < 12; ++i) {
        float o1 = float(2 * i + 1);
        if (o1 > maxRadius) {
            break;
        }
        float o2 = o1 + 1.0;
        float w1 = exp(o1 * o1 * k);
        float w2 = exp(o2 * o2 * k);
        float w = w1 + w2;
        float o = (o1 * w1 + o2 * w2) / w;
        sum += (texture(pica_source, clamp(base + stepUv * o, pica_offset.zw, pica_clamp.xy)) +
                texture(pica_source, clamp(base - stepUv * o, pica_offset.zw, pica_clamp.xy))) * w;
        wsum += 2.0 * w;
    }
    pica_color = sum / wsum;
}
