#version 460
// Clean-room analytical SMAA 1x - Pass 1: perceptual luma + max-channel RGB
// edge detection with local contrast adaptation for deko3d.
// Output (RG8_Unorm):
//   .r = horizontal edge along the top border of pixel p (between y-1 and y)
//   .g = vertical edge along the left border of pixel p (between x-1 and x)
// All UV taps strictly clamp inside [pica_offset.zw, pica_clamp.xy] so DRS
// active sub-rect borders never bleed from unrendered padding.
// uam safety invariants: zero early return statements inside main(), 0 B scratch.
layout(binding = 0) uniform sampler2D pica_color;
layout(std140, binding = 0) uniform SmaaParams {
    vec4 pica_params; // x: flip (0/1), y: 1=in-target identity UV, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
    vec4 pica_smaa;   // xy: maxCoord (contentW-1, contentH-1), z: maxSearchSteps, w: edgeThreshold
};
layout(location = 0) out vec4 pica_color_out;

float EdgeMetric(vec3 a, vec3 b) {
    vec3 diff = a - b;
    float dLuma = abs(dot(diff, vec3(0.299, 0.587, 0.114)));
    vec3 ad = abs(diff);
    float dRgb = max(ad.r, max(ad.g, ad.b));
    return max(dLuma, dRgb * 0.75);
}

void main() {
    ivec2 maxCoord = ivec2(pica_smaa.xy);
    ivec2 p = min(ivec2(gl_FragCoord.xy), maxCoord);
    vec2 rcp = pica_clamp.zw;
    vec2 uvMin = pica_offset.zw;
    vec2 uvMax = pica_clamp.xy;
    vec2 baseUv = clamp((vec2(p) + vec2(0.5)) * rcp, uvMin, uvMax);

    vec3 cM = texture(pica_color, baseUv).rgb;
    vec3 cL = texture(pica_color, vec2(max(baseUv.x - rcp.x, uvMin.x), baseUv.y)).rgb;
    vec3 cT = texture(pica_color, vec2(baseUv.x, max(baseUv.y - rcp.y, uvMin.y))).rgb;

    float dL = EdgeMetric(cM, cL);
    float dT = EdgeMetric(cM, cT);
    float thresh = pica_smaa.w;

    float edgeH = 0.0;
    float edgeV = 0.0;
    if (max(dL, dT) >= thresh) {
        vec3 cR = texture(pica_color, vec2(min(baseUv.x + rcp.x, uvMax.x), baseUv.y)).rgb;
        vec3 cB = texture(pica_color, vec2(baseUv.x, min(baseUv.y + rcp.y, uvMax.y))).rgb;
        vec3 cL2 = texture(pica_color, vec2(max(baseUv.x - 2.0 * rcp.x, uvMin.x), baseUv.y)).rgb;
        vec3 cT2 = texture(pica_color, vec2(baseUv.x, max(baseUv.y - 2.0 * rcp.y, uvMin.y))).rgb;

        float dR = EdgeMetric(cM, cR);
        float dB = EdgeMetric(cM, cB);
        float dL2 = EdgeMetric(cL, cL2);
        float dT2 = EdgeMetric(cT, cT2);

        float maxDelta = max(max(dL, dT), max(dR, dB));
        float finalMax = max(maxDelta, max(dL2, dT2));
        float localThresh = max(thresh, 0.5 * finalMax);
        edgeH = (dT >= localThresh) ? 1.0 : 0.0;
        edgeV = (dL >= localThresh) ? 1.0 : 0.0;
    }

    pica_color_out = vec4(edgeH, edgeV, 0.0, 0.0);
}
