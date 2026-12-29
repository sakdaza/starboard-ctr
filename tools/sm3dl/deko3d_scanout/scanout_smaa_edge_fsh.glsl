#version 460
// Clean-room analytical SMAA 1x - Pass 1: perceptual luma + max-channel RGB
// edge detection with local contrast adaptation for deko3d.
// Output (RG8_Unorm):
//   .r = horizontal edge along the top border of pixel p (between y-1 and y)
//   .g = vertical edge along the left border of pixel p (between x-1 and x)
// All texelFetch coordinates strictly clamp inside [ivec2(0), maxCoord] so DRS
// active sub-rect borders never bleed from unrendered padding (7 single-texel
// TLD loads instead of 7x4 bilinear footprint reads).
// Non-edge pixels (~85-90% of screen) discard so early-stencil rejection in
// Pass 2 skips writing stencil=1 and avoids shading non-edge fragments.
// Caller clears Edges (RGBA8=0) and Stencil (0) before Pass 1.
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
    ivec2 p = clamp(ivec2(gl_FragCoord.xy), ivec2(0), maxCoord);

    vec3 cM = texelFetch(pica_color, p, 0).rgb;
    vec3 cL = texelFetch(pica_color, ivec2(max(p.x - 1, 0), p.y), 0).rgb;
    vec3 cT = texelFetch(pica_color, ivec2(p.x, max(p.y - 1, 0)), 0).rgb;

    float dL = EdgeMetric(cM, cL);
    float dT = EdgeMetric(cM, cT);
    float thresh = pica_smaa.w;

    float edgeH = 0.0;
    float edgeV = 0.0;
    if (max(dL, dT) >= thresh) {
        vec3 cR = texelFetch(pica_color, ivec2(min(p.x + 1, maxCoord.x), p.y), 0).rgb;
        vec3 cB = texelFetch(pica_color, ivec2(p.x, min(p.y + 1, maxCoord.y)), 0).rgb;
        vec3 cL2 = texelFetch(pica_color, ivec2(max(p.x - 2, 0), p.y), 0).rgb;
        vec3 cT2 = texelFetch(pica_color, ivec2(p.x, max(p.y - 2, 0)), 0).rgb;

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

    vec2 edges = vec2(edgeH, edgeV);
    if (dot(edges, vec2(1.0)) == 0.0) {
        discard;
    }
    pica_color_out = vec4(edges, 0.0, 0.0);
}
