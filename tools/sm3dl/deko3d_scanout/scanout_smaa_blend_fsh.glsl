#version 460
// Clean-room analytical SMAA 1x - Pass 3: directional neighborhood blending
// for deko3d. Preserves interior textures and text with 100% bit-exact zero
// blur whenever max weight < 1e-4, and blends along the dominant edge axis
// using hardware linear filtering strictly clamped inside [uvMin, uvMax].
// uam safety invariants: zero early return statements inside main(), 0 B scratch.
layout(binding = 0) uniform sampler2D pica_color;
layout(binding = 1) uniform sampler2D pica_weights;
layout(std140, binding = 0) uniform SmaaParams {
    vec4 pica_params;
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
    vec4 pica_smaa;   // xy: maxCoord (contentW-1, contentH-1), z: maxSearchSteps, w: threshold
};
layout(location = 0) out vec4 pica_color_out;

void main() {
    ivec2 maxCoord = ivec2(pica_smaa.xy);
    ivec2 p = min(ivec2(gl_FragCoord.xy), maxCoord);
    vec2 rcp = pica_clamp.zw;
    vec2 uvMin = pica_offset.zw;
    vec2 uvMax = pica_clamp.xy;
    vec2 baseUv = clamp((vec2(p) + vec2(0.5)) * rcp, uvMin, uvMax);

    vec4 wCur = texelFetch(pica_weights, p, 0);
    float wTop = wCur.r;
    float wLeft = wCur.b;
    float wBot = (p.y < maxCoord.y) ? texelFetch(pica_weights, ivec2(p.x, min(p.y + 1, maxCoord.y)), 0).g : 0.0;
    float wRight = (p.x < maxCoord.x) ? texelFetch(pica_weights, ivec2(min(p.x + 1, maxCoord.x), p.y), 0).a : 0.0;

    float maxV = max(wTop, wBot);
    float maxH = max(wLeft, wRight);
    float maxW = max(maxV, maxH);

    vec4 outColor;
    if (maxW < 1.0e-4) {
        outColor = texture(pica_color, baseUv);
    } else if (maxH > 1.0e-4 && maxV > 1.0e-4) {
        // Curved/diagonal silhouette corner: blend both horizontal and vertical
        // trapezoid coverages proportionally instead of dropping the minor axis.
        vec4 cR = texture(pica_color, clamp(baseUv + vec2(rcp.x * wRight, 0.0), uvMin, uvMax));
        vec4 cL = texture(pica_color, clamp(baseUv - vec2(rcp.x * wLeft, 0.0), uvMin, uvMax));
        vec4 cH = (wRight * cR + wLeft * cL) / max(wRight + wLeft, 1.0e-5);
        vec4 cB = texture(pica_color, clamp(baseUv + vec2(0.0, rcp.y * wBot), uvMin, uvMax));
        vec4 cT = texture(pica_color, clamp(baseUv - vec2(0.0, rcp.y * wTop), uvMin, uvMax));
        vec4 cV = (wBot * cB + wTop * cT) / max(wBot + wTop, 1.0e-5);
        outColor = (maxH * cH + maxV * cV) / max(maxH + maxV, 1.0e-5);
    } else {
        bool horiz = maxH > maxV;
        float wNeg = horiz ? wLeft : wTop;
        float wPos = horiz ? wRight : wBot;
        vec2 stepUv = horiz ? vec2(rcp.x, 0.0) : vec2(0.0, rcp.y);
        vec4 cPos = texture(pica_color, clamp(baseUv + stepUv * wPos, uvMin, uvMax));
        vec4 cNeg = texture(pica_color, clamp(baseUv - stepUv * wNeg, uvMin, uvMax));
        outColor = (wPos * cPos + wNeg * cNeg) / max(wPos + wNeg, 1.0e-5);
    }

    pica_color_out = outColor;
}
