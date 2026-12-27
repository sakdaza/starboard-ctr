#version 460
// Sub-rect 2DMS -> 2D hardware colour resolve fragment shader for deko3d.
// Resolves only the active DRS content rectangle (Scissor = {0, 0, contentW,
// contentH}) in Subch 0 (3D engine) instead of resolving the entire backing
// allocation via Subch 3 2D resolve.
//
// uam safety invariants:
// - Zero early return statements inside main() (structured if/else with a
//   single pica_color assignment and EXIT at the bottom of main()).
// - Pure texelFetch on sampler2DMS (no TLD4S / textureGather, 0 B scratch).
layout(binding = 0) uniform sampler2DMS pica_color_ms;
layout(std140, binding = 0) uniform MsaaResolveParams {
    vec4 params; // x: sample count (2.0, 4.0, or 8.0)
};
layout(location = 0) out vec4 pica_color;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 sum = texelFetch(pica_color_ms, p, 0) + texelFetch(pica_color_ms, p, 1);
    vec4 outColor = sum * 0.5;
    if (params.x > 2.5) {
        sum += texelFetch(pica_color_ms, p, 2) + texelFetch(pica_color_ms, p, 3);
        outColor = sum * 0.25;
        if (params.x > 4.5) {
            sum += texelFetch(pica_color_ms, p, 4) + texelFetch(pica_color_ms, p, 5) +
                   texelFetch(pica_color_ms, p, 6) + texelFetch(pica_color_ms, p, 7);
            outColor = sum * 0.125;
        }
    }
    pica_color = outColor;
}
