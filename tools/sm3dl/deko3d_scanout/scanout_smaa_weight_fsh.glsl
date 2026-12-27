#version 460
// Clean-room analytical SMAA 1x - Pass 2: analytical subpixel trapezoid blend
// weight evaluation for deko3d (zero external LUT textures).
// Input:  pica_edges (RG8_Unorm: .r = horizontal edge on top border,
//                                .g = vertical edge on left border)
// Output: RGBA8_Unorm (.r = wTop, .g = wBot, .b = wLeft, .a = wRight)
//   - wTop   at (x, y) is read by pixel (x, y)   to blend upward    (-y)
//   - wBot   at (x, y) is read by pixel (x, y-1) to blend downward  (+y)
//   - wLeft  at (x, y) is read by pixel (x, y)   to blend leftward  (-x)
//   - wRight at (x, y) is read by pixel (x-1, y) to blend rightward (+x)
// uam safety invariants: zero early return statements inside main(),
// uniform-bounded span search loops (no unroll bloat), 0 B scratch.
layout(binding = 0) uniform sampler2D pica_edges;
layout(std140, binding = 0) uniform SmaaParams {
    vec4 pica_params;
    vec4 pica_offset;
    vec4 pica_clamp;
    vec4 pica_smaa; // xy: maxCoord (contentW-1, contentH-1), z: maxSearchSteps (12.0), w: threshold
};
layout(location = 0) out vec4 pica_weights_out;

// Analytical subpixel trapezoid coverage for pixel [dL, dL + 1] along an edge
// span of length L = dL + dR + 1, with signed crossing indicators sL, sR in
// {-1, 0, +1} (+1 = positive/above-or-left side, -1 = negative/below-or-right side).
// Returns vec2(wPosSide, wNegSide) strictly in [0, 0.5].
vec2 EvalTrapezoid(float dL, float dR, float sL, float sR) {
    float len = dL + dR + 1.0;
    float mid = 0.5 * len;
    float invMid = 1.0 / max(mid, 0.5);
    float u0 = dL;
    float u1 = dL + 1.0;

    float uL1 = min(u1, mid);
    float lenL = max(0.0, uL1 - u0);
    float yL0 = clamp(1.0 - u0 * invMid, 0.0, 1.0);
    float yL1 = clamp(1.0 - uL1 * invMid, 0.0, 1.0);
    float wL = 0.25 * (yL0 + yL1) * lenL;

    float uR0 = max(u0, mid);
    float lenR = max(0.0, u1 - uR0);
    float yR0 = clamp((uR0 - mid) * invMid, 0.0, 1.0);
    float yR1 = clamp((u1 - mid) * invMid, 0.0, 1.0);
    float wR = 0.25 * (yR0 + yR1) * lenR;

    float wPos = max(sL, 0.0) * wL + max(sR, 0.0) * wR;
    float wNeg = max(-sL, 0.0) * wL + max(-sR, 0.0) * wR;
    return clamp(vec2(wPos, wNeg), vec2(0.0), vec2(0.5));
}

void main() {
    ivec2 maxCoord = ivec2(pica_smaa.xy);
    ivec2 p = min(ivec2(gl_FragCoord.xy), maxCoord);
    int maxSteps = int(pica_smaa.z);

    vec2 e = texelFetch(pica_edges, p, 0).rg;
    float wTop = 0.0;
    float wBot = 0.0;
    float wLeft = 0.0;
    float wRight = 0.0;

    if (e.r > 0.5) {
        int dL = 0;
        for (int i = 1; i <= maxSteps; ++i) {
            int nx = p.x - i;
            if (nx < 0) {
                break;
            }
            if (texelFetch(pica_edges, ivec2(nx, p.y), 0).r < 0.5) {
                break;
            }
            dL = i;
        }
        int dR = 0;
        for (int i = 1; i <= maxSteps; ++i) {
            int nx = p.x + i;
            if (nx > maxCoord.x) {
                break;
            }
            if (texelFetch(pica_edges, ivec2(nx, p.y), 0).r < 0.5) {
                break;
            }
            dR = i;
        }

        int xL = p.x - dL;
        int yPrev = max(p.y - 1, 0);
        float cLT = (p.y > 0 && texelFetch(pica_edges, ivec2(xL, yPrev), 0).g > 0.5) ? 1.0 : 0.0;
        float cLB = (texelFetch(pica_edges, ivec2(xL, p.y), 0).g > 0.5) ? 1.0 : 0.0;
        float sL = cLT - cLB;

        int xR1 = p.x + dR + 1;
        float sR = 0.0;
        if (xR1 <= maxCoord.x) {
            float cRT = (p.y > 0 && texelFetch(pica_edges, ivec2(xR1, yPrev), 0).g > 0.5) ? 1.0 : 0.0;
            float cRB = (texelFetch(pica_edges, ivec2(xR1, p.y), 0).g > 0.5) ? 1.0 : 0.0;
            sR = cRT - cRB;
        }

        if (sL != 0.0 || sR != 0.0) {
            vec2 w = EvalTrapezoid(float(dL), float(dR), sL, sR);
            float diagBoost = (e.g > 0.5 && (dL + dR) <= 1) ? 2.0 : 1.0;
            wBot = min(0.5, w.x * diagBoost);
            wTop = min(0.5, w.y * diagBoost);
        }
    }

    if (e.g > 0.5) {
        int dT = 0;
        for (int i = 1; i <= maxSteps; ++i) {
            int ny = p.y - i;
            if (ny < 0) {
                break;
            }
            if (texelFetch(pica_edges, ivec2(p.x, ny), 0).g < 0.5) {
                break;
            }
            dT = i;
        }
        int dB = 0;
        for (int i = 1; i <= maxSteps; ++i) {
            int ny = p.y + i;
            if (ny > maxCoord.y) {
                break;
            }
            if (texelFetch(pica_edges, ivec2(p.x, ny), 0).g < 0.5) {
                break;
            }
            dB = i;
        }

        int yT = p.y - dT;
        int xPrev = max(p.x - 1, 0);
        float cTL = (p.x > 0 && texelFetch(pica_edges, ivec2(xPrev, yT), 0).r > 0.5) ? 1.0 : 0.0;
        float cTR = (texelFetch(pica_edges, ivec2(p.x, yT), 0).r > 0.5) ? 1.0 : 0.0;
        float sT = cTL - cTR;

        int yB1 = p.y + dB + 1;
        float sB = 0.0;
        if (yB1 <= maxCoord.y) {
            float cBL = (p.x > 0 && texelFetch(pica_edges, ivec2(xPrev, yB1), 0).r > 0.5) ? 1.0 : 0.0;
            float cBR = (texelFetch(pica_edges, ivec2(p.x, yB1), 0).r > 0.5) ? 1.0 : 0.0;
            sB = cBL - cBR;
        }

        if (sT != 0.0 || sB != 0.0) {
            vec2 w = EvalTrapezoid(float(dT), float(dB), sT, sB);
            float diagBoost = (e.r > 0.5 && (dT + dB) <= 1) ? 2.0 : 1.0;
            wRight = min(0.5, w.x * diagBoost);
            wLeft = min(0.5, w.y * diagBoost);
        }
    }

    pica_weights_out = vec4(wTop, wBot, wLeft, wRight);
}
