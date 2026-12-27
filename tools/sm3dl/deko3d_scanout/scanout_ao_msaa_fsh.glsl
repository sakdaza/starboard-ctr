#version 460
// Direct half-resolution depth crease AO pass sampling an uncompressed 2DMS
// depth surface (pica_depth_ms, sample 0) via texelFetch so hardware 2x MSAA
// eliminates the full-res Z24S8 2DMS -> 2D depth resolve pass entirely.
// Reuses PicaAoPassParams verbatim:
//   pica_ao1.xy = pixel-space AO tap radius (stepPxX, stepPxY)
//   pica_ao3.xy = max valid full-res depth pixel coordinate (contentW - 1, contentH - 1)
// Output (RGBA16_Float):
//   .r = concave crease occlusion in [0, 1] (already faded by farW)
//   .g = signed distance to the far pivot: (d0 - pivot) * sign
//   .b = convex ridge exposure in [0, 1] for AO Shine (0 when pica_ao0.x == 0).
// uam safety invariant: zero early return statements inside main() (single EXIT).
layout(binding = 0) uniform sampler2DMS pica_depth_ms;
layout(std140, binding = 0) uniform AoParams {
    vec4 pica_params; // unused in direct pixel-space MSAA path (kept for PicaAoPassParams layout parity)
    vec4 pica_offset; // unused in direct pixel-space MSAA path
    vec4 pica_clamp;  // unused in direct pixel-space MSAA path
    vec4 pica_ao0;    // x: compute convex exposure (0/1), y: crease gain, z: max relative depth gap, w: unused
    vec4 pica_ao1;    // xy: AO tap radius in full-res pixels, z: far depth pivot, w: depth sign (+1: larger is farther)
    vec4 pica_ao2;    // x: AO pairs (0: four, 1: two diagonal), y: AO one-sided step limit (0 = off), z: 1/halfGap, w: 1/halfAsym
    vec4 pica_ao3;    // xy: max valid depth coord (contentW - 1, contentH - 1), z: AO far invSpan, w: AO farLo
};
layout(location = 0) out vec4 pica_color;

vec2 AoPairEval(float ra, float rb, bool wantConvex) {
    float sumR = ra + rb;
    float gap = max(abs(ra), abs(rb));
    float gt = clamp((gap - pica_ao0.z * 0.5) * pica_ao2.z, 0.0, 1.0);
    float baseRange = 1.0 - gt * gt * (3.0 - 2.0 * gt);
    float occRange = baseRange;
    float cvxRange = baseRange;
    if (pica_ao2.y > 0.0) {
        float hi = max(-ra, -rb);
        float lo = min(-ra, -rb);
        float stepRel = hi - max(lo, 0.0);
        float ut = clamp((stepRel - pica_ao2.y * 0.5) * pica_ao2.w, 0.0, 1.0);
        occRange *= 1.0 - ut * ut * (3.0 - 2.0 * ut);
        if (wantConvex) {
            float hiC = max(ra, rb);
            float loC = min(ra, rb);
            float stepC = hiC - max(loC, 0.0);
            float utC = clamp((stepC - pica_ao2.y * 0.5) * pica_ao2.w, 0.0, 1.0);
            cvxRange *= 1.0 - utC * utC * (3.0 - 2.0 * utC);
        }
    }
    float halfGain = 0.5 * pica_ao0.y;
    float occ = clamp(-sumR * halfGain, 0.0, 1.0) * occRange;
    float cvx = wantConvex ? (clamp(sumR * halfGain, 0.0, 1.0) * cvxRange) : 0.0;
    return vec2(occ, cvx);
}

void main() {
    ivec2 maxCoord = ivec2(pica_ao3.xy);
    ivec2 p0 = min(ivec2(gl_FragCoord.xy) * 2, maxCoord);

    float d0 = texelFetch(pica_depth_ms, p0, 0).r;
    float signedE = (d0 - pica_ao1.z) * pica_ao1.w;
    float e0 = abs(signedE);
    float farW = 1.0;
    bool computeAo = true;
    if (pica_ao3.z > 0.0) {
        if (e0 <= pica_ao3.w) {
            computeAo = false;
        } else {
            float ft = clamp((e0 - pica_ao3.w) * pica_ao3.z, 0.0, 1.0);
            farW = ft * ft * (3.0 - 2.0 * ft);
        }
    }
    float occ = 0.0;
    float cvx = 0.0;
    if (computeAo) {
        bool wantConvex = pica_ao0.x > 0.0;
        float depthScale = pica_ao1.w / max(e0, 1.0e-6);
        ivec2 r = max(ivec2(pica_ao1.xy + vec2(0.5)), ivec2(1));
        if (pica_ao2.x != 0.0) {
            float d0a = texelFetch(pica_depth_ms, clamp(p0 + r, ivec2(0), maxCoord), 0).r;
            float d0b = texelFetch(pica_depth_ms, clamp(p0 - r, ivec2(0), maxCoord), 0).r;
            float d1a = texelFetch(pica_depth_ms, clamp(p0 + ivec2(r.x, -r.y), ivec2(0), maxCoord), 0).r;
            float d1b = texelFetch(pica_depth_ms, clamp(p0 + ivec2(-r.x, r.y), ivec2(0), maxCoord), 0).r;
            float ra0 = (d0a - d0) * depthScale;
            float rb0 = (d0b - d0) * depthScale;
            float ra1 = (d1a - d0) * depthScale;
            float rb1 = (d1b - d0) * depthScale;
            bool needEval = wantConvex ? (max(abs(ra0 + rb0), abs(ra1 + rb1)) > 0.0)
                                       : (max(-(ra0 + rb0), -(ra1 + rb1)) > 0.0);
            if (needEval) {
                vec2 sum2 = AoPairEval(ra0, rb0, wantConvex) + AoPairEval(ra1, rb1, wantConvex);
                occ = clamp(sum2.x * 0.40236893, 0.0, 1.0) * farW;
                if (wantConvex) {
                    cvx = clamp(sum2.y * 0.40236893, 0.0, 1.0) * farW;
                }
            }
        } else {
            float dxP = texelFetch(pica_depth_ms, clamp(p0 + ivec2(r.x, 0), ivec2(0), maxCoord), 0).r;
            float dxM = texelFetch(pica_depth_ms, clamp(p0 + ivec2(-r.x, 0), ivec2(0), maxCoord), 0).r;
            float dyP = texelFetch(pica_depth_ms, clamp(p0 + ivec2(0, r.y), ivec2(0), maxCoord), 0).r;
            float dyM = texelFetch(pica_depth_ms, clamp(p0 + ivec2(0, -r.y), ivec2(0), maxCoord), 0).r;
            vec2 sum = AoPairEval((dxP - d0) * depthScale, (dxM - d0) * depthScale, wantConvex) +
                       AoPairEval((dyP - d0) * depthScale, (dyM - d0) * depthScale, wantConvex);

            ivec2 d = max(ivec2(pica_ao1.xy * 0.70710678 + vec2(0.5)), ivec2(1));
            float d2a = texelFetch(pica_depth_ms, clamp(p0 + d, ivec2(0), maxCoord), 0).r;
            float d2b = texelFetch(pica_depth_ms, clamp(p0 - d, ivec2(0), maxCoord), 0).r;
            float d3a = texelFetch(pica_depth_ms, clamp(p0 + ivec2(d.x, -d.y), ivec2(0), maxCoord), 0).r;
            float d3b = texelFetch(pica_depth_ms, clamp(p0 + ivec2(-d.x, d.y), ivec2(0), maxCoord), 0).r;
            sum += AoPairEval((d2a - d0) * depthScale, (d2b - d0) * depthScale, wantConvex) +
                   AoPairEval((d3a - d0) * depthScale, (d3b - d0) * depthScale, wantConvex);
            occ = clamp(sum.x * (1.0 / 3.0), 0.0, 1.0) * farW;
            if (wantConvex) {
                cvx = clamp(sum.y * (1.0 / 3.0), 0.0, 1.0) * farW;
            }
        }
    }

    pica_color = vec4(occ, signedE, cvx, 1.0);
}
