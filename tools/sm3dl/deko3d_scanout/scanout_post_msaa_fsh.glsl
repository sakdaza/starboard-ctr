#version 460
// Fused 2x MSAA resolve + 3D remaster post pass for deko3d (no Bloom, no EdgeAA/FXAA).
// Reads 2x MSAA color (binding 0, sampler2DMS) and writes directly into 1x target.ColorView,
// eliminating the standalone MSAA color resolve pass, the FxaaAlt render target allocation/swap,
// and (paired with scanout_ao_msaa_fsh.glsl) the standalone Z24S8 MSAA depth resolve pass.
//
// Reuses PicaScanoutPostParams verbatim:
//   pica_post10.zw = max valid pixel coordinate (contentW - 1, contentH - 1).
//
// uam safety invariants:
// - Zero early return statements inside main() (single pica_color write + single EXIT).
// - No TLD4S / textureGather, 0 B scratch, <= 12,288 B Maxwell code size.
layout(binding = 0) uniform sampler2DMS pica_color_ms;
layout(binding = 2) uniform sampler2DMS pica_depth_ms;
layout(binding = 3) uniform sampler2D pica_ao;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params;
    vec4 pica_offset;
    vec4 pica_clamp;
    vec4 pica_post0;  // x: fxaa (unused), y: sharpen strength [0,1], z: sharpen max change, w: grade (0/1)
    vec4 pica_post1;  // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_post2;  // x: mid-tone lift k, y: bloom mix (unused), z: lightroom (0/1), w: AO distance fade
    vec4 pica_lr_hue[2];
    vec4 pica_lr_sat[2];
    vec4 pica_post3;  // xyz: fake GI (unused), w: debug view (0 off, 1 AO, 2 depth)
    vec4 pica_post4;  // x: AO strength (0 = off), y: bilateral 1/tolRel, z: max relative depth gap, w: AO light reduce
    vec4 pica_post5;  // xy: half-res AO content scale (0.5*contentW, 0.5*contentH), z: far depth pivot, w: depth sign
    vec4 pica_post6;  // xy: unused here, zw: (1/aoAllocW, 1/aoAllocH)
    vec4 pica_post7;  // bloom sub-rect (unused)
    vec4 pica_post8;  // x: precomputed CAS peak, y: unused, z: AO far invSpan, w: AO farLo
    vec4 pica_post9;  // x: unused, y: AO convex shine (0 = off), z: CAS far depth attenuation, w: CAS far depth ref
    vec4 pica_post10; // xy: unused, zw: max valid pixel coord (contentW - 1, contentH - 1)
};
layout(location = 0) out vec4 pica_color;

vec4 Resolve2(ivec2 q) {
    return 0.5 * (texelFetch(pica_color_ms, q, 0) + texelFetch(pica_color_ms, q, 1));
}

vec3 CasRgb(vec3 c, vec3 n, vec3 s, vec3 w0, vec3 e, vec3 mn, vec3 mx) {
    vec3 span = mx - mn;
    if (max(span.r, max(span.g, span.b)) <= 0.0) {
        return vec3(0.0);
    }
    vec3 amp = sqrt(clamp(min(mn, vec3(1.0) - mx) / max(mx, vec3(1.0 / 256.0)), vec3(0.0), vec3(1.0)));
    vec3 wt = amp * pica_post8.x;
    vec3 delta = ((n + s + w0 + e - 4.0 * c) * wt) / (vec3(1.0) + 4.0 * wt);
    return clamp(delta, vec3(-pica_post0.z), vec3(pica_post0.z));
}

float Luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

vec3 Grade(vec3 c) {
    c = clamp(c * pica_post1.x, 0.0, 1.0);
    if (pica_post1.y != 1.0) {
        c = pow(c, vec3(pica_post1.y));
    }
    if (pica_post1.z != 0.0) {
        vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_post1.z;
        c = (c + diff) / (vec3(1.0) + diff);
    }
    if (pica_post1.w != 0.0) {
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float luma = Luma(c);
        c = clamp(c + (c - vec3(luma)) * (pica_post1.w * (1.0 - sat)), 0.0, 1.0);
    }
    float k = pica_post2.x;
    if (k != 1.0) {
        c = (c * k) / (vec3(1.0) + (k - 1.0) * c);
    }
    return c;
}

vec3 HueUnitOffset(float h) {
    float h6 = h * 6.0;
    return clamp(vec3(abs(h6 - 3.0) - 1.0, 2.0 - abs(h6 - 2.0), 2.0 - abs(h6 - 4.0)), 0.0, 1.0) - 0.5;
}

vec3 Lightroom(vec3 c) {
    vec4 p = (c.g < c.b) ? vec4(c.bg, -1.0, 2.0 / 3.0) : vec4(c.gb, 0.0, -1.0 / 3.0);
    vec4 q = (c.r < p.x) ? vec4(p.xyw, c.r) : vec4(c.r, p.yzx);
    float chroma = q.x - min(q.w, q.y);
    if (chroma <= 1.0e-4) {
        return c;
    }
    float h = abs((q.w - q.y) / (6.0 * chroma + 1e-6) + q.z);
    float l = q.x - chroma * 0.5;
    float cRange = 1.0 - abs(l * 2.0 - 1.0);
    float x = (h < 2.0 / 12.0) ? (h * 12.0) : (h * 6.0 + 1.0);
    float seg = min(floor(x), 6.0);
    float t = clamp(x - seg, 0.0, 1.0);

    bool hiA = seg >= 4.0;
    float fa = hiA ? (seg - 4.0) : seg;
    vec4 laneA = clamp(vec4(1.0) - abs(vec4(fa) - vec4(0.0, 1.0, 2.0, 3.0)), 0.0, 1.0);
    float ha = dot(hiA ? pica_lr_hue[1] : pica_lr_hue[0], laneA);
    float sa = dot(hiA ? pica_lr_sat[1] : pica_lr_sat[0], laneA);
    vec3 ca = HueUnitOffset(ha) * min(chroma * sa, cRange);

    vec4 laneB = laneA.wxyz;
    bool hiB = seg >= 3.0;
    float hb = dot(hiB ? pica_lr_hue[1] : pica_lr_hue[0], laneB);
    float sb = dot(hiB ? pica_lr_sat[1] : pica_lr_sat[0], laneB);
    vec3 cb = HueUnitOffset(hb) * min(chroma * sb, cRange);

    return mix(ca, cb, t) + l;
}

vec2 BilateralAo(float d0, vec2 pixelPos) {
    float signedE0 = (d0 - pica_post5.z) * pica_post5.w;
    float e0 = abs(signedE0);
    if (pica_post8.z > 0.0 && e0 <= pica_post8.w) {
        return vec2(0.0);
    }
    vec2 halfContent = pica_post5.xy;
    vec2 maxIdx = max(vec2(0.0), floor(halfContent + 0.5) - 2.0);
    vec2 tc = pixelPos * 0.5;
    vec2 i0 = clamp(floor(tc), vec2(0.0), maxIdx);
    vec2 f = clamp(tc - i0, vec2(0.0), vec2(1.0));

    vec2 uv00 = (i0 + vec2(0.5, 0.5)) * pica_post6.zw;
    vec2 uv11 = uv00 + pica_post6.zw;
    vec3 t01 = texture(pica_ao, vec2(uv00.x, uv11.y)).rgb;
    vec3 t11 = texture(pica_ao, uv11).rgb;
    vec3 t10 = texture(pica_ao, vec2(uv11.x, uv00.y)).rgb;
    vec3 t00 = texture(pica_ao, uv00).rgb;
    vec4 occs = vec4(t01.r, t11.r, t10.r, t00.r);
    vec4 es = vec4(t01.g, t11.g, t10.g, t00.g);
    vec4 cvxs = vec4(t01.b, t11.b, t10.b, t00.b);

    vec2 f1 = vec2(1.0) - f;
    vec4 spatialW = vec4(f1.x * f.y, f.x * f.y, f.x * f1.y, f1.x * f1.y);
    float invTol = pica_post4.y / max(e0, 1.0e-6);
    vec4 diff = abs(es - vec4(signedE0));
    vec4 u = clamp(vec4(1.0) - diff * invTol, vec4(0.0), vec4(1.0));
    vec4 w = spatialW * (u * u);
    float wSum = dot(w, vec4(1.0));
    if (wSum > 1.0e-4) {
        return vec2(dot(occs, w), dot(cvxs, w)) / wSum;
    }
    float minDiff = min(min(diff.x, diff.y), min(diff.z, diff.w));
    if (minDiff * invTol >= 2.0) {
        return vec2(0.0);
    }
    vec4 best = vec4(equal(diff, vec4(minDiff)));
    float bestCount = max(dot(best, vec4(1.0)), 1.0);
    return vec2(dot(occs, best), dot(cvxs, best)) / bestCount;
}

void main() {
    ivec2 maxCoord = ivec2(pica_post10.zw);
    ivec2 p = min(ivec2(gl_FragCoord.xy), maxCoord);

    vec4 rgbaM = Resolve2(p);
    vec3 color = rgbaM.rgb;
    float centerDepth = -1.0;

    if (pica_post0.y > 0.0) {
        vec3 cN = Resolve2(ivec2(p.x, max(p.y - 1, 0))).rgb;
        vec3 cS = Resolve2(ivec2(p.x, min(p.y + 1, maxCoord.y))).rgb;
        vec3 cW = Resolve2(ivec2(max(p.x - 1, 0), p.y)).rgb;
        vec3 cE = Resolve2(ivec2(min(p.x + 1, maxCoord.x), p.y)).rgb;
        vec3 rgbMin = min(color, min(min(cN, cS), min(cW, cE)));
        vec3 rgbMax = max(color, max(max(cN, cS), max(cW, cE)));
        vec3 casDelta = CasRgb(color, cN, cS, cW, cE, rgbMin, rgbMax);
        if (pica_post9.z > 0.0) {
            centerDepth = texelFetch(pica_depth_ms, p, 0).r;
            float centerE0 = abs((centerDepth - pica_post5.z) * pica_post5.w);
            float nt = clamp(centerE0 / max(pica_post9.w, 1.0e-6) - 0.2, 0.0, 1.0);
            float nearW = nt * nt * (3.0 - 2.0 * nt);
            casDelta *= (1.0 - pica_post9.z * (1.0 - nearW));
        }
        color += casDelta;
    }

    if (pica_post0.w != 0.0) {
        color = Grade(color);
    }

    bool debugOverride = false;
    vec3 debugRgb = vec3(0.0);
    bool wantAoPass = pica_post4.x > 0.0 || pica_post9.y > 0.0;
    if (wantAoPass) {
        float d0 = (centerDepth >= 0.0) ? centerDepth : texelFetch(pica_depth_ms, p, 0).r;
        if (pica_post3.w == 2.0) {
            debugOverride = true;
            debugRgb = vec3(d0, fract(d0 * 32.0), clamp(abs(d0 - pica_post5.z) * 16.0, 0.0, 1.0));
        } else {
            vec2 aoVal = BilateralAo(d0, vec2(p));
            if (pica_post3.w == 1.0) {
                debugOverride = true;
                debugRgb = vec3(1.0 - aoVal.x);
            } else {
                color = clamp(color, 0.0, 1.0);
                float aoLuma = Luma(color);
                if (pica_post4.x > 0.0 && aoVal.x > 0.0) {
                    float ao = pica_post4.x * aoVal.x * (1.0 - pica_post4.w * aoLuma);
                    color *= 1.0 - clamp(ao, 0.0, 1.0);
                }
                if (pica_post9.y > 0.0 && aoVal.y > 0.0) {
                    float lumaGuard = clamp(aoLuma * 4.0, 0.0, 1.0) * (1.0 - 0.5 * aoLuma);
                    color = clamp(color * (1.0 + pica_post9.y * aoVal.y * lumaGuard), 0.0, 1.0);
                }
            }
        }
    }

    if (!debugOverride && pica_post2.z != 0.0) {
        color = Lightroom(clamp(color, 0.0, 1.0));
    }

    pica_color = vec4(debugOverride ? debugRgb : color, rgbaM.a);
}
