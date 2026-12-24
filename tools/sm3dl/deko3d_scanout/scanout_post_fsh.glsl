#version 460
// 3D-only "remaster" post pass for deko3d (config/post_grade). One full-screen
// pass that runs where the FXAA pass runs (before the first 2D UI draw, or at
// scanout when the frame has no UI), so the HUD and text are never touched:
//   1. optional FXAA 3.11 edge smoothing (same as scanout_fxaa_fsh.glsl),
//   2. contrast-adaptive sharpening (AMD CAS cross pattern) on non-edge
//      pixels, with the per-channel change limited like Glamarye's
//      max_sharp_diff so 4K pack textures gain detail without halos,
//   3. the filmic grade of the Tonemap.fx stage in HenrikoMagnifico_Ultra_v8
//      (exposure, gamma, saturation) plus a vibrance term and a mid-tone
//      lift that keeps 0 and 1 fixed (stands in for the brightening of his
//      bloom / Fake GI stages without clipping highlights).
// Neighbour taps clamp to [minUv, maxUv] so padded or dynamic-resolution
// targets never bleed outside valid pixels.
layout(binding = 0) uniform sampler2D pica_scanout;
layout(std140, binding = 0) uniform ScanoutParams {
    vec4 pica_params; // x: flip (0/1), y: 0=transpose scanout, 1=in-target identity UV, zw: uv scale
    vec4 pica_offset; // xy: uv offset, zw: min uv clamp
    vec4 pica_clamp;  // xy: max uv clamp, zw: (1/allocW, 1/allocH)
    vec4 pica_post0;  // x: fxaa (0/1), y: sharpen strength [0,1], z: sharpen max change, w: grade (0/1)
    vec4 pica_post1;  // x: exposure multiplier, y: gamma, z: saturation, w: vibrance
    vec4 pica_post2;  // x: mid-tone lift k (c * k / (1 + (k - 1) * c)), 1 = off
};
layout(location = 0) in vec2 pica_uv;
layout(location = 0) out vec4 pica_color;

float Luma(vec3 rgb) {
    return dot(rgb, vec3(0.299, 0.587, 0.114));
}

vec4 SampleClamped(vec2 uv) {
    return texture(pica_scanout, clamp(uv, pica_offset.zw, pica_clamp.xy));
}

vec3 Grade(vec3 c) {
    c = clamp(c * pica_post1.x, 0.0, 1.0);
    c = pow(c, vec3(pica_post1.y));
    // Tonemap.fx saturation: (c + d * s) / (1 + d * s), d = c - mean(c).
    vec3 diff = (c - vec3(dot(c, vec3(1.0 / 3.0)))) * pica_post1.z;
    c = (c + diff) / (vec3(1.0) + diff);
    // Vibrance: lift the saturation of muted colours more than vivid ones.
    float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    float luma = Luma(c);
    c = clamp(mix(vec3(luma), c, 1.0 + pica_post1.w * (1.0 - sat)), 0.0, 1.0);
    float k = pica_post2.x;
    return c * k / (vec3(1.0) + (k - 1.0) * c);
}

void main() {
    vec2 uv = (pica_params.y != 0.0) ? pica_uv : vec2(pica_uv.y, pica_uv.x);
    if (pica_params.x != 0.0) uv.y = 1.0 - uv.y;
    vec2 baseUv = clamp(uv * pica_params.zw + pica_offset.xy, pica_offset.zw, pica_clamp.xy);
    vec2 rcp = pica_clamp.zw;

    vec4 rgbaM = SampleClamped(baseUv);
    vec3 color = rgbaM.rgb;
    if (rcp.x > 0.0 && rcp.y > 0.0) {
        vec3 cN = SampleClamped(baseUv + vec2(0.0, -rcp.y)).rgb;
        vec3 cS = SampleClamped(baseUv + vec2(0.0,  rcp.y)).rgb;
        vec3 cW = SampleClamped(baseUv + vec2(-rcp.x, 0.0)).rgb;
        vec3 cE = SampleClamped(baseUv + vec2( rcp.x, 0.0)).rgb;
        float lumaM = Luma(color);
        float lumaN = Luma(cN);
        float lumaS = Luma(cS);
        float lumaW = Luma(cW);
        float lumaE = Luma(cE);
        float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
        float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
        bool edge = pica_post0.x != 0.0 && (lumaMax - lumaMin) >= max(0.0625, lumaMax * 0.125);
        if (edge) {
            float lumaNW = Luma(SampleClamped(baseUv + vec2(-rcp.x, -rcp.y)).rgb);
            float lumaNE = Luma(SampleClamped(baseUv + vec2( rcp.x, -rcp.y)).rgb);
            float lumaSW = Luma(SampleClamped(baseUv + vec2(-rcp.x,  rcp.y)).rgb);
            float lumaSE = Luma(SampleClamped(baseUv + vec2( rcp.x,  rcp.y)).rgb);
            vec2 dir;
            dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
            dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));
            float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * 0.125), 1.0 / 128.0);
            float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
            dir = clamp(dir * rcpDirMin, vec2(-6.0), vec2(6.0)) * rcp;
            vec3 rgbA = 0.5 * (
                SampleClamped(baseUv + dir * (1.0 / 3.0 - 0.5)).rgb +
                SampleClamped(baseUv + dir * (2.0 / 3.0 - 0.5)).rgb
            );
            vec3 rgbB = rgbA * 0.5 + 0.25 * (
                SampleClamped(baseUv + dir * -0.5).rgb +
                SampleClamped(baseUv + dir *  0.5).rgb
            );
            float lumaB = Luma(rgbB);
            float rangeMin = min(lumaMin, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
            float rangeMax = max(lumaMax, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
            color = (lumaB < rangeMin || lumaB > rangeMax) ? rgbA : rgbB;
        } else if (pica_post0.y > 0.0) {
            vec3 mn = min(color, min(min(cN, cS), min(cW, cE)));
            vec3 mx = max(color, max(max(cN, cS), max(cW, cE)));
            vec3 amp = sqrt(clamp(min(mn, vec3(1.0) - mx) / max(mx, vec3(1.0 / 256.0)), 0.0, 1.0));
            vec3 w = amp * (-1.0 / mix(8.0, 5.0, clamp(pica_post0.y, 0.0, 1.0)));
            vec3 sharp = (color + (cN + cS + cW + cE) * w) / (vec3(1.0) + 4.0 * w);
            color += clamp(sharp - color, -pica_post0.z, pica_post0.z);
        }
    }
    if (pica_post0.w != 0.0) {
        color = Grade(color);
    }
    pica_color = vec4(color, rgbaM.a);
}
