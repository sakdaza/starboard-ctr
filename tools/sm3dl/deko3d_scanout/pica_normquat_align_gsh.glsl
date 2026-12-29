#version 450
// Embedded Deko3D geometry shader that aligns per-triangle pica_normquat
// hemispheres to vertex 0 before rasterizer interpolation, eliminating
// antipodal quaternion dark creases on bump-mapped and uncanonicalized lit
// PICA draws with zero vertex/fragment shader pack changes.
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

layout(location = 0) in vec4 in_primary_color[];
layout(location = 1) in vec2 in_texcoord0[];
layout(location = 2) in vec2 in_texcoord1[];
layout(location = 3) in vec2 in_texcoord2[];
layout(location = 4) in float in_texcoord0_w[];
layout(location = 5) in vec4 in_normquat[];
layout(location = 6) in vec3 in_view[];

layout(location = 0) out vec4 pica_primary_color;
layout(location = 1) out vec2 pica_texcoord0;
layout(location = 2) out vec2 pica_texcoord1;
layout(location = 3) out vec2 pica_texcoord2;
layout(location = 4) out float pica_texcoord0_w;
layout(location = 5) out vec4 pica_normquat;
layout(location = 6) out vec3 pica_view;

void main() {
    vec4 q0 = in_normquat[0];
    vec4 q1 = in_normquat[1];
    vec4 q2 = in_normquat[2];
    q1 *= mix(1.0, -1.0, dot(q0, q1) < 0.0);
    q2 *= mix(1.0, -1.0, dot(q0, q2) < 0.0);

    gl_Position = gl_in[0].gl_Position;
    pica_primary_color = in_primary_color[0];
    pica_texcoord0 = in_texcoord0[0];
    pica_texcoord1 = in_texcoord1[0];
    pica_texcoord2 = in_texcoord2[0];
    pica_texcoord0_w = in_texcoord0_w[0];
    pica_normquat = q0;
    pica_view = in_view[0];
    EmitVertex();

    gl_Position = gl_in[1].gl_Position;
    pica_primary_color = in_primary_color[1];
    pica_texcoord0 = in_texcoord0[1];
    pica_texcoord1 = in_texcoord1[1];
    pica_texcoord2 = in_texcoord2[1];
    pica_texcoord0_w = in_texcoord0_w[1];
    pica_normquat = q1;
    pica_view = in_view[1];
    EmitVertex();

    gl_Position = gl_in[2].gl_Position;
    pica_primary_color = in_primary_color[2];
    pica_texcoord0 = in_texcoord0[2];
    pica_texcoord1 = in_texcoord1[2];
    pica_texcoord2 = in_texcoord2[2];
    pica_texcoord0_w = in_texcoord0_w[2];
    pica_normquat = q2;
    pica_view = in_view[2];
    EmitVertex();

    EndPrimitive();
}
