#version 450

layout(location = 0) in vec3 in_position_local;
layout(location = 1) in vec3 in_color_rgb;

// SDL3 GPU SPIR-V convention: vertex uniform buffers MUST use set = 1.
layout(set = 1, binding = 0) uniform TransformUniforms {
    mat4 mvp_matrix;
} u_transform;

layout(location = 0) out vec3 out_color_rgb;

void main()
{
    gl_Position = u_transform.mvp_matrix * vec4(in_position_local, 1.0);
    out_color_rgb = in_color_rgb;
}
