#version 450

layout(location = 0) in vec3 in_position_world;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in float in_shade;

layout(set = 1, binding = 0) uniform TransformUniforms {
    mat4 mvp_matrix;
} u_transform;

layout(location = 0) out vec2 out_uv;
layout(location = 1) out float out_shade;

void main()
{
    gl_Position = u_transform.mvp_matrix * vec4(in_position_world, 1.0);
    out_uv = in_uv;
    out_shade = in_shade;
}
