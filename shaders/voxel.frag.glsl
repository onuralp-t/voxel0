#version 450

layout(location = 0) in vec2 in_uv;
layout(location = 1) in float in_shade;

// SDL3 GPU SPIR-V convention: fragment sampled textures MUST use set = 2.
layout(set = 2, binding = 0) uniform sampler2D u_block_atlas;

layout(location = 0) out vec4 out_color_rgba;

void main()
{
    vec4 texel = texture(u_block_atlas, in_uv);
    out_color_rgba = vec4(texel.rgb * in_shade, texel.a);
}
