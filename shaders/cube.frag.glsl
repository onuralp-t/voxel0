#version 450

layout(location = 0) in vec3 in_color_rgb;
layout(location = 0) out vec4 out_color_rgba;

void main()
{
    out_color_rgba = vec4(in_color_rgb, 1.0);
}
