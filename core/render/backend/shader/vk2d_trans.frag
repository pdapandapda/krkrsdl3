#version 450
// crossfade 转场：dst = mix(src1, src2, phase)（逐通道线性插值，含 alpha）。
// 对应 CPU 的 ConstAlphaBlend_SD：dest = src1 + ((src2 - src1) * phase_byte >> 8)。
layout(location = 0) in vec2 texCoord;
layout(location = 0) out vec4 FragColor;
layout(set = 0, binding = 0) uniform sampler2D src1Texture;
layout(set = 1, binding = 0) uniform sampler2D src2Texture;
layout(push_constant) uniform PushConstants {
    float phase; // 0..1
    float pad0;
    float pad1;
    float pad2;
} pc;
void main()
{
    vec4 a = texture(src1Texture, texCoord);
    vec4 b = texture(src2Texture, texCoord);
    FragColor = mix(a, b, clamp(pc.phase, 0.0, 1.0));
}
