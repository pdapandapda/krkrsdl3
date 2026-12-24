#version 450
// universal 转场（rule 图 + vague 羽化）：
//   opa = clamp(255 - (rule - (phase-vague)) * 255 / vague, 0, 255)
//   rule < phase-vague -> 255(全取 src2)；rule >= phase -> 0(全取 src1)
//   dst = mix(src1, src2, opa / 256)   （与 CPU TVPUnivTransBlend 一致）
layout(location = 0) in vec2 texCoord;
layout(location = 0) out vec4 FragColor;
layout(set = 0, binding = 0) uniform sampler2D src1Texture;
layout(set = 1, binding = 0) uniform sampler2D src2Texture;
layout(set = 2, binding = 0) uniform sampler2D ruleTexture;
layout(push_constant) uniform PushConstants {
    float phase; // 0..255+vague
    float vague; // 羽化半径（像素/规则值）
    float pad0;
    float pad1;
} pc;
void main()
{
    vec4 a = texture(src1Texture, texCoord);
    vec4 b = texture(src2Texture, texCoord);
    float r = texture(ruleTexture, texCoord).r * 255.0;
    float pmax = pc.phase;
    float p = pc.phase - pc.vague;
    float opa;
    if (r < p)
        opa = 255.0;
    else if (r >= pmax)
        opa = 0.0;
    else
        opa = clamp(255.0 - (r - p) * 255.0 / max(pc.vague, 1.0), 0.0, 255.0);
    FragColor = mix(a, b, opa / 256.0);
}
