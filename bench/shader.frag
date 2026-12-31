#version 450

layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;

layout(std140, binding = 0) uniform FrameUBO {
    float time;
    float aspect;
    uint  iters;
    uint  frameIndex;
} ubo;

// Heavy volumetric + raymarched 3D fractal/gyroid scene where `ubo.iters` cleanly controls GPU load!
float mapScene(vec3 p, float t) {
    vec3 q = p;
    float c = cos(t * 0.35), s = sin(t * 0.35);
    q.xz = mat2(c, -s, s, c) * q.xz;
    vec3 rep = mod(q + 1.6, 3.2) - 1.6;
    float sphere = length(rep) - 0.65;
    float gyroid = dot(sin(q * 2.5), cos(q.yzx * 2.5)) * 0.17;
    return max(sphere, -gyroid);
}

void main() {
    vec2 uv = (vUV * 2.0 - 1.0);
    uv.x *= ubo.aspect;
    float t = ubo.time;

    vec3 ro = vec3(sin(t * 0.4) * 2.8, cos(t * 0.27) * 1.2, t * 1.5);
    vec3 rd = normalize(vec3(uv, 1.35));

    // Fixed-step volumetric raymarch + surface glow (guarantees uniform, predictable GPU fragment load!)
    vec3 accum = vec3(0.0);
    float dist = 0.2;
    uint steps = clamp(ubo.iters, 16u, 2048u);
    float stepScale = 28.0 / float(steps);

    for (uint i = 0u; i < steps; ++i) {
        vec3 p = ro + rd * dist;
        float d = mapScene(p, t);
        float glow = exp(-abs(d) * 9.0);
        vec3 tint = 0.5 + 0.5 * cos(vec3(0.0, 2.1, 4.2) + p * 0.45 + float(i) * 0.015 + t * 0.25);
        accum += tint * glow * (stepScale * 0.14);
        dist += max(abs(d) * 0.35, stepScale * 0.55);
    }

    vec3 col = 1.0 - exp(-accum * 1.6);
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
