[[vk::binding(0, 0)]] Texture2D<float4> source_tex;
[[vk::binding(1, 0)]] SamplerState source_sampler;

struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

VsOut vs_main(uint id : SV_VertexID) {
    VsOut o;
    float2 uv = float2((id & 1u) * 2u, (id & 2u));
    o.uv = uv;
    o.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

float4 ps_main(VsOut input) : SV_Target {
    return source_tex.SampleLevel(source_sampler, input.uv, 0.0);
}
