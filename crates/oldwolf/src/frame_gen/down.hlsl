#define RS "RootConstants(num32BitConstants=4, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float inv_w;
    float inv_h;
    float pad0;
    float pad1;
};
Texture2D<float4> src_tex : register(t0);
SamplerState lin : register(s0);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
float2 rgb_to_yc(float3 c) {
    float y = dot(c, float3(0.299, 0.587, 0.114));
    float ch = saturate(0.5 + 0.5 * (c.r - c.b));
    return float2(y, ch);
}
[RootSignature(RS)]
float2 down_rgb_ps(V v) : SV_Target {
    float2 h = float2(0.5 * inv_w, 0.5 * inv_h);
    float3 c0 = src_tex.SampleLevel(lin, v.uv + float2(-h.x, -h.y), 0).rgb;
    float3 c1 = src_tex.SampleLevel(lin, v.uv + float2( h.x, -h.y), 0).rgb;
    float3 c2 = src_tex.SampleLevel(lin, v.uv + float2(-h.x,  h.y), 0).rgb;
    float3 c3 = src_tex.SampleLevel(lin, v.uv + float2( h.x,  h.y), 0).rgb;
    return rgb_to_yc((c0 + c1 + c2 + c3) * 0.25);
}
[RootSignature(RS)]
float2 down_pyr_ps(V v) : SV_Target {
    float2 h = float2(0.5 * inv_w, 0.5 * inv_h);
    float2 c0 = src_tex.SampleLevel(lin, v.uv + float2(-h.x, -h.y), 0).xy;
    float2 c1 = src_tex.SampleLevel(lin, v.uv + float2( h.x, -h.y), 0).xy;
    float2 c2 = src_tex.SampleLevel(lin, v.uv + float2(-h.x,  h.y), 0).xy;
    float2 c3 = src_tex.SampleLevel(lin, v.uv + float2( h.x,  h.y), 0).xy;
    return (c0 + c1 + c2 + c3) * 0.25;
}
