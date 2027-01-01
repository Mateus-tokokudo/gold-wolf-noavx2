// Direct tiled image-to-depth/stencil draw & depth/stencil-to-alias copy
// (`DEPTH_UAV_DIRECT`): avoids the linear staging buffer round-trip.
struct CopyPush {
    int2 xy;
    uint layer;
    uint is_16bit;
};

[[vk::push_constant]] ConstantBuffer<CopyPush> push;
[[vk::binding(0, 0)]] Texture2DArray<uint4> src_u;
[[vk::binding(1, 0)]] Texture2DArray<float4> src_f;
[[vk::binding(2, 0)]] RWTexture2DArray<uint> dst_u;

float ps_depth_img(float4 position : SV_Position) : SV_Depth {
    int2 p = int2(position.xy) - push.xy;
    uint v = src_u.Load(int4(p, push.layer, 0)).x;
    return push.is_16bit != 0 ? (v & 0xffffu) / 65535.0 : asfloat(v);
}

uint ps_stencil_img(float4 position : SV_Position) : SV_StencilRef {
    int2 p = int2(position.xy) - push.xy;
    return src_u.Load(int4(p, push.layer, 0)).x & 0xffu;
}

[numthreads(8, 8, 1)]
void cs_depth_to_alias(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uint(push.xy.x) || tid.y >= uint(push.xy.y)) return;
    uint layer = tid.z + push.layer;
    float d = src_f.Load(int4(tid.xy, layer, 0)).x;
    uint v = push.is_16bit != 0 ? uint(round(saturate(d) * 65535.0)) : asuint(d);
    dst_u[uint3(tid.xy, layer)] = v;
}

[numthreads(8, 8, 1)]
void cs_stencil_to_alias(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= uint(push.xy.x) || tid.y >= uint(push.xy.y)) return;
    uint layer = tid.z + push.layer;
    uint s = src_u.Load(int4(tid.xy, layer, 0)).x & 0xffu;
    dst_u[uint3(tid.xy, layer)] = s;
}
