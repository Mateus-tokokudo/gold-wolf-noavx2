// Writes one plane of a depth image from a buffer by drawing (depth_write.rs).
struct Plane {
    uint64_t source;
    int2 origin;
    uint row;
    uint texel;
};

[[vk::push_constant]] ConstantBuffer<Plane> plane;

float4 vs_main(uint id : SV_VertexID) : SV_Position {
    return float4((id & 1u) * 4.0 - 1.0, (id & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

uint load(float4 position) {
    uint2 at = uint2(int2(position.xy) - plane.origin);
    uint64_t address = plane.source + uint64_t(at.y) * plane.row + at.x * plane.texel;
    uint low = uint(address & 3);
    return vk::RawBufferLoad<uint>(address - low, 4) >> (low * 8);
}

float ps_depth(float4 position : SV_Position) : SV_Depth {
    uint value = load(position);
    return plane.texel == 2 ? (value & 0xffff) / 65535.0 : asfloat(value);
}

uint ps_stencil(float4 position : SV_Position) : SV_StencilRef {
    return load(position) & 0xff;
}
