// Gold Wolf native Vulkan performance overlay shader.
// Draws all HUD panels, borders, graphs, icons, and crisp bitmap glyphs in one
// instanced draw call at native output resolution.

struct HudQuad {
    float4 rect; // x0, y0, x1, y1 in native pixels
    float4 uv;   // u0, v0, u1, v1 in atlas UV (u0 < 0 => solid colored rect)
    uint rgba;   // packed R8G8B8A8 (r in bits 0..7, a in bits 24..31)
    uint pad0;
    uint pad1;
    uint pad2;
};

struct PushConstants {
    float2 inv_extent; // (2.0 / width, 2.0 / height)
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

[[vk::binding(0, 0)]]
StructuredBuffer<HudQuad> quads;

[[vk::binding(1, 0)]]
Texture2D<float4> atlas;

[[vk::binding(2, 0)]]
SamplerState atlas_sampler;

struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    float4 col : COLOR0;
    float textured : TEXCOORD1;
};

float4 unpack_rgba(uint c) {
    return float4(
        float(c & 0xffu),
        float((c >> 8u) & 0xffu),
        float((c >> 16u) & 0xffu),
        float((c >> 24u) & 0xffu)
    ) * (1.0 / 255.0);
}

VsOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    HudQuad q = quads[iid];
    // Two triangles per quad: 0,1,2 and 2,1,3 -> corners (0,0),(1,0),(0,1),(1,1)
    static const float2 kCorners[6] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(0.0, 1.0),
        float2(0.0, 1.0),
        float2(1.0, 0.0),
        float2(1.0, 1.0),
    };
    float2 c = kCorners[vid];
    float2 px = lerp(q.rect.xy, q.rect.zw, c);
    float2 ndc = px * pc.inv_extent - 1.0;

    VsOut o;
    o.pos = float4(ndc, 0.0, 1.0);
    o.col = unpack_rgba(q.rgba);
    if (q.uv.x < 0.0) {
        o.uv = float2(0.0, 0.0);
        o.textured = 0.0;
    } else {
        o.uv = lerp(q.uv.xy, q.uv.zw, c);
        o.textured = 1.0;
    }
    return o;
}

float4 ps_main(VsOut inp) : SV_Target0 {
    float4 col = inp.col;
    if (inp.textured > 0.5) {
        col *= atlas.SampleLevel(atlas_sampler, inp.uv, 0.0);
    }
    return col;
}
