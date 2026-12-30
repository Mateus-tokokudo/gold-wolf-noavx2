// The neutral pipeline of PIPE_BREAK, and the pair of pixel shaders of its test.
struct Place {
    float4 at; // xy: offset
};
[[vk::push_constant]] ConstantBuffer<Place> place;

// Three vertices in one point outside the view: nothing is ever drawn.
float4 neutral() : SV_Position {
    return float4(4, 4, 0, 1);
}

float4 cover(uint id : SV_VertexID) : SV_Position {
    return float4(float2(id & 1, id >> 1) * 4 - 1 + place.at.xy, 0.5, 1);
}

struct Five {
    float4 c0 : SV_Target0;
    float4 c1 : SV_Target1;
    float4 c2 : SV_Target2;
    float4 c3 : SV_Target3;
    float4 c4 : SV_Target4;
};

Five fill(float4 at, float k) {
    Five o;
    o.c0 = float4(k, frac(at.x * 0.01), 0.5, 0.1);
    o.c1 = float4(0.25, k, 0.5, 1);
    o.c2 = float4(0.5, 0.5, k, 1);
    o.c3 = float4(k, k, k, 1);
    o.c4 = float4(k, k, 0, 0);
    return o;
}

Five road(float4 at : SV_Position) {
    return fill(at, 0.75);
}

Five grass(float4 at : SV_Position) {
    Five o = fill(at, 0.25);
    o.c1.x += frac(at.y * 0.02) * 0.1;
    return o;
}
