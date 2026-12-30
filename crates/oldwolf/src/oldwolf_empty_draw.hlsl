// Test only: a draw that reads its 32 push constants in both stages, as the
// title's translated shaders do.
struct Words {
    uint4 w[8];
};
[[vk::push_constant]] ConstantBuffer<Words> words;

float4 vertex(uint id : SV_VertexID) : SV_Position {
    uint4 s = id;
    for (uint i = 0; i < 8; ++i)
        s ^= words.w[i];
    return float4(s);
}

float4 fragment() : SV_Target0 {
    uint4 s = 0;
    for (uint i = 0; i < 8; ++i)
        s += words.w[i];
    return float4(s);
}
