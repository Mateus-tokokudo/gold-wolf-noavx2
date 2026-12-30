float4 vertex(uint vertexId : SV_VertexID) : SV_Position {
    uint group = vertexId / 128;
    uint local = vertexId % 128;
    uint corner = local % 3;
    float x = corner == 0 ? -0.98 : (corner == 1 ? -0.36 : -0.67);
    float y = corner == 2 ? 0.7 : -0.7;
    float z = local < 3 ? 0.25 : (local < 6 ? 0.75 : -0.25);
    return float4(x + 0.67 * group, y, z, 1);
}

uint fragment(uint primitiveId : SV_PrimitiveID) : SV_Target0 {
    return primitiveId + 1;
}
