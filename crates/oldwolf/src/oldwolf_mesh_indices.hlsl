struct DecodeJob {
    uint64_t source;
    uint64_t indices;
    uint64_t counts;
    uint64_t directDraws;
    uint sourceBytes;
    uint meshlets;
};

[[vk::push_constant]] ConstantBuffer<DecodeJob> decodeJob;

// Four RGB-sized index triples fit in three dwords. Each invocation owns
// those dwords, so neither byte stores nor read-modify-write is needed.
uint decodeTriangle(uint word, uint vertices) {
    uint a = word & 127;
    uint b = (word >> 7) & 127;
    uint c = (word >> 14) & 127;
    if (max(a, max(b, c)) >= vertices)
        return 0;
    return a | (b << 8) | (c << 16);
}

[numthreads(32, 2, 1)]
void decode(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID) {
    uint meshlet = group.x * 2 + lane.y;
    if (meshlet >= decodeJob.meshlets)
        return;

    uint vertices = 0;
    uint triangles = 0;
    uint64_t indexBase = 0;
    uint64_t header = uint64_t(meshlet) * 16 + 12;
    if (decodeJob.sourceBytes >= 4 && header + 8 <= decodeJob.sourceBytes) {
        uint arena = vk::RawBufferLoad<uint>(decodeJob.source, 4);
        uint declared = arena & 0x1ffff;
        if (meshlet < declared) {
            uint2 packed = vk::RawBufferLoad<uint2>(decodeJob.source + header, 4);
            vertices = (packed.x & 127) + 1;
            uint count = ((packed.x >> 7) & 127) + 1;
            uint firstIndex = ((packed.x << 1) & 0x10000) | (packed.y >> 16);
            indexBase = (((arena << 4) & 0x1ffff0) | 12) + uint64_t(firstIndex) * 4;
            if (indexBase + count * 4 <= decodeJob.sourceBytes)
                triangles = count;
        }
    }
    if (lane.x == 0) {
        vk::RawBufferStore<uint>(decodeJob.counts + uint64_t(meshlet) * 4, triangles, 4);
        if (decodeJob.directDraws != 0) {
            uint64_t cmd = decodeJob.directDraws + uint64_t(meshlet) * 20;
            vk::RawBufferStore<uint4>(cmd, uint4(triangles * 3, 1, meshlet * 384, meshlet * 128), 4);
            vk::RawBufferStore<uint>(cmd + 16, 0, 4);
        }
    }

    uint first = lane.x * 4;
    if (first >= triangles)
        return;
    uint64_t input = decodeJob.source + indexBase + first * 4;
    uint4 words = 0;
    uint left = triangles - first;
    if (left >= 4) {
        words = vk::RawBufferLoad<uint4>(input, 4);
    } else {
        words.x = vk::RawBufferLoad<uint>(input, 4);
        if (left > 1)
            words.y = vk::RawBufferLoad<uint>(input + 4, 4);
        if (left > 2)
            words.z = vk::RawBufferLoad<uint>(input + 8, 4);
    }
    uint a = decodeTriangle(words.x, vertices);
    uint b = decodeTriangle(words.y, vertices);
    uint c = decodeTriangle(words.z, vertices);
    uint d = decodeTriangle(words.w, vertices);
    uint3 output = uint3(a | (b << 24), (b >> 8) | (c << 16), (c >> 16) | (d << 8));
    vk::RawBufferStore<uint3>(decodeJob.indices + uint64_t(meshlet) * 384 + lane.x * 12, output, 4);
}
