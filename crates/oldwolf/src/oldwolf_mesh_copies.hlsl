// Draw commands for meshes whose groups are not simply their meshlets: groups
// that hold several copies of one small meshlet, and groups that wrap around
// the meshlets. Both depend on the mesh alone, so `copies` writes them once
// per mesh, not per draw. Only a list of elements needs `elements`.

struct CopiesJob {
    uint64_t source;
    uint64_t indices;
    uint64_t counts;
    uint64_t draws;
    uint sourceBytes;
    uint groups;
    uint shift;
    uint meshlets;
};

[[vk::push_constant]] ConstantBuffer<CopiesJob> copiesJob;

// VkDrawIndexedIndirectCommand. A fixed 128-vertex range gives the vertex
// shader the original group and lane from VertexIndex.
void command(uint64_t draws, uint group, uint indexCount, uint firstIndex) {
    uint64_t at = draws + uint64_t(group) * 20;
    vk::RawBufferStore<uint4>(at, uint4(indexCount, 1, firstIndex, group * 128), 4);
    vk::RawBufferStore<uint>(at + 16, 0, 4);
}


// Vertices, triangles (0 if they leave the buffer) and the byte offset of the
// triangles of a meshlet.
uint3 meshletHeader(uint64_t source, uint sourceBytes, uint arena, uint meshlet) {
    uint64_t header = uint64_t(meshlet) * 16 + 12;
    if (header + 8 > sourceBytes)
        return 0;
    uint2 packed = vk::RawBufferLoad<uint2>(source + header, 4);
    uint vertices = (packed.x & 127) + 1;
    uint triangles = ((packed.x >> 7) & 127) + 1;
    uint firstTriangle = ((packed.x << 1) & 0x10000) | (packed.y >> 16);
    uint base = (((arena << 4) & 0x1ffff0) | 12) + firstTriangle * 4;
    return uint3(vertices, base + triangles * 4 <= sourceBytes ? triangles : 0, base);
}

// One triangle of one copy, as three index bytes.
uint copyTriangle(uint3 header, uint shift, uint triangleIndex) {
    if (triangleIndex >= header.y << shift)
        return 0;
    uint copy = triangleIndex / header.y;
    uint word = vk::RawBufferLoad<uint>(copiesJob.source + header.z + (triangleIndex - copy * header.y) * 4, 4);
    uint3 corner = uint3(word, word >> 7, word >> 14) & 127;
    if (any(corner >= header.x))
        return 0;
    corner += copy * header.x;
    return corner.x | (corner.y << 8) | (corner.z << 16);
}

[numthreads(32, 1, 1)]
void copies(uint3 thread : SV_DispatchThreadID) {
    uint group = thread.x;
    uint shift = copiesJob.shift;
    uint arena = vk::RawBufferLoad<uint>(copiesJob.source, 4);
    uint declared = arena & 0x1ffff;
    // Copies are of the only meshlet. Anything else would draw wrong ones.
    bool usable = shift == 0 ? declared != 0 : declared == 1;
    uint meshlet = usable && shift == 0 ? group % declared : 0;
    uint3 header = 0;
    if (usable && meshlet < copiesJob.meshlets)
        header = meshletHeader(copiesJob.source, copiesJob.sourceBytes, arena, meshlet);
    if (((header.x << shift) > 128) || ((header.y << shift) > 128))
        header = 0;
    if (group < copiesJob.groups)
        command(copiesJob.draws, group, 3 * (header.y << shift), 384 * meshlet);
    if (shift == 0 || group >= 32)
        return;
    if (group == 0)
        vk::RawBufferStore<uint>(copiesJob.counts, header.y << shift, 4);
    uint first = group * 4;
    uint a = copyTriangle(header, shift, first);
    uint b = copyTriangle(header, shift, first + 1);
    uint c = copyTriangle(header, shift, first + 2);
    uint d = copyTriangle(header, shift, first + 3);
    uint3 output = uint3(a | (b << 24), (b >> 8) | (c << 16), (c >> 16) | (d << 8));
    vk::RawBufferStore<uint3>(copiesJob.indices + group * 12, output, 4);
}
