// A single staging slot is shared by all candidates in a submission. Offset
// 0 holds the copy dispatch, 12 the selected job, 16 the original args.
struct Capture {
    uint64_t scratch;
    uint64_t staging;
    uint64_t header;
    uint64_t commands;
    uint poolEnd;
    uint maxGroups;
    uint job;
    uint indirect;
};
[[vk::push_constant]] ConstantBuffer<Capture> capture;

// The host checks the 00650 layout before invoking either entry point.
static const uint vertexBytes = 129 * 128;
static const uint indexBytes = 128 * 12;
static const uint commandBytes = 20;
static const uint outputStart = 32;

groupshared uint hasDraw;

uint64_t load64(uint64_t addr) {
    uint2 v = vk::RawBufferLoad<uint2>(addr, 4);
    return uint64_t(v.x) | (uint64_t(v.y) << 32);
}

[numthreads(64, 1, 1)]
void select_mesh(uint lane : SV_GroupIndex) {
    if (lane == 0) {
        vk::RawBufferStore<uint3>(capture.staging, uint3(0, 1, 1), 4);
        hasDraw = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    bool active = vk::RawBufferLoad<uint>(capture.staging + 12, 4) == 0;
    uint groups = active ? vk::RawBufferLoad<uint>(capture.header, 4) : 0;
    active = active && groups > 0 && groups <= capture.maxGroups;
    uint64_t commands = 0;
    uint64_t end = capture.scratch + uint64_t(capture.poolEnd);
    if (active) {
        uint64_t vertices = load64(capture.header + 16);
        uint64_t indices = load64(capture.header + 24);
        commands = load64(capture.header + 32);
        uint cmdBytes = groups * commandBytes;
        uint vtxBytes = groups * vertexBytes;
        uint idxBytes = groups * indexBytes;
        active = commands == capture.commands && commands <= end - uint64_t(cmdBytes) &&
            vertices >= commands + uint64_t(cmdBytes) && vertices <= end - uint64_t(vtxBytes) &&
            indices == vertices + uint64_t(vtxBytes) && indices <= end - uint64_t(idxBytes) &&
            (vertices & 15) == 0 &&
            ((indices - capture.scratch) >> 2) == uint64_t(vk::RawBufferLoad<uint>(capture.header + 12, 4));
    }
    if (active) {
        for (uint i = lane; i < groups; i += 64) {
            uint2 draw = vk::RawBufferLoad<uint2>(commands + uint64_t(i * commandBytes), 4);
            if (draw.x > 0 && draw.y > 0)
                InterlockedOr(hasDraw, 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (active && lane == 0 && hasDraw != 0) {
        if (capture.indirect != 0) {
            uint3 args = vk::RawBufferLoad<uint3>(end, 4);
            vk::RawBufferStore<uint3>(capture.staging + 16, args, 4);
        }
        vk::RawBufferStore<uint>(capture.staging + 12, capture.job, 4);
        vk::RawBufferStore<uint>(capture.staging, groups, 4);
        vk::RawBufferStore<uint>(capture.staging + 28, groups, 4);
    }
}

[numthreads(64, 1, 1)]
void copy_mesh(uint lane : SV_GroupIndex, uint3 id : SV_GroupID) {
    uint groups = vk::RawBufferLoad<uint>(capture.staging + 28, 4);
    uint64_t vertices = load64(capture.header + 16);
    uint64_t indices = load64(capture.header + 24);
    uint first = vk::RawBufferLoad<uint>(capture.header + 12, 4);
    uint64_t dst = capture.staging + outputStart;
    if (lane < 5) {
        uint offset = id.x * commandBytes + lane * 4;
        uint word = vk::RawBufferLoad<uint>(capture.commands + uint64_t(offset), 4);
        if (lane == 2 && vk::RawBufferLoad<uint>(capture.commands + uint64_t(id.x * commandBytes), 4) != 0)
            word -= first;
        vk::RawBufferStore<uint>(dst + uint64_t(offset), word, 4);
    }
    dst += uint64_t(groups * commandBytes);
    for (uint v = 16 * lane; v < vertexBytes; v += 16 * 64) {
        uint offset = id.x * vertexBytes + v;
        vk::RawBufferStore<uint4>(dst + uint64_t(offset), vk::RawBufferLoad<uint4>(vertices + uint64_t(offset), 16), 4);
    }
    dst += uint64_t(groups * vertexBytes);
    for (uint i = 16 * lane; i < indexBytes; i += 16 * 64) {
        uint offset = id.x * indexBytes + i;
        vk::RawBufferStore<uint4>(dst + uint64_t(offset), vk::RawBufferLoad<uint4>(indices + uint64_t(offset), 16), 4);
    }
}
