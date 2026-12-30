// The draw commands of many draws in one dispatch: a workgroup per job, where
// `draws` and `elements` take a dispatch per draw and open 16 waves or more
// for a draw that the title left empty.

struct ExpandPush {
    uint64_t jobs;
};

[[vk::push_constant]] ConstantBuffer<ExpandPush> expandPush;

static const uint JOB_BYTES = 80;

[numthreads(64, 1, 1)]
void expand(uint3 workgroup : SV_GroupID, uint lane : SV_GroupIndex) {
    uint64_t job = expandPush.jobs + uint64_t(workgroup.x) * JOB_BYTES;
    uint4 words = vk::RawBufferLoad<uint4>(job + 48, 4);
    uint4 part = vk::RawBufferLoad<uint4>(job + 64, 4); // index, parts, elements, 0
    uint64_t dispatchArgs = vk::RawBufferLoad<uint64_t>(job + 24, 8);
    uint groups = words.x;
    if (dispatchArgs != 0)
        groups = min(vk::RawBufferLoad<uint>(dispatchArgs, 4), groups);
    uint start = part.x * 64 + lane;
    if (start >= groups)
        return;

    uint64_t counts = vk::RawBufferLoad<uint64_t>(job, 8);
    uint64_t list = vk::RawBufferLoad<uint64_t>(job + 8, 8);
    uint64_t draws = vk::RawBufferLoad<uint64_t>(job + 16, 8);
    bool elements = part.z != 0;
    bool listed = list != 0;
    uint meshlets = words.y;
    uint declared = meshlets;
    uint mask = 0xffffffff;
    uint limit = words.w;
    uint base = 0;
    if (elements) {
        uint64_t source = vk::RawBufferLoad<uint64_t>(job + 32, 8);
        uint64_t record = vk::RawBufferLoad<uint64_t>(job + 40, 8);
        declared = vk::RawBufferLoad<uint>(source, 4) & 0x1ffff;
        meshlets = min(declared, meshlets);
        limit = words.z;
        if (listed && record != 0) {
            uint first = vk::RawBufferLoad<uint>(record, 4) & 0x7fff;
            listed = first != 0x7fff;
            base = first * 16;
        }
    } else {
        mask = words.z;
    }

    for (uint group = start; group < groups; group += part.y * 64) {
        uint meshlet = declared != 0 ? group % declared : 0xffffffff;
        if (listed) {
            uint at = base + group;
            uint entry = at < limit ? vk::RawBufferLoad<uint>(list + uint64_t(at) * 4, 4) : 0;
            if (!elements)
                meshlet = at < limit ? entry & mask : 0xffffffff;
            else if (int(entry) >= 0)
                meshlet = entry & 0xffff;
        }
        uint indexCount = 0;
        uint firstIndex = 0;
        if (meshlet < meshlets) {
            indexCount = 3 * vk::RawBufferLoad<uint>(counts + uint64_t(meshlet) * 4, 4);
            firstIndex = 384 * meshlet;
        }
        uint64_t command = draws + uint64_t(group) * 20;
        vk::RawBufferStore<uint4>(command, uint4(indexCount, 1, firstIndex, group * 128), 4);
        vk::RawBufferStore<uint>(command + 16, 0, 4);
    }
}
