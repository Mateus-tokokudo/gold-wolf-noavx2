// The draw commands of one draw whose groups take their meshlets from a list
// of elements: an entry's low half names the meshlet, and a negative entry,
// or no list, leaves the group itself, modulo the number of meshlets.

struct ElementsJob {
    uint64_t counts;
    uint64_t list;
    uint64_t draws;
    uint64_t dispatchArgs;
    uint64_t source;
    uint64_t record;
    uint maxGroups;
    uint meshlets;
    uint limit;
    uint unused;
};

[[vk::push_constant]] ConstantBuffer<ElementsJob> elementsJob;

[numthreads(64, 1, 1)]
void elements(uint3 thread : SV_DispatchThreadID) {
    uint groups = elementsJob.maxGroups;
    if (elementsJob.dispatchArgs != 0)
        groups = min(vk::RawBufferLoad<uint>(elementsJob.dispatchArgs, 4), groups);
    if (thread.x >= groups)
        return;
    uint declared = vk::RawBufferLoad<uint>(elementsJob.source, 4) & 0x1ffff;
    bool listed = elementsJob.list != 0;
    uint base = 0;
    if (listed && elementsJob.record != 0) {
        uint first = vk::RawBufferLoad<uint>(elementsJob.record, 4) & 0x7fff;
        listed = first != 0x7fff;
        base = first * 16;
    }
    for (uint group = thread.x; group < groups; group += 2048) {
        int entry = -1;
        if (listed) {
            // The console reads zero past the end of a buffer.
            uint at = base + group;
            entry = at < elementsJob.limit ? vk::RawBufferLoad<int>(elementsJob.list + uint64_t(at) * 4, 4) : 0;
        }
        uint meshlet = entry >= 0 ? uint(entry) & 0xffff : declared != 0 ? group % declared : 0xffffffff;
        uint indexCount = 0;
        uint firstIndex = 0;
        if (meshlet < min(declared, elementsJob.meshlets)) {
            indexCount = 3 * vk::RawBufferLoad<uint>(elementsJob.counts + uint64_t(meshlet) * 4, 4);
            firstIndex = 384 * meshlet;
        }
        uint64_t command = elementsJob.draws + uint64_t(group) * 20;
        vk::RawBufferStore<uint4>(command, uint4(indexCount, 1, firstIndex, group * 128), 4);
        vk::RawBufferStore<uint>(command + 16, 0, 4);
    }
}
