// OLDWOLF_FOLD_DELTA_GATHER: the compare of oldwolf_copy_delta.hlsl, plus the
// changed 32-byte tiles packed into host-visible memory inside the same batch,
// so retiring the batch needs no second gather submission and fence wait.
struct Arguments {
    uint64_t before;
    uint64_t after;
    uint64_t bitmap;
    uint words;
    uint capacity;
};
[[vk::push_constant]] Arguments args;

// [0] changed tiles (more than capacity = overflow, the bitmap path gathers)
// [16 + slot * 4] tile byte offset in the job
// [16 + capacity * 4 + slot * 32] tile before the batch
// [16 + capacity * 36 + slot * 32] tile after the batch
// A group's changed tiles take consecutive slots in address order.
[[vk::binding(0, 0)]] RWByteAddressBuffer packed;

groupshared uint changed;
groupshared uint base;

[numthreads(64, 1, 1)]
void main(uint lane : SV_GroupIndex, uint3 group : SV_GroupID) {
    if (lane == 0)
        changed = 0;
    GroupMemoryBarrierWithGroupSync();

    uint word = group.x * 256 + lane * 4;
    uint4 before = 0;
    uint4 after = 0;
    [unroll]
    for (uint i = 0; i < 4; ++i) {
        if (word + i < args.words) {
            uint offset = (word + i) * 4;
            before[i] = vk::RawBufferLoad<uint>(args.before + offset, 4);
            after[i] = vk::RawBufferLoad<uint>(args.after + offset, 4);
        }
    }
    uint tile = lane >> 1;
    if (any(before != after))
        InterlockedOr(changed, 1u << tile);
    GroupMemoryBarrierWithGroupSync();

    uint mask = changed;
    if (lane == 0) {
        vk::RawBufferStore<uint>(args.bitmap + group.x * 4, mask, 4);
        uint first = 0;
        if (mask != 0)
            packed.InterlockedAdd(0, countbits(mask), first);
        base = first;
    }
    GroupMemoryBarrierWithGroupSync();

    if (((mask >> tile) & 1) == 0)
        return;
    uint slot = base + countbits(mask & ((1u << tile) - 1));
    if (slot >= args.capacity)
        return;
    uint half = (lane & 1) * 16;
    if ((lane & 1) == 0)
        packed.Store(16 + slot * 4, group.x * 1024 + tile * 32);
    packed.Store4(16 + args.capacity * 4 + slot * 32 + half, before);
    packed.Store4(16 + args.capacity * 36 + slot * 32 + half, after);
}
