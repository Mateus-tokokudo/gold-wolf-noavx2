struct Arguments {
    uint64_t before;
    uint64_t after;
    uint64_t bitmap;
    uint words;
};
[[vk::push_constant]] Arguments args;

groupshared uint changed;

// One 64-lane group covers 1 KiB. Adjacent lanes share a 32-byte tile.
// Both addresses can be merely dword aligned, including after a label split.
[numthreads(64, 1, 1)]
void main(uint lane : SV_GroupIndex, uint3 group : SV_GroupID) {
    if (lane == 0)
        changed = 0;
    GroupMemoryBarrierWithGroupSync();

    uint word = group.x * 256 + lane * 4;
    uint diff = 0;
    [unroll]
    for (uint i = 0; i < 4; ++i) {
        if (word + i < args.words) {
            uint offset = (word + i) * 4;
            diff |= vk::RawBufferLoad<uint>(args.before + offset, 4)
                  ^ vk::RawBufferLoad<uint>(args.after + offset, 4);
        }
    }
    if (diff != 0)
        InterlockedOr(changed, 1u << (lane >> 1));
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0)
        vk::RawBufferStore<uint>(args.bitmap + group.x * 4, changed, 4);
}
