// A page in VRAM went back to the title's memory while the card could still
// write it (core_own.rs). What it wrote since the snapshot is brought after:
// only the words that changed, for the CPU may write the others meanwhile.

struct MergeJob {
    uint64_t now;
    uint64_t was;
    uint64_t home;
};

[[vk::push_constant]] ConstantBuffer<MergeJob> job;

[numthreads(64, 1, 1)]
void merge(uint lane : SV_DispatchThreadID) {
    uint64_t at = uint64_t(lane) * 4;
    uint now = vk::RawBufferLoad<uint>(job.now + at, 4);
    if (now != vk::RawBufferLoad<uint>(job.was + at, 4)) {
        vk::RawBufferStore<uint>(job.home + at, now, 4);
    }
}