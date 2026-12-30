struct MemoryJob {
    uint64_t source;
    uint64_t destination;
    uint words;
    uint salt;
};

[[vk::push_constant]] ConstantBuffer<MemoryJob> job;

[numthreads(64, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    if (thread.x >= job.words)
        return;

    uint64_t offset = uint64_t(thread.x) * 4;
    uint value = vk::RawBufferLoad<uint>(job.source + offset, 4);
    vk::RawBufferStore<uint>(job.destination + offset, value ^ job.salt, 4);
}
