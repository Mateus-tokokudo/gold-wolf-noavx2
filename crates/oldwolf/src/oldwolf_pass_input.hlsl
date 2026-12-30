// What the card reads through one buffer record: `record` is the copy of a
// 32-byte bindless record, its words 0-1 the address and word 2 the size.
struct Arguments {
    uint64_t record;
    uint64_t to;
    uint words;
};
[[vk::push_constant]] Arguments args;

[numthreads(64, 1, 1)]
void main(uint at : SV_DispatchThreadID) {
    uint64_t from = vk::RawBufferLoad<uint64_t>(args.record, 8) & 0xffffffffffffull;
    uint size = vk::RawBufferLoad<uint>(args.record + 8, 4);
    if (at < args.words && from != 0 && at * 4 + 4 <= size)
        vk::RawBufferStore<uint>(args.to + at * 4, vk::RawBufferLoad<uint>(from + at * 4, 4), 4);
}
