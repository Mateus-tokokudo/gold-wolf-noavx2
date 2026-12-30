struct DetileMip {
    uint64_t source;
    uint64_t destination;
    uint64_t offsets;
    uint blocks_x;
    uint blocks_y;
    uint slices;
    uint element;
};

[[vk::push_constant]] ConstantBuffer<DetileMip> mip;

[numthreads(8, 8, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint per_word = 4 / min(4, mip.element);
    uint x = thread.x * per_word;
    if (x >= mip.blocks_x || thread.y >= mip.blocks_y || thread.z >= mip.slices)
        return;

    uint row = vk::RawBufferLoad<uint>(mip.offsets + (uint64_t(mip.blocks_x) + thread.y) * 4, 4);
    uint slice = vk::RawBufferLoad<uint>(mip.offsets + (uint64_t(mip.blocks_x) + mip.blocks_y + thread.z) * 4, 4);
    uint pitch = (mip.blocks_x * mip.element + 3) & ~3u;
    uint64_t dst = mip.destination + (uint64_t(thread.z) * mip.blocks_y + thread.y) * pitch + x * mip.element;
    if (mip.element >= 4) {
        uint column = vk::RawBufferLoad<uint>(mip.offsets + uint64_t(x) * 4, 4);
        uint64_t src = mip.source + uint64_t(row + column + slice);
        for (uint offset = 0; offset < mip.element; offset += 4) {
            uint value = vk::RawBufferLoad<uint>(src + offset, 4);
            vk::RawBufferStore<uint>(dst + offset, value, 4);
        }
    } else {
        uint packed = 0;
        uint mask = (1u << (mip.element * 8)) - 1;
        for (uint lane = 0; lane < per_word && x + lane < mip.blocks_x; lane++) {
            uint column = vk::RawBufferLoad<uint>(mip.offsets + uint64_t(x + lane) * 4, 4);
            uint byte_offset = row + column + slice;
            uint value = vk::RawBufferLoad<uint>(mip.source + (byte_offset & ~3u), 4);
            packed |= ((value >> ((byte_offset & 3u) * 8)) & mask) << (lane * mip.element * 8);
        }
        vk::RawBufferStore<uint>(dst, packed, 4);
    }
}

// Inverse of the upload for a written region. Each lane owns whole
// destination dwords, including when multiple texels share a tile.
[numthreads(8, 8, 1)]
void retile(uint3 thread : SV_DispatchThreadID) {
    if (thread.x >= mip.blocks_x || thread.y >= mip.blocks_y || thread.z >= mip.slices)
        return;

    uint column = vk::RawBufferLoad<uint>(mip.offsets + uint64_t(thread.x) * 4, 4);
    uint row = vk::RawBufferLoad<uint>(mip.offsets + (uint64_t(mip.blocks_x) + thread.y) * 4, 4);
    uint slice = vk::RawBufferLoad<uint>(mip.offsets + (uint64_t(mip.blocks_x) + mip.blocks_y + thread.z) * 4, 4);
    uint64_t src = mip.source + ((uint64_t(thread.z) * mip.blocks_y + thread.y)
        * mip.blocks_x + thread.x) * mip.element;
    uint64_t dst = mip.destination + uint64_t(row + column + slice);
    for (uint offset = 0; offset < mip.element; offset += 4) {
        uint value = vk::RawBufferLoad<uint>(src + offset, 4);
        vk::RawBufferStore<uint>(dst + offset, value, 4);
    }
}
