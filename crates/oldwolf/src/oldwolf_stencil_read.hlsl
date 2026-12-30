// What a program of the title gets from the stencil plane: it samples it as
// numbers of 32 bits and takes the green channel. For the test only.
[[vk::binding(0)]] Texture2D<float4> plane;
[[vk::binding(1)]] SamplerState nearest;
[[vk::push_constant]] struct { uint64_t to; } args;

[numthreads(1, 1, 1)]
void read() {
    uint4 one = asuint(plane.Load(int3(5, 5, 0)));
    uint4 inside = asuint(plane.GatherGreen(nearest, float2(6, 6) / 8));
    uint4 corner = asuint(plane.GatherGreen(nearest, float2(4, 4) / 8));
    uint4 red = asuint(plane.GatherRed(nearest, float2(6, 6) / 8));
    vk::RawBufferStore<uint4>(args.to, one, 4);
    vk::RawBufferStore<uint4>(args.to + 16, inside, 4);
    vk::RawBufferStore<uint4>(args.to + 32, corner, 4);
    vk::RawBufferStore<uint4>(args.to + 48, red, 4);
}
