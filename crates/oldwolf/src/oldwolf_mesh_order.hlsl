// Puts the triangles of a mesh's meshlets into an order that needs fewer runs
// of the vertex shader, in place, one workgroup for each meshlet. The indices
// are those `decode` wrote: 128 triangles of three bytes for each meshlet. No
// triangle changes, and none its first corner. mesh\order.rs has the same in
// Rust, to test this one.

struct OrderJob {
    uint64_t indices;
    uint64_t counts;
    uint first;
};

[[vk::push_constant]] ConstantBuffer<OrderJob> orderJob;

// So many vertices the card keeps at hand.
static const uint REUSE = 14;
static const uint DRAWN = 0x80000000;

groupshared uint corners[128];
// The triangles left at a vertex in the high half. In the low one the runs
// there had been when it was run last, that one included; 0 before the first.
groupshared uint vertices[128];
groupshared uint sorted[128];
groupshared uint best;
groupshared uint runs;

uint corner(uint tri, uint k) {
    return (tri >> (8 * k)) & 127;
}

// Runs since this vertex, or REUSE if the card has let it go.
uint age(uint vertex) {
    uint at = vertex & 0xffff;
    return at == 0 ? REUSE : min(runs + 1 - at, REUSE);
}

// Vertices at hand count most, then vertices with few triangles left, then
// those that will be gone soon.
uint worth(uint tri) {
    uint hits = 0;
    uint ages = 0;
    uint rare = 0;
    for (uint k = 0; k < 3; ++k) {
        uint vertex = vertices[corner(tri, k)];
        uint since = age(vertex);
        if (since < REUSE) {
            hits += 1;
            ages += since;
        }
        uint left = vertex >> 16;
        rare += left < 8 ? 8 - left : 0;
    }
    return hits * 128 + rare * 4 + ages;
}

[numthreads(64, 1, 1)]
void order(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint meshlet = orderJob.first + group.x;
    uint count = min(vk::RawBufferLoad<uint>(orderJob.counts + uint64_t(meshlet) * 4, 4), 128);
    uint64_t at = orderJob.indices + uint64_t(meshlet) * 384 + lane * 12;

    vertices[lane] = 0;
    vertices[lane + 64] = 0;
    sorted[lane] = 0;
    sorted[lane + 64] = 0;
    if (lane == 0) {
        best = 0;
        runs = 0;
    }
    if (lane * 4 < count) {
        uint3 words = vk::RawBufferLoad<uint3>(at, 4);
        corners[lane * 4] = words.x & 0xffffff;
        corners[lane * 4 + 1] = (words.x >> 24) | ((words.y & 0xffff) << 8);
        corners[lane * 4 + 2] = (words.y >> 16) | ((words.z & 0xff) << 16);
        corners[lane * 4 + 3] = words.z >> 8;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint mine = lane; mine < count; mine += 64) {
        for (uint k = 0; k < 3; ++k)
            InterlockedAdd(vertices[corner(corners[mine], k)], 0x10000);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint n = 0; n < count; ++n) {
        uint found = 0;
        for (uint i = lane; i < count; i += 64) {
            uint tri = corners[i];
            if ((tri & DRAWN) == 0)
                found = max(found, (worth(tri) << 8) | (127 - i));
        }
        InterlockedMax(best, found);
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0) {
            uint next = 127 - (best & 127);
            uint tri = corners[next];
            sorted[n] = tri;
            corners[next] = tri | DRAWN;
            for (uint k = 0; k < 3; ++k) {
                uint vertex = vertices[corner(tri, k)] - 0x10000;
                if (age(vertex) >= REUSE) {
                    runs += 1;
                    vertex = (vertex & 0xffff0000) | runs;
                }
                vertices[corner(tri, k)] = vertex;
            }
            best = 0;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane * 4 < count) {
        uint a = sorted[lane * 4];
        uint b = sorted[lane * 4 + 1];
        uint c = sorted[lane * 4 + 2];
        uint d = sorted[lane * 4 + 3];
        vk::RawBufferStore<uint3>(at, uint3(a | (b << 24), (b >> 8) | (c << 16), (c >> 16) | (d << 8)), 4);
    }
}

// The same in less time. Each lane holds two triangles in registers. What a
// vertex adds to the worth of its triangles is worked out once for all of them.
groupshared uint value[128];
groupshared uint chosen;

[numthreads(64, 1, 1)]
void order64(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint meshlet = orderJob.first + group.x;
    uint count = min(vk::RawBufferLoad<uint>(orderJob.counts + uint64_t(meshlet) * 4, 4), 128);
    uint64_t at = orderJob.indices + uint64_t(meshlet) * 384 + lane * 12;

    uint2 ids = uint2(lane, lane + 64);
    vertices[ids.x] = 0;
    vertices[ids.y] = 0;
    sorted[ids.x] = 0;
    sorted[ids.y] = 0;
    if (lane == 0) {
        best = 0;
        runs = 0;
    }
    if (lane * 4 < count) {
        uint3 words = vk::RawBufferLoad<uint3>(at, 4);
        corners[lane * 4] = words.x & 0xffffff;
        corners[lane * 4 + 1] = (words.x >> 24) | ((words.y & 0xffff) << 8);
        corners[lane * 4 + 2] = (words.y >> 16) | ((words.z & 0xff) << 16);
        corners[lane * 4 + 3] = words.z >> 8;
    }
    GroupMemoryBarrierWithGroupSync();
    bool2 waits = ids < count;
    uint2 tris = uint2(waits.x ? corners[ids.x] : 0, waits.y ? corners[ids.y] : 0);
    uint3 a = (tris.x >> uint3(0, 8, 16)) & 127;
    uint3 b = (tris.y >> uint3(0, 8, 16)) & 127;
    for (uint j = 0; j < 3; ++j) {
        if (waits.x) InterlockedAdd(vertices[a[j]], 0x10000);
        if (waits.y) InterlockedAdd(vertices[b[j]], 0x10000);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint n = 0; n < count; ++n) {
        uint now = runs + 1;
        uint2 held = uint2(vertices[ids.x], vertices[ids.y]);
        uint2 last = held & 0xffff;
        uint2 since = now - last;
        uint2 worths = select(and(last != 0, since < REUSE), 160 + since, 32) - 4 * min(held >> 16, 8);
        value[ids.x] = worths.x;
        value[ids.y] = worths.y;
        GroupMemoryBarrierWithGroupSync();
        uint2 sums = uint2(value[a.x] + value[a.y] + value[a.z], value[b.x] + value[b.y] + value[b.z]);
        uint2 found = select(waits, (sums << 8) | (127 - ids), 0);
        InterlockedMax(best, max(found.x, found.y));
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0) {
            uint next = 127 - (best & 127);
            uint tri = corners[next];
            chosen = next;
            sorted[n] = tri;
            for (uint k = 0; k < 3; ++k) {
                uint vertex = vertices[corner(tri, k)] - 0x10000;
                if (age(vertex) >= REUSE) {
                    runs += 1;
                    vertex = (vertex & 0xffff0000) | runs;
                }
                vertices[corner(tri, k)] = vertex;
            }
            best = 0;
        }
        GroupMemoryBarrierWithGroupSync();
        waits = and(waits, ids != chosen);
    }

    if (lane * 4 < count) {
        uint i = lane * 4;
        uint4 t = uint4(sorted[i], sorted[i + 1], sorted[i + 2], sorted[i + 3]);
        vk::RawBufferStore<uint3>(at, uint3(t.x | (t.y << 24), (t.y >> 8) | (t.z << 16), (t.z >> 16) | (t.w << 8)), 4);
    }
}
