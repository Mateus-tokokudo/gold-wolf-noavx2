struct DrawJob {
    uint64_t counts;
    uint64_t groups;
    uint64_t draws;
    uint64_t dispatchArgs;
    uint maxGroups;
    uint meshlets;
    uint entryMask;
    uint groupLimit;
};

[[vk::push_constant]] ConstantBuffer<DrawJob> drawJob;

[numthreads(64, 1, 1)]
void draws(uint3 thread : SV_DispatchThreadID) {
    uint groups = drawJob.maxGroups;
    if (drawJob.dispatchArgs != 0)
        groups = min(vk::RawBufferLoad<uint>(drawJob.dispatchArgs, 4), groups);
    for (uint group = thread.x; group < groups; group += 2048) {
        uint indexCount = 0;
        uint firstIndex = 0;
        if (drawJob.groups == 0) {
            // Direct instanced modulo mode: meshlet = group % meshlets.
            if (drawJob.meshlets > 0) {
                uint meshlet = group % drawJob.meshlets;
                indexCount = 3 * vk::RawBufferLoad<uint>(drawJob.counts + uint64_t(meshlet) * 4, 4);
                firstIndex = 384 * meshlet;
            }
        } else if (group < drawJob.groupLimit) {
            uint meshlet = vk::RawBufferLoad<uint>(drawJob.groups + uint64_t(group) * 4, 4) & drawJob.entryMask;
            if (meshlet < drawJob.meshlets) {
                indexCount = 3 * vk::RawBufferLoad<uint>(drawJob.counts + uint64_t(meshlet) * 4, 4);
                firstIndex = 384 * meshlet;
            }
        }

        // VkDrawIndexedIndirectCommand. A fixed 128-vertex range gives the
        // graphics stage the original group and local vertex from VertexIndex.
        uint64_t command = drawJob.draws + uint64_t(group) * 20;
        vk::RawBufferStore<uint4>(command, uint4(indexCount, 1, firstIndex, group * 128), 4);
        vk::RawBufferStore<uint>(command + 16, 0, 4);
    }
}

// Plan a chunk of mesh compute replay draws into a shared vertex+index pool.
// drawJob fields:
//   counts       = jobs buffer (ReplayJob[count], 48 bytes each)
//   groups       = headers buffer (ReplayHeader[count], 48 bytes each)
//   draws        = vertex+index pool base GPU address
//   dispatchArgs = scratch buffer base GPU address (for firstIndex)
//   maxGroups    = pool capacity in bytes
//   meshlets     = number of jobs in chunk
//   entryMask    = guard log buffer address low 32 bits (0 = guard disabled)
//   groupLimit   = guard log buffer address high 32 bits
// The host caps each planning chunk at 512 jobs. Share the active
// draw count so unused argument windows never clear their reserved range.
groupshared uint replayActive[512];
[numthreads(64, 1, 1)]
void replay_dispatch(uint lane : SV_GroupIndex) {
    uint cursor = 0;
    uint poolBytes = drawJob.maxGroups;
    uint count = drawJob.meshlets;
    uint64_t logAddr = uint64_t(drawJob.entryMask) | (uint64_t(drawJob.groupLimit) << 32);
    if (lane == 0) {
        for (uint i = 0; i < count; ++i) {
            uint64_t j = drawJob.counts + uint64_t(i) * 48;
            uint2 argsLoHi = vk::RawBufferLoad<uint2>(j, 4);
            uint2 drawsLoHi = vk::RawBufferLoad<uint2>(j + 8, 4);
            uint4 meta = vk::RawBufferLoad<uint4>(j + 16, 4); // maxGroups, vGroupBytes, iGroupBytes, siteId
            uint64_t argsAddr = uint64_t(argsLoHi.x) | (uint64_t(argsLoHi.y) << 32);

            uint groups = meta.x;
            if (argsAddr != 0) {
                uint3 guest = vk::RawBufferLoad<uint3>(argsAddr, 4);
                uint4 window = vk::RawBufferLoad<uint4>(j + 32, 4); // firstGroup, totalLimit, garbageThreshold, xOnly
                uint total = guest.x;
                uint reason = 0;
                if (guest.x >= window.z || guest.y >= window.z || guest.z >= window.z) {
                    total = 0;
                    reason = 2;
                } else if (guest.x != 0 && !(all(guest.yz == 1) || (window.w != 0 && all(guest.yz == 0)))) {
                    // The console launches X groups: the title leaves Y and Z zero (terrain, sand, characters).
                    total = 0;
                    reason = 1;
                } else if (guest.x > window.y) {
                    total = window.y;
                    reason = 3;
                }
                groups = total > window.x ? min(meta.x, total - window.x) : 0;
                if (reason != 0 && logAddr != 0 && window.x == 0) {
                    uint idx = vk::RawBufferLoad<uint>(logAddr, 4);
                    if (idx < 64) {
                        uint64_t rec = logAddr + 16 + uint64_t(idx) * 32;
                        vk::RawBufferStore<uint4>(rec, uint4(meta.w, 3, reason, guest.x), 4);
                        vk::RawBufferStore<uint4>(rec + 16, uint4(guest.y, guest.z, window.y, total), 4);
                    }
                    vk::RawBufferStore<uint>(logAddr, idx + 1, 4);
                }
            }
            uint wanted = groups;
            uint perGroup = meta.y + meta.z;
            uint avail = (poolBytes > cursor + 32) ? (poolBytes - cursor - 32) : 0;
            if (perGroup == 0 || avail == 0) {
                groups = 0;
            } else {
                uint fit = avail / perGroup;
                if (groups > fit)
                    groups = fit;
            }
            uint vBytes = (groups * meta.y + 15) & ~15u;
            uint iBytes = (groups * meta.z + 15) & ~15u;
            if (cursor + vBytes + iBytes > poolBytes) {
                groups = 0;
                vBytes = 0;
                iBytes = 0;
            }
            // The pool is full: the host gives this shader a chunk of its own from now on.
            if (groups < wanted && logAddr != 0) {
                uint at = vk::RawBufferLoad<uint>(logAddr, 4);
                if (at < 64) {
                    uint64_t rec = logAddr + 16 + uint64_t(at) * 32;
                    vk::RawBufferStore<uint4>(rec, uint4(meta.w, 3, 4, wanted), 4);
                    vk::RawBufferStore<uint4>(rec + 16, uint4(1, 1, poolBytes, groups), 4);
                }
                vk::RawBufferStore<uint>(logAddr, at + 1, 4);
            }
            uint64_t vAddr = drawJob.draws + uint64_t(cursor);
            uint64_t iAddr = drawJob.draws + uint64_t(cursor + vBytes);
            uint firstIndex = uint((iAddr - drawJob.dispatchArgs) >> 2);
            cursor += vBytes + iBytes;

            uint64_t h = drawJob.groups + uint64_t(i) * 48;
            vk::RawBufferStore<uint4>(h, uint4(groups, 1, 1, firstIndex), 4);
            vk::RawBufferStore<uint2>(h + 16, uint2(uint(vAddr), uint(vAddr >> 32)), 4);
            vk::RawBufferStore<uint2>(h + 24, uint2(uint(iAddr), uint(iAddr >> 32)), 4);
            vk::RawBufferStore<uint2>(h + 32, drawsLoHi, 4);
            replayActive[i] = groups;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = 0; i < count; ++i) {
        uint activeDraws = replayActive[i];
        if (lane < activeDraws) {
            uint64_t j = drawJob.counts + uint64_t(i) * 48;
            uint2 draws = vk::RawBufferLoad<uint2>(j + 8, 4);
            uint64_t address = uint64_t(draws.x) | (uint64_t(draws.y) << 32);
            for (uint group = lane; group < activeDraws; group += 64) {
                uint64_t command = address + uint64_t(group) * 20;
                vk::RawBufferStore<uint4>(command, uint4(0, 0, 0, 0), 4);
                vk::RawBufferStore<uint>(command + 16, 0, 4);
            }
        }
    }
}
