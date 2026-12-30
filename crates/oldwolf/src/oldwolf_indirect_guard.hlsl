// Global GPU-side guard for indirect compute dispatches and mesh draw counts.
// Validates and clamps guest indirect arguments into a device-local staging
// buffer and records the first out-of-range or corrupt values into a small
// host-visible diagnostic log buffer.

// Log buffer layout (host-visible Mapped buffer, 4 KiB):
//   offset  0 (16 bytes): header = uint4(count, garbageThresh, 0, 0)
//   offset 16 + i*32 (32 bytes, i < 64):
//     uint4(siteId, kind, reason, rawX)
//     uint4(rawY, rawZ, cap, outX)
//
// kind:   1 = indirect compute dispatch, 2 = cached mesh count, 3 = replay mesh count,
//         4 = indirect draw (raw = vertices, instances, first)
// reason: 1 = invalid_yz, 2 = garbage, 3 = clamped_dim, 4 = clamped_total, 5 = traced,
//         6 = large but kept

struct GuardPush {
    uint64_t addr0; // guard_dispatch: srcAddr | guard_mesh_batch: jobsAddr
    uint64_t addr1; // guard_dispatch: dstAddr | guard_mesh_batch: logAddr
    uint64_t addr2; // guard_dispatch: logAddr | guard_mesh_batch: unused
    uint w0;        // guard_dispatch: maxX     | guard_mesh_batch: jobCount
    uint w1;        // guard_dispatch: maxY     | guard_mesh_batch: unused
    uint w2;        // guard_dispatch: maxZ     | guard_mesh_batch: unused
    uint w3;        // guard_dispatch: maxTotal | guard_mesh_batch: unused
    uint w4;        // guard_dispatch: siteId   | guard_mesh_batch: unused
    uint w5;        // reserved
    // guard_commands only:
    uint64_t addr3; // logAddr
    uint w6;        // siteId
    uint w7;        // most vertices of one draw, instances included
};

[[vk::push_constant]] ConstantBuffer<GuardPush> guardPush;

void recordBad(uint64_t logAddr, uint siteId, uint kind, uint reason, uint3 raw, uint cap, uint outX) {
    if (logAddr == 0)
        return;
    uint idx = vk::RawBufferLoad<uint>(logAddr, 4);
    if (idx < 64) {
        uint64_t rec = logAddr + 16 + uint64_t(idx) * 32;
        vk::RawBufferStore<uint4>(rec, uint4(siteId, kind, reason, raw.x), 4);
        vk::RawBufferStore<uint4>(rec + 16, uint4(raw.y, raw.z, cap, outX), 4);
    }
    vk::RawBufferStore<uint>(logAddr, idx + 1, 4);
}

// The same for the lanes of a wave, each with a record of its own.
void recordBadLanes(uint64_t logAddr, uint siteId, uint kind, uint reason, uint3 raw, uint cap, uint outX) {
    bool bad = reason != 0;
    uint total = WaveActiveCountBits(bad);
    uint before = WavePrefixCountBits(bad);
    if (total == 0 || logAddr == 0)
        return;
    uint idx = vk::RawBufferLoad<uint>(logAddr, 4);
    if (bad && idx + before < 64) {
        uint64_t rec = logAddr + 16 + uint64_t(idx + before) * 32;
        vk::RawBufferStore<uint4>(rec, uint4(siteId, kind, reason, raw.x), 4);
        vk::RawBufferStore<uint4>(rec + 16, uint4(raw.y, raw.z, cap, outX), 4);
    }
    // The largest slot, not `idx + total`: AMD's driver (25.8.1) stores a zero
    // for that sum of a loaded word and a wave count.
    vk::RawBufferStore<uint>(logAddr, WaveActiveMax(bad ? idx + before + 1 : 0), 4);
}

[numthreads(1, 1, 1)]
void guard_dispatch() {
    uint3 guest = vk::RawBufferLoad<uint3>(guardPush.addr0, 4);
    uint64_t logAddr = guardPush.addr2;
    uint garbageThresh = (logAddr != 0) ? vk::RawBufferLoad<uint>(logAddr + 4, 4) : 0x00100000u;

    uint3 outG = guest;
    uint reason = 0;

    if (guest.x >= garbageThresh || guest.y >= garbageThresh || guest.z >= garbageThresh) {
        outG = uint3(0, 1, 1);
        reason = 2;
    } else if (guest.x == 0 || guest.y == 0 || guest.z == 0) {
        outG = uint3(0, 1, 1);
    } else {
        uint maxX = max(1u, guardPush.w0);
        uint maxY = max(1u, guardPush.w1);
        uint maxZ = max(1u, guardPush.w2);
        uint maxTotal = max(1u, guardPush.w3);

        if (outG.x > maxX || outG.y > maxY || outG.z > maxZ) {
            outG.x = min(outG.x, maxX);
            outG.y = min(outG.y, maxY);
            outG.z = min(outG.z, maxZ);
            reason = 3;
        }
        uint64_t xy = uint64_t(outG.x) * uint64_t(outG.y);
        uint64_t total = xy * uint64_t(outG.z);
        if (total > uint64_t(maxTotal)) {
            if (xy > uint64_t(maxTotal)) {
                outG.z = 1;
                if (outG.x > maxTotal) {
                    outG.x = maxTotal;
                    outG.y = 1;
                } else {
                    outG.y = max(1u, uint(uint64_t(maxTotal) / uint64_t(outG.x)));
                }
            } else {
                outG.z = max(1u, uint(uint64_t(maxTotal) / max(uint64_t(1), xy)));
            }
            reason = 4;
        }
    }

    uint origX = outG.x;
    if ((guardPush.w5 & 2u) != 0u)
        outG.x = (outG.x + 1u) >> 1;
    vk::RawBufferStore<uint4>(guardPush.addr1, uint4(outG.x, outG.y, outG.z, origX), 4);
    // w5 bit 0: a traced site (OLDWOLF_TRACE_INDIRECT_ARGS) logs valid args too.
    // w5 bit 1: pack64 halving of outG.x with original X saved in word 3.
    if (reason == 0 && (guardPush.w5 & 1u) != 0u)
        reason = 5;
    if (reason != 0) {
        recordBad(logAddr, guardPush.w4, 1, reason, guest, guardPush.w3, outG.x);
    }
}

// Each DispatchGuardJob is 32 bytes:
//   0..8:   srcAddr (guest uint3 indirect args)
//   8..16:  dstAddr (staging uint4 sanitized count)
//   16..20: siteId
//   20..24: traced (0 or 1)
//   24..32: reserved
[numthreads(64, 1, 1)]
void guard_dispatch_batch(uint3 id : SV_DispatchThreadID) {
    uint count = guardPush.w0;
    uint i = id.x;
    if (i >= count)
        return;

    uint64_t job = guardPush.addr0 + uint64_t(i) * 32;
    uint2 srcLoHi = vk::RawBufferLoad<uint2>(job, 4);
    uint2 dstLoHi = vk::RawBufferLoad<uint2>(job + 8, 4);
    uint2 siteTraced = vk::RawBufferLoad<uint2>(job + 16, 4);
    uint64_t srcAddr = uint64_t(srcLoHi.x) | (uint64_t(srcLoHi.y) << 32);
    uint64_t dstAddr = uint64_t(dstLoHi.x) | (uint64_t(dstLoHi.y) << 32);
    uint siteId = siteTraced.x;
    uint traced = siteTraced.y;
    uint pack64 = vk::RawBufferLoad<uint>(job + 24, 4);

    uint3 guest = vk::RawBufferLoad<uint3>(srcAddr, 4);
    uint64_t logAddr = guardPush.addr1;
    uint garbageThresh = (logAddr != 0) ? vk::RawBufferLoad<uint>(logAddr + 4, 4) : 0x00100000u;

    uint3 outG = guest;
    uint reason = 0;

    if (guest.x >= garbageThresh || guest.y >= garbageThresh || guest.z >= garbageThresh) {
        outG = uint3(0, 1, 1);
        reason = 2;
    } else if (guest.x == 0 || guest.y == 0 || guest.z == 0) {
        outG = uint3(0, 1, 1);
    } else {
        uint maxX = max(1u, guardPush.w1);
        uint maxY = max(1u, guardPush.w2);
        uint maxZ = max(1u, guardPush.w3);
        uint maxTotal = max(1u, guardPush.w4);

        if (outG.x > maxX || outG.y > maxY || outG.z > maxZ) {
            outG.x = min(outG.x, maxX);
            outG.y = min(outG.y, maxY);
            outG.z = min(outG.z, maxZ);
            reason = 3;
        }
        uint64_t xy = uint64_t(outG.x) * uint64_t(outG.y);
        uint64_t total = xy * uint64_t(outG.z);
        if (total > uint64_t(maxTotal)) {
            if (xy > uint64_t(maxTotal)) {
                outG.z = 1;
                if (outG.x > maxTotal) {
                    outG.x = maxTotal;
                    outG.y = 1;
                } else {
                    outG.y = max(1u, uint(uint64_t(maxTotal) / uint64_t(outG.x)));
                }
            } else {
                outG.z = max(1u, uint(uint64_t(maxTotal) / max(uint64_t(1), xy)));
            }
            reason = 4;
        }
    }

    uint origX = outG.x;
    if (pack64 != 0u)
        outG.x = (outG.x + 1u) >> 1;
    vk::RawBufferStore<uint4>(dstAddr, uint4(outG.x, outG.y, outG.z, origX), 4);
    if (reason == 0 && traced != 0)
        reason = 5;
    recordBadLanes(logAddr, siteId, 1, reason, guest, guardPush.w4, outG.x);
}

// Each MeshGuardJob is 32 bytes:
//   0..8:   srcAddr (guest uint3 indirect args)
//   8..16:  dstAddr (staging uint4 sanitized count)
//   16..20: cap     (max allowed groups for this draw)
//   20..24: siteId
//   24..32: reserved
struct MeshCount {
    uint siteId;
    uint cap;
    uint reason;
    uint3 guest;
    uint count;
};

MeshCount guardMeshCount(uint i, uint garbageThresh) {
    uint64_t job = guardPush.addr0 + uint64_t(i) * 32;
    uint2 srcLoHi = vk::RawBufferLoad<uint2>(job, 4);
    uint2 dstLoHi = vk::RawBufferLoad<uint2>(job + 8, 4);
    uint2 capSite = vk::RawBufferLoad<uint2>(job + 16, 4);
    bool xOnly = vk::RawBufferLoad<uint>(job + 24, 4) != 0;
    uint64_t srcAddr = uint64_t(srcLoHi.x) | (uint64_t(srcLoHi.y) << 32);
    uint64_t dstAddr = uint64_t(dstLoHi.x) | (uint64_t(dstLoHi.y) << 32);

    MeshCount r;
    r.cap = capSite.x;
    r.siteId = capSite.y;
    r.guest = vk::RawBufferLoad<uint3>(srcAddr, 4);
    r.count = 0;
    r.reason = 0;
    if (r.guest.x >= garbageThresh || r.guest.y >= garbageThresh || r.guest.z >= garbageThresh) {
        r.reason = 2;
    } else if (r.guest.x == 0) {
    } else if (!(all(r.guest.yz == 1) || (xOnly && all(r.guest.yz == 0)))) {
        r.reason = 1;
    } else if (r.guest.x > r.cap) {
        r.count = r.cap;
        r.reason = 3;
    } else {
        r.count = r.guest.x;
    }
    vk::RawBufferStore<uint4>(dstAddr, uint4(r.count, 1, 1, 0), 4);
    return r;
}

[numthreads(1, 1, 1)]
void guard_mesh_batch() {
    uint64_t logAddr = guardPush.addr1;
    uint garbageThresh = (logAddr != 0) ? vk::RawBufferLoad<uint>(logAddr + 4, 4) : 0x00100000u;
    for (uint i = 0; i < guardPush.w0; ++i) {
        MeshCount r = guardMeshCount(i, garbageThresh);
        if (r.reason != 0)
            recordBad(logAddr, r.siteId, 2, r.reason, r.guest, r.cap, r.count);
    }
}

// The same with a lane for each job: the loop above takes about 0.9 us per draw.
[numthreads(64, 1, 1)]
void guard_mesh_lanes(uint3 id : SV_DispatchThreadID) {
    if (id.x >= guardPush.w0)
        return;
    uint64_t logAddr = guardPush.addr1;
    uint garbageThresh = (logAddr != 0) ? vk::RawBufferLoad<uint>(logAddr + 4, 4) : 0x00100000u;
    MeshCount r = guardMeshCount(id.x, garbageThresh);
    recordBadLanes(logAddr, r.siteId, 2, r.reason, r.guest, r.cap, r.count);
}

// Prepares a whole ExecuteIndirect call before any of its records execute.
// Inactive commands have zero counts. A 32-byte stride fits all Vulkan layouts.
[numthreads(64, 1, 1)]
void guard_commands(uint3 id : SV_DispatchThreadID) {
    uint i = id.x + id.y * (65535u * 64u);
    if (i >= guardPush.w1)
        return;
    uint64_t dst = guardPush.addr1 + uint64_t(i) * 32;
    uint count = guardPush.w1;
    if (guardPush.addr2 != 0)
        count = vk::RawBufferLoad<uint>(guardPush.addr2, 4);
    uint4 cmd = 0;
    uint fifth = 0;
    uint badKind = 0;
    uint reason = 0;
    uint3 raw = 0;
    if (i < count) {
        uint kind = guardPush.w0 & 3u;
        uint64_t src = guardPush.addr0 + uint64_t(i) * (guardPush.w0 & ~3u);
        if (kind >= 2) {
            uint3 groups = vk::RawBufferLoad<uint3>(src, 4);
            raw = groups;
            badKind = kind - 1;
            if (kind == 2) {
                // Match the dispatch guard's handling of float-like arguments and hardware limits.
                if (all(groups < 0x00100000u) && all(groups > 0)) {
                    groups = min(groups, uint3(guardPush.w2, guardPush.w3, guardPush.w4));
                    groups.x = min(groups.x, guardPush.w5);
                    groups.y = min(groups.y, max(1u, guardPush.w5 / groups.x));
                    groups.z = min(groups.z, max(1u, (guardPush.w5 / groups.x) / groups.y));
                    cmd = uint4(groups, 0);
                    if (any(groups != raw))
                        reason = 4;
                } else if (any(groups >= 0x00100000u)) {
                    reason = 2;
                }
            } else if ((all(groups.yz == 1) || (guardPush.w3 != 0 && all(groups.yz == 0))) && groups.x < 0x00100000u) {
                cmd = uint4(min(groups.x, guardPush.w2), 1, 1, 0);
                if (cmd.x != groups.x)
                    reason = 3;
            } else if (groups.x != 0) {
                reason = groups.x < 0x00100000u ? 1 : 2;
            }
        } else {
            cmd = vk::RawBufferLoad<uint4>(src, 4);
            raw = cmd.xyz;
            badKind = 4;
            if (kind == 1)
                fifth = vk::RawBufferLoad<uint>(src + 16, 4);
            uint firstInstance = kind == 1 ? fifth : cmd.w;
            uint available = guardPush.w2 - min(cmd.z, guardPush.w2);
            cmd.x = cmd.x >= 0x40000000u ? 0 : min(cmd.x, available);
            uint instances = guardPush.w3 - min(firstInstance, guardPush.w3);
            cmd.y = cmd.y >= 0x00100000u ? 0 : min(cmd.y, instances);
            if (firstInstance != 0 && guardPush.w4 == 0) {
                cmd.y = 0;
                cmd.w = kind == 1 ? cmd.w : 0;
                fifth = 0;
            }
            // Counts no title asks for keep the GPU busy until the driver
            // gives up on it: a draw like that is left out.
            uint64_t vertices = uint64_t(cmd.x) * uint64_t(cmd.y);
            if (raw.x != 0 && raw.y != 0 && (raw.x >= 0x40000000u || raw.y >= 0x00100000u)) {
                reason = 2;
            } else if (vertices > uint64_t(guardPush.w7)) {
                cmd.x = 0;
                cmd.y = 0;
                reason = 4;
            } else if (vertices > uint64_t(guardPush.w7 / 8)) {
                reason = 6;
            }
        }
    }
    recordBadLanes(guardPush.addr3, guardPush.w6, badKind, reason, raw, badKind == 4 ? guardPush.w7 : guardPush.w2, cmd.x);
    vk::RawBufferStore<uint4>(dst, cmd, 4);
    vk::RawBufferStore<uint>(dst + 16, fifth, 4);
}
