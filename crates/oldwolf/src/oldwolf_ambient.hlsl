// RT-off indirect lighting stand-in for RX 580 (Vulkan 1.2 + BDA).
// Runs after CS_CacheScreenSpaceRadiance (keep + mean),
// CS_ScreenProbes_TemporalResolve* (place + gather_fast + raise), and
// CS_AccumulateLocalLightInscatteringVolume (clear_air).

#define CX 64u
#define CY 36u
#define CELLS (CX * CY)
#define PX 160u
#define PY 90u
#define GATHER_TILE 64u

struct AmbientPush {
    float level;
    float constant_val;
    float strength;
    float radius;
    float near_plane;
    float tan_y;
    uint width;
    uint height;
    float follow;
    float most;
    float air;
    uint flags;
    float jump;
    float fresh;
    float dt;
    float least;
    uint64_t cells_bda;
    uint64_t points_bda;
    uint64_t interior_bda;
    // The camera in the world: right and up times what the picture's edge has
    // of them at a distance of 1, and forward. Read only with `memory` > 0.
    float right_x, right_y, right_z;
    float up_x, up_y, up_z;
    float ahead_x, ahead_y, ahead_z;
    // The share that light seen before has where the camera looks no more.
    float memory;
};

[[vk::push_constant]] ConstantBuffer<AmbientPush> pc;

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

bool bad3(float3 v) {
    return any((asuint(v) & 0x7f800000u) == 0x7f800000u);
}

bool bad4(float4 v) {
    return any((asuint(v) & 0x7f800000u) == 0x7f800000u);
}

float4 load_cell(uint idx) {
    return vk::RawBufferLoad<float4>(pc.cells_bda + uint64_t(idx) * 16u, 16);
}

void store_cell(uint idx, float4 v) {
    vk::RawBufferStore<float4>(pc.cells_bda + uint64_t(idx) * 16u, v, 16);
}

float4 load_point(uint idx) {
    return vk::RawBufferLoad<float4>(pc.points_bda + uint64_t(idx) * 16u, 16);
}

void store_point(uint idx, float4 v) {
    vk::RawBufferStore<float4>(pc.points_bda + uint64_t(idx) * 16u, v, 16);
}

// The map of indoor pixels (`cache_interior`), and behind it `near_room`'s entry.
#define INTERIOR_HDR (PX * PY)

float2 load_interior(uint idx) {
    return vk::RawBufferLoad<float2>(pc.interior_bda + uint64_t(idx) * 8u, 8);
}

[[vk::binding(0, 0)]] Texture2D<float> depth_tex;

float3 seen(int2 p, float2 size) {
    uint dw, dh;
    depth_tex.GetDimensions(dw, dh);
    int2 dp = clamp(int2((float2(p) + 0.5) * float2(dw, dh) / size), int2(0, 0), int2(int(dw) - 1, int(dh) - 1));
    float d = depth_tex.Load(int3(dp, 0));
    float z = min(pc.near_plane / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * pc.tan_y * size.x / size.y * z, -ndc.y * pc.tan_y * z, z);
}

float3 unpack_r9g9b9e5(uint v) {
    return float3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(v >> 27u) - 24.0);
}

uint pack_r9g9b9e5(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) {
        e = min(e + 1, 31);
        scale = exp2(float(24 - e));
    }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(e) << 27u);
}

[[vk::binding(2, 0)]] RWTexture2D<float3> radiance_uav;

[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    if (at.x >= CX || at.y >= CY) return;
    uint w, h;
    radiance_uav.GetDimensions(w, h);
    float3 sum = 0.0;
    for (uint y = 0u; y < 5u; y++) {
        for (uint x = 0u; x < 5u; x++) {
            uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
            p = min(p, uint2(w - 1u, h - 1u));
            float3 c = radiance_uav[p];
            c = bad3(c) ? 0.0 : max(c, 0.0);
            sum += c / max(1.0, dot(c, LUMA) / 20.0);
        }
    }
    store_cell(at.y * CX + at.x, float4(sum / 25.0, 1.0));
}

groupshared float3 sh_part[64];

[numthreads(64, 1, 1)]
void mean(uint gi : SV_GroupIndex) {
    float3 part = 0.0;
    for (uint i = gi; i < CELLS; i += 64u) {
        part += load_cell(i).rgb;
    }
    sh_part[gi] = part;
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0u) return;
    bool safe_mode = (pc.flags & 2u) != 0u;
    float3 sum = 0.0;
    for (uint k = 0u; k < 64u; k++) {
        sum += sh_part[k];
    }
    float4 was = load_cell(CELLS);
    if (safe_mode && bad4(was)) was = 0.0;
    float3 now = sum / float(CELLS);
    if (safe_mode && bad3(now)) now = 0.0;
    float a = max(dot(now, LUMA), 1e-5);
    float b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = pc.jump > 0.0 && (safe_mode ? (a > b * pc.jump) : (max(a / b, b / a) > pc.jump));
    float age = (was.a > 0.0 && !jumped) ? (was.a + pc.dt) : 0.001;
    float3 next = was.a > 0.0 ? lerp(was.rgb, now, jumped ? 1.0 : pc.follow) : now;
    store_cell(CELLS, float4(next, age));
}

[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    if (at.x >= CX || at.y >= CY) return;
    float2 size = float2(pc.width, pc.height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    float area_w = ((pc.flags & 4u) != 0u)
        ? ((p.z >= 200.0) ? 0.02 : min(p.z * p.z, 25.0))
        : (p.z * p.z);
    store_cell(CELLS + 1u + at.y * CX + at.x, float4(p, area_w));
}

// Light by direction in the world (`AMBIENT_MEMORY`), so that a turn of the
// camera does not take away what lights the place: SEEN directions over the
// whole sphere, each with (light, distance) and (seconds since it was in the
// picture, whether it ever was, whether the camera was in a room then).
// The sun of the street does not light the room behind the door, nor the other
// way round: light seen from the other side of it counts no more (flag 128).
#define SEEN_SIDE 16u
#define SEEN (SEEN_SIDE * SEEN_SIDE)
#define SEEN_AT (2u * CELLS + 1u)
// Cells of the screen that one direction is worth: 4 pi / SEEN against
// a cell of a 1.6 x 0.9 picture.
#define SEEN_WORTH 78.5

float3 seen_dir(uint i) {
    float2 f = (float2(i % SEEN_SIDE, i / SEEN_SIDE) + 0.5) * (2.0 / float(SEEN_SIDE)) - 1.0;
    float3 n = float3(f, 1.0 - abs(f.x) - abs(f.y));
    float t = saturate(-n.z);
    n.x += n.x >= 0.0 ? -t : t;
    n.y += n.y >= 0.0 ? -t : t;
    return normalize(n);
}

// Whether the camera is in a room, 0 to 1 (0 as long as `near_room` never ran).
float in_room() {
    return smoothstep(0.35, 0.65, load_interior(INTERIOR_HDR).x);
}

// A direction of the world as the camera has it: right, up, ahead. `spot`: its
// place in the picture, -1 to 1 with up positive, if the return is true.
bool in_picture(float3 world, out float3 v, out float2 spot) {
    float3 right = float3(pc.right_x, pc.right_y, pc.right_z);
    float3 up = float3(pc.up_x, pc.up_y, pc.up_z);
    float2 edge = float2(length(right), length(up));
    v = float3(dot(world, right / edge.x), dot(world, up / edge.y),
        dot(world, normalize(float3(pc.ahead_x, pc.ahead_y, pc.ahead_z))));
    spot = v.xy / (max(v.z, 1e-3) * edge);
    return v.z > 0.02 && max(abs(spot.x), abs(spot.y)) < 1.0;
}

[numthreads(64, 1, 1)]
void remember(uint3 at : SV_DispatchThreadID) {
    if (at.x >= SEEN) return;
    float4 lit = load_cell(SEEN_AT + 2u * at.x);
    float4 state = load_cell(SEEN_AT + 2u * at.x + 1u);
    if (bad4(lit) || bad4(state)) { lit = 0.0; state = 0.0; }
    float3 v;
    float2 spot;
    if (in_picture(seen_dir(at.x), v, spot)) {
        float2 mid = float2(spot.x * 0.5 + 0.5, 0.5 - spot.y * 0.5) * float2(CX, CY);
        float3 light = 0.0;
        float far_off = 0.0, n = 0.0;
        for (int y = -2; y <= 2; y++) {
            for (int x = -2; x <= 2; x++) {
                int2 q = int2(floor(mid + float2(x, y) * 1.7));
                if (q.x < 0 || q.y < 0 || q.x >= int(CX) || q.y >= int(CY)) continue;
                uint i = uint(q.y) * CX + uint(q.x);
                light += load_cell(i).rgb;
                far_off += min(length(load_cell(CELLS + 1u + i).xyz), 200.0);
                n += 1.0;
            }
        }
        if (n > 0.0) {
            float4 now = float4(light, far_off) / n;
            lit = state.y > 0.0 ? lerp(lit, now, 1.0 - exp(-pc.dt / 0.3)) : now;
            state = float4(0.0, 1.0, in_room(), 0.0);
        }
    } else {
        state.x = min(state.x + pc.dt, 1e4);
    }
    store_cell(SEEN_AT + 2u * at.x, lit);
    store_cell(SEEN_AT + 2u * at.x + 1u, state);
}

groupshared float4 sh_pos[GATHER_TILE];
groupshared float3 sh_lit[GATHER_TILE];

[numthreads(8, 8, 1)]
void gather_fast(uint3 at : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    float2 size = float2(pc.width, pc.height);
    bool valid = (at.x < PX && at.y < PY);
    uint2 safe_at = min(at.xy, uint2(PX - 1u, PY - 1u));
    float3 p = seen(int2((float2(safe_at) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float r2_q = 0.25 * r2;
    float whole = 0.0;
    float3 toward = 0.0;
    float3 light_acc = 0.0;
    float3 red = 0.0;
    float3 green = 0.0;
    float3 blue = 0.0;
    for (uint base = 0u; base < CELLS; base += GATHER_TILE) {
        sh_pos[gi] = load_cell(CELLS + 1u + base + gi);
        sh_lit[gi] = load_cell(base + gi).rgb;
        GroupMemoryBarrierWithGroupSync();
        for (uint k = 0u; k < GATHER_TILE; k++) {
            float4 c = sh_pos[k];
            float3 L = sh_lit[k];
            float3 d = c.xyz - p;
            float dd = dot(d, d);
            float w = c.w * rcp(dd + r2);
            float3 wdir = d * (w * rsqrt(dd + r2_q));
            whole += w;
            toward += wdir;
            light_acc += w * L;
            red += L.r * wdir;
            green += L.g * wdir;
            blue += L.b * wdir;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (pc.memory > 0.0) {
        float now_in = in_room();
        for (uint from = 0u; from < SEEN; from += GATHER_TILE) {
            float4 lit = load_cell(SEEN_AT + 2u * (from + gi));
            float4 state = load_cell(SEEN_AT + 2u * (from + gi) + 1u);
            float3 v;
            float2 spot;
            bool shown = in_picture(seen_dir(from + gi), v, spot);
            // What is in the picture is there by its cells. A long time after,
            // a third of it stays.
            float trust = (shown || state.y <= 0.0) ? 0.0 : lerp(0.35, 1.0, exp(-state.x / 30.0));
            if ((pc.flags & 128u) != 0u) trust *= saturate(1.0 - abs(state.z - now_in));
            sh_pos[gi] = float4(v * lit.w, SEEN_WORTH * lit.w * lit.w * trust * pc.memory);
            sh_lit[gi] = lit.rgb;
            GroupMemoryBarrierWithGroupSync();
            for (uint k = 0u; k < GATHER_TILE; k++) {
                float4 c = sh_pos[k];
                float3 L = sh_lit[k];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w * rcp(dd + r2);
                float3 wdir = d * (w * rsqrt(dd + r2_q));
                whole += w;
                toward += wdir;
                light_acc += w * L;
                red += L.r * wdir;
                green += L.g * wdir;
                blue += L.b * wdir;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (!valid) return;
    float inv_w = rcp(max(whole, 1e-6));
    light_acc *= inv_w;
    toward *= inv_w;
    uint at0 = (at.y * PX + at.x) * 3u;
    store_point(at0, float4(red * inv_w - light_acc.r * toward, light_acc.r));
    store_point(at0 + 1u, float4(green * inv_w - light_acc.g * toward, light_acc.g));
    store_point(at0 + 2u, float4(blue * inv_w - light_acc.b * toward, light_acc.b));
}

[[vk::binding(1, 0)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> light_uav;

float share_at(int2 p, float2 size, float cz);

// Flag 32: the indoor map is of this frame, and the light counts in full
// indoors, outdoors only for the percent in bits 8 to 15 (LOOK_AMBIENT_OUTSIDE).
float weight_at(int2 p, float2 size, float z) {
    if ((pc.flags & 32u) == 0u) return 1.0;
    float outside = float((pc.flags >> 8) & 255u) / 100.0;
    return outside >= 1.0 ? 1.0 : lerp(outside, 1.0, saturate(share_at(p, size, z)));
}

[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    if (at.x >= pc.width || at.y >= pc.height) return;
    float2 size = float2(pc.width, pc.height);
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float weight = weight_at(p, size, c.z);
    if (weight <= 0.0) return;
    float3 l = seen(p + int2(-1, 0), size);
    float3 r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size);
    float3 d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? (c - l) : (r - c);
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? (c - u) : (d - c);
    float3 n = normalize(cross(dy, dx) + float3(0.0, 0.0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;

    float open = 1.0;
    float px = min(pc.radius * size.y / (2.0 * pc.tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (pc.strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = float(i) * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((float(i) + 0.5) / float(N)) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            float range_w = saturate(1.0 - vv / (pc.radius * pc.radius));
            if ((pc.flags & 4u) != 0u) {
                range_w *= saturate(1.0 - abs(v.z) / max(0.12 * c.z, 0.20));
            }
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * range_w;
        }
        open = saturate(1.0 - pc.strength * 2.0 * sum / float(N));
    }

    if (pc.constant_val > 0.0) {
        float3 found_const = float3(1.0, 0.98, 0.94) * pc.constant_val * open;
        light_uav[p] = pack_r9g9b9e5(found_const);
        return;
    }

    bool has_estimate = (pc.flags & 8u) != 0u;
    float3 found = 0.0;
    float4 slow_mean = load_cell(CELLS);
    if (has_estimate) {
        float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        float4 sr = 0.0, sg = 0.0, sb = 0.0;
        float wsum = 0.0;
        for (int k = 0; k < 4; k++) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(PX) - 1, int(PY) - 1));
            float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
            float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
            float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / max(c.z, 0.01));
            uint at0 = (uint(q.y) * PX + uint(q.x)) * 3u;
            sr += w * load_point(at0);
            sg += w * load_point(at0 + 1u);
            sb += w * load_point(at0 + 2u);
            wsum += w;
        }
        float3 all = float3(sr.w, sg.w, sb.w) / max(wsum, 1e-6);
        found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / max(wsum, 1e-6);
        found = clamp(found, 0.2 * all, 2.5 * all);
        // The mean of the picture alone would follow the camera again.
        found = lerp(found, pc.memory > 0.0 ? all : slow_mean.rgb, 0.2) * pc.level * open;
    }

    if (pc.least > 0.0) {
        float3 mean_rgb = max(slow_mean.rgb, 0.0);
        float mean_luma = dot(mean_rgb, LUMA);
        float3 tint = (has_estimate && mean_luma > 1e-5)
            ? clamp(mean_rgb / max(mean_luma, 1e-4), 0.6, 1.6)
            : float3(1.0, 0.98, 0.94);
        found = max(found, tint * pc.least * open);
    }

    bool safe_mode = (pc.flags & 2u) != 0u;
    if (safe_mode && bad3(found)) {
        found = float3(1.0, 0.98, 0.94) * pc.least * open;
    }

    float3 was = unpack_r9g9b9e5(light_uav[p]);
    if (safe_mode && bad3(was)) was = 0.0;
    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    float3 titles = was;

    float bound = pc.fresh > 0.0 ? lerp(1.0, pc.most, saturate(slow_mean.a / pc.fresh)) : pc.most;
    float top = safe_mode
        ? max(max(dot(found, LUMA), pc.least) * bound, 1e-6)
        : max(dot(found, LUMA) * bound, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    float3 written = max(was, found);
    if (safe_mode && bad3(written)) written = found;
    light_uav[p] = pack_r9g9b9e5(lerp(titles, written, weight));
}

[[vk::binding(3, 0)]] RWTexture3D<float3> air_uav;

[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    air_uav.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));
    uint at0 = (q.y * PX + q.x) * 3u;
    float3 seen_there = float3(load_point(at0).w, load_point(at0 + 1u).w, load_point(at0 + 2u).w);
    float far_t = float(at.z) / float(d);
    float room = dot(load_cell(CELLS).rgb, LUMA);
    float here = dot(seen_there, LUMA);
    float cap = pc.air * (((pc.flags & 4u) != 0u)
        ? lerp(min(room, here), here, far_t * far_t)
        : lerp(room, here, far_t));
    float3 c = air_uav[at];
    if ((pc.flags & 2u) != 0u && bad3(c)) {
        air_uav[at] = 0.0;
        return;
    }
    // Only in a room (bit 6: it is known whether the camera is in one). Out of
    // doors the title's own light in the fog is right, and held back it leaves
    // far smoke and dust black, which take their fog from this volume alone.
    // Nor where the picture shows what is out of doors, past a door or window.
    float inside = 1.0;
    if ((pc.flags & 64u) != 0u) {
        inside = in_room();
        inside *= lerp(1.0, load_interior(q.y * PX + q.x).y, saturate(2.0 * far_t));
    }
    float has = dot(c, LUMA);
    if (inside > 0.0 && has > cap && has > 1e-6) {
        air_uav[at] = c * lerp(1.0, cap / has, inside);
    }
}

// Indoor shine (`@gloss`, Classic's floor_gloss_fix): with every reflection ray
// a miss, smooth indoor surfaces show the sky. `cache_interior` keeps a 160x90
// map of (depth, share of indoor pixels) out of the scene's stencil, bit 3;
// `clamp_gloss` holds the reflected light of indoor pixels at what the room has.
[[vk::binding(4, 0)]] Texture2D<uint2> stencil_tex;

void store_interior(uint idx, float2 v) {
    vk::RawBufferStore<float2>(pc.interior_bda + uint64_t(idx) * 8u, v, 8);
}

[numthreads(8, 8, 1)]
void cache_interior(uint3 at : SV_DispatchThreadID) {
    if (at.x >= PX || at.y >= PY) return;
    float2 size = float2(pc.width, pc.height);
    float z = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size).z;
    float hits = 0.0;
    if (z < 900.0) {
        uint sw, sh;
        stencil_tex.GetDimensions(sw, sh);
        int2 last = int2(int(sw) - 1, int(sh) - 1);
        int2 c0 = int2((float2(at.xy) + 0.5) * float2(sw, sh) / float2(PX, PY));
        int2 o = max(int2(1, 1), int2(float2(sw, sh) / float2(PX, PY) * 0.35));
        int2 offs[4] = { int2(0, 0), int2(o.x, 0), int2(0, o.y), int2(-o.x, -o.y) };
        for (int i = 0; i < 4; i++) {
            if ((stencil_tex.Load(int3(clamp(c0 + offs[i], int2(0, 0), last), 0)).g & 8u) != 0u) hits += 0.25;
        }
    }
    store_interior(at.y * PX + at.x, float2(z, hits));
}

// How far the camera itself is in a room (0 to 1) and the light of that room,
// out of what stands near it; kept behind the map, slow, for `hold_sparks`,
// `clear_air` and `remember`.
groupshared float4 sh_near[64];

[numthreads(64, 1, 1)]
void near_room(uint gi : SV_GroupIndex) {
    float4 part = 0.0;
    for (uint i = gi; i < PX * PY; i += 64u) {
        float2 cell = load_interior(i);
        float w = saturate(1.0 - cell.x / 15.0);
        float3 lit = float3(load_point(i * 3u).w, load_point(i * 3u + 1u).w, load_point(i * 3u + 2u).w);
        if (bad3(lit)) continue;
        part += float4(w, w * cell.y, w * cell.y * max(dot(lit, LUMA), 0.0), 0.0);
    }
    sh_near[gi] = part;
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0u) return;
    float4 sum = 0.0;
    for (uint k = 0u; k < 64u; k++) sum += sh_near[k];
    float2 was = load_interior(INTERIOR_HDR);
    // Only sky or far away in the picture: nothing learned about here.
    float2 now = sum.x < 40.0 ? float2(0.0, was.y) : float2(sum.y / sum.x, sum.y > 1.0 ? sum.z / sum.y : was.y);
    if (any((asuint(was) & 0x7f800000u) == 0x7f800000u) || was.y <= 0.0) was = now;
    store_interior(INTERIOR_HDR, lerp(was, now, 1.0 - exp(-pc.dt / 0.3)));
}

// The light of small things in the air (the title's atlas of particles). With
// ray tracing off its ambient part is the open sky's in every room, 40 where
// the room has 2, and dust stands out as white dots. `air`: how many times the
// light of the room it may be, `most`: the same of the picture, out of doors.
// A second time over the same light changes nothing.
[numthreads(8, 8, 1)]
void hold_sparks(uint3 at : SV_DispatchThreadID) {
    if (at.x >= pc.width || at.y >= pc.height) return;
    uint raw = light_uav[at.xy];
    if (raw == 0u) return;
    float3 c = unpack_r9g9b9e5(raw);
    // By the strongest colour: red counts for a fifth in LUMA, and dust by a
    // tail light would pass at five times the limit.
    float has = max(c.r, max(c.g, c.b));
    float2 here = load_interior(INTERIOR_HDR);
    float inside = pc.air > 0.0 ? smoothstep(0.35, 0.65, here.x) : 0.0;
    float open_cap = pc.most > 0.0 ? pc.most * max(dot(load_cell(CELLS).rgb, LUMA), 0.0) : 1e6;
    float cap = max(lerp(open_cap, min(open_cap, pc.air * here.y), inside), 1e-3);
    if (has > cap) light_uav[at.xy] = pack_r9g9b9e5(c * (cap / has));
}

// The indoor share at a pixel alone.
float share_at(int2 p, float2 size, float cz) {
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float share = 0.0, sum = 0.0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(PX) - 1, int(PY) - 1));
        float2 cell = load_interior(uint(q.y) * PX + uint(q.x));
        float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
        float w = (b.x * b.y + 1e-3) / (0.035 + abs(cell.x - cz) / max(cz, 0.1));
        share += w * cell.y;
        sum += w;
    }
    return share / max(sum, 1e-5);
}

// The indoor share at a pixel, and the room's light from the direction `r`.
float room(int2 p, float2 size, float cz, float3 r, out float3 light) {
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0.0, sg = 0.0, sb = 0.0;
    float share = 0.0, sum = 0.0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(int(PX) - 1, int(PY) - 1));
        uint i = uint(q.y) * PX + uint(q.x);
        float2 cell = load_interior(i);
        float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
        float w = (b.x * b.y + 1e-3) / (0.035 + abs(cell.x - cz) / max(cz, 0.1));
        share += w * cell.y;
        sr += w * load_point(i * 3u);
        sg += w * load_point(i * 3u + 1u);
        sb += w * load_point(i * 3u + 2u);
        sum += w;
    }
    sum = max(sum, 1e-5);
    float3 all = max(float3(sr.w, sg.w, sb.w) / sum, 0.0);
    float3 toward = all + 1.5 * float3(dot(sr.xyz, r), dot(sg.xyz, r), dot(sb.xyz, r)) / sum;
    toward = clamp(toward, 0.15 * all, 3.0 * all);
    light = lerp(toward, max(load_cell(CELLS).rgb, 0.0), 0.35) * max(pc.level, 0.5);
    return share / sum;
}

[numthreads(8, 8, 1)]
void clamp_gloss(uint3 at : SV_DispatchThreadID) {
    if (at.x >= pc.width || at.y >= pc.height) return;
    float2 size = float2(pc.width, pc.height);
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    if (c.z > 900.0) return;
    float3 raw = unpack_r9g9b9e5(light_uav[p]);
    bool bad = bad3(raw) || (raw.g < 0.5 * min(raw.r, raw.b) && max(raw.r, raw.b) > 0.02);
    float3 sp = bad ? 0.0 : raw;
    float has = dot(sp, LUMA);
    if (!bad && has <= 1e-4) return;
    // Most of the screen, out of doors: the title's own, pink neon as well.
    if (share_at(p, size, c.z) <= 0.20) return;

    float3 l = seen(p + int2(-1, 0), size), rr = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(rr.z - c.z) ? (c - l) : (rr - c);
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? (c - u) : (d - c);
    float3 n = normalize(cross(dy, dx) + float3(0.0, 0.0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 found;
    float indoor = room(p, size, c.z, reflect(normalize(c), n), found);
    float fl = max(dot(found, LUMA), 1e-5);
    float cap = max(((pc.flags & 16u) != 0u ? 2.0 : 1.7) * fl, 0.04);
    bool blue = has > 0.03 && sp.b > 1.22 * max(sp.r, sp.g);
    if (bad || has > cap || (blue && has > fl * 1.15)) {
        float scale = min(cap / max(has, 1e-6), 1.0);
        float3 tint = found * (min(has, cap) / fl);
        float3 kept = lerp(sp * scale, tint, blue ? 0.85 : smoothstep(0.6, 0.15, scale));
        light_uav[p] = pack_r9g9b9e5(lerp(sp, kept, smoothstep(0.20, 0.55, indoor)));
    }
}
