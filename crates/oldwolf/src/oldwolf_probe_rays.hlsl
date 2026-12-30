// The title sends light rays out of points on the screen (screen probes).
// Without its raytracing none of them can hit anything, and the program for
// rays that hit nothing gives every one the sky's light, also deep in a tree.
// This goes along each such ray through the depth picture, right after that
// program, and takes the sky's light from the ones that something stops.

struct Push {
    // The picture's right and up edge and straight ahead, in the world.
    float right_x, right_y, right_z;
    float up_x, up_y, up_z;
    float ahead_x, ahead_y, ahead_z;
    // One over the size in pixels that the places of the probes count in.
    float inv_x, inv_y;
    float near_plane;
    // What is left of the light of a ray that is stopped.
    float left;
    uint probes;
    uint64_t rays_bda;   // per ray a direction, 128 to a probe
    uint64_t probes_bda; // per probe 12 bytes: pixel, depth, normal
    uint64_t light_bda;  // per ray R9G9B9E5
    uint64_t far_bda;    // per ray how far it came, half floats
};

[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0, 0)]] Texture2D<float> depth_tex;

#define STEPS 14u
// A ray that hit nothing is put down as 1000 m.
#define MISSED 500.0

float3 unpack_light(uint v) {
    return float3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(v >> 27u) - 24.0);
}

uint pack_light(float3 c) {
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

// The title's directions: a square of 13 by 13 bits, equal areas on the sphere.
float3 direction(uint word) {
    float2 f = float2(word & 0x1fffu, (word >> 13u) & 0x1fffu) * (2.0 / 8191.0) - 1.0;
    float2 a = abs(f);
    float d = 1.0 - a.x - a.y;
    float r = 1.0 - abs(d);
    float turn = r > 0.0 ? ((a.y - a.x) / r + 1.0) * 0.785398163 : 0.0;
    float flat_ = r * sqrt(max(2.0 - r * r, 0.0));
    float z = 1.0 - r * r;
    return float3(f.x < 0.0 ? -abs(cos(turn)) : abs(cos(turn)),
                  f.y < 0.0 ? -abs(sin(turn)) : abs(sin(turn)), 0.0) * flat_
        + float3(0.0, 0.0, d < 0.0 ? -z : z);
}

// How far the ray gets before the picture has something in its way; -1: nothing.
float stopped(float3 from, float3 along, float2 edge, float noise, uint2 size) {
    float reach = clamp(from.z * 0.35, 2.0, 15.0);
    float first = 0.04 + from.z * 0.012;
    float grow = pow(reach / first, 1.0 / float(STEPS));
    float t = first * lerp(1.0, grow, noise);
    for (uint i = 0u; i < STEPS; i++) {
        float3 p = from + along * t;
        if (p.z < 0.15) return -1.0;
        float2 spot = p.xy / (p.z * edge);
        if (max(abs(spot.x), abs(spot.y)) >= 1.0) return -1.0;
        int2 at = int2(float2(spot.x * 0.5 + 0.5, 0.5 - spot.y * 0.5) * float2(size));
        float there = pc.near_plane / max(depth_tex.Load(int3(min(at, int2(size) - 1), 0)), 1e-7);
        float behind = p.z - there;
        // Thin things are taken as thick as a step, or a ray would jump them.
        if (behind > 0.02 + 0.004 * p.z && behind < 0.25 + t * (grow - 1.0) * 1.5) return t;
        t *= grow;
    }
    return -1.0;
}

// Two rays a lane, for their distances share a word.
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint probe = group.x;
    if (probe >= pc.probes) return;
    uint first = probe * 128u + lane * 2u;
    uint far_word = vk::RawBufferLoad<uint>(pc.far_bda + uint64_t(first) * 2u, 4);
    float2 far = float2(f16tof32(far_word & 0xffffu), f16tof32(far_word >> 16u));
    if (!(far.x > MISSED) && !(far.y > MISSED)) return;

    uint2 place = vk::RawBufferLoad<uint2>(pc.probes_bda + uint64_t(probe) * 12u, 4);
    float z = asfloat(place.y);
    if (!(z > 0.0 && z < 1000.0)) return;
    float3 right = float3(pc.right_x, pc.right_y, pc.right_z);
    float3 up = float3(pc.up_x, pc.up_y, pc.up_z);
    float3 ahead = normalize(float3(pc.ahead_x, pc.ahead_y, pc.ahead_z));
    float2 edge = float2(length(right), length(up));
    right /= edge.x;
    up /= edge.y;
    float2 pixel = float2(place.x & 0x1fffu, (place.x >> 13u) & 0x1fffu) + 0.5;
    float2 spot = float2(pixel.x * pc.inv_x * 2.0 - 1.0, 1.0 - pixel.y * pc.inv_y * 2.0);
    float3 from = float3(spot * edge, 1.0) * z;
    uint2 size;
    depth_tex.GetDimensions(size.x, size.y);

    bool changed = false;
    for (uint k = 0u; k < 2u; k++) {
        if (!(far[k] > MISSED)) continue;
        uint ray = first + k;
        uint word = vk::RawBufferLoad<uint>(pc.rays_bda + uint64_t(ray) * 4u, 4);
        if (int(word) < 0) continue;
        float3 world = direction(word);
        float3 along = float3(dot(world, right), dot(world, up), dot(world, ahead));
        float noise = frac(52.9829189 * frac(0.06711056 * float(ray & 127u) + 0.00583715 * float(probe & 1023u)
            + 0.7548777 * float(word & 63u)));
        float t = stopped(from, along, edge, noise, size);
        if (t < 0.0) continue;
        uint64_t light_at = pc.light_bda + uint64_t(ray) * 4u;
        vk::RawBufferStore<uint>(light_at, pack_light(unpack_light(vk::RawBufferLoad<uint>(light_at, 4)) * pc.left), 4);
        far[k] = t;
        changed = true;
    }
    if (changed) {
        vk::RawBufferStore<uint>(pc.far_bda + uint64_t(first) * 2u, f32tof16(far.x) | (f32tof16(far.y) << 16u), 4);
    }
}
