// Reflections of water, cars and wet ground for the rays that found nothing.
// The title's own way over the screen is short, and what it does not find there
// its raytracing finds, which we do not have: such a ray gets the sky. This
// goes along those rays through the picture of distances as far as it reaches,
// and a bit over its edges, where the picture is taken as going on mirrored.

struct Push {
    uint64_t camera_bda;      // the title's constants of the camera
    uint64_t light_scale_bda; // what the picture of light is multiplied with
    uint64_t out_scale_bda;   // what the title multiplies its own results with
    // The share of the missed rays that are followed, 0 to 1.
    float share;
    // 0: the light of the last picture, moved to this one. Else of this one,
    // as it is before the water; 2: the rays come from water.
    uint kind;
    uint turn;
    uint count; // whether `counts` is wanted of this one
    // Where the picture is indoors (`cache_interior`), 0: not known, and the
    // light of the room by kind. A ray lost indoors gets that, not the sky.
    uint64_t interior_bda;
    uint64_t room_bda;
};

[[vk::push_constant]] ConstantBuffer<Push> pc;
[[vk::binding(0, 0)]] Texture2D<uint> normals;    // per ray, 12 and 12 bits; top two bits 1: no ray
[[vk::binding(1, 0)]] Texture2D<float> starts;    // how far ahead the ray starts
[[vk::binding(2, 0)]] Texture2D<float> found;     // how far it came, below 0: nothing there
[[vk::binding(3, 0)]] Texture2D<float> distances; // of the picture, ahead, the sign is a mark
[[vk::binding(4, 0)]] Texture2D<float4> light;
[[vk::binding(5, 0)]] Texture2D<float2> moved;    // in pixels, to the last picture
[[vk::binding(6, 0)]] [[vk::image_format("unknown")]] RWTexture2D<float4> result;
// Per kind: rays followed, those without a camera, found, written. Then the rays
// that got the light of the room, how bright that is, as a float's bits, those of
// glass, those of them in a room, and those of no glass, for kind 0 and 1.
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> counts;

void tell(uint what) {
    if (pc.count != 0u) InterlockedAdd(counts[min(pc.kind, 2u) * 4u + what], 1u);
}

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

bool bad(float3 c) {
    return any((asuint(c) & 0x7f800000u) == 0x7f800000u);
}

float brightness() {
    return vk::RawBufferLoad<float>(pc.light_scale_bda, 4) * vk::RawBufferLoad<float>(pc.out_scale_bda + 4u, 4);
}

// Distance and share of indoor pixels, of a coarse picture.
#define PX 160
#define PY 90

float2 interior(int2 at) {
    at = clamp(at, int2(0, 0), int2(PX - 1, PY - 1));
    return vk::RawBufferLoad<float2>(pc.interior_bda + uint64_t(uint(at.y) * PX + uint(at.x)) * 8u, 8);
}

// The same at a pixel `z` ahead, by the places around it that are as far.
float indoors(float2 uv, float z) {
    float2 g = uv * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float share = 0.0, sum = 0.0;
    for (int k = 0; k < 4; k++) {
        float2 cell = interior(g0 + int2(k & 1, k >> 1));
        float2 b = float2((k & 1) != 0 ? f.x : (1.0 - f.x), (k >> 1) != 0 ? f.y : (1.0 - f.y));
        float w = (b.x * b.y + 1e-3) / (0.035 + abs(cell.x - z) / max(z, 0.1));
        share += w * cell.y;
        sum += w;
    }
    return share / max(sum, 1e-5);
}

// Behind the light of the room: on which side the camera is, 0 out of doors and
// 1 in a room, and whether that was ever told. Then the places of the last
// pictures that were seen through glass, a bit for each, per kind of rays.
#define SIDE_AT 32u
#define PANES_AT 48u

// How much of what the picture has at a ray's place is behind a pane there.
// The rays of their own pass (kind 1) start at panes, and a blind may hang close
// behind one; the others are of half the size, and a steep floor differs a bit.
float glass_at(float2 uv, float z) {
    uint2 whole;
    distances.GetDimensions(whole.x, whole.y);
    float there = abs(distances.Load(int3(int2(uv * float2(whole)), 0)));
    float2 least = pc.kind == 1u ? float2(0.003, 0.01) : float2(0.02, 0.06);
    return smoothstep(least.x, least.y, (there - z) / z);
}

// Glass is not in the map: that has what is seen through it. From the street a
// shop's window took the dark of the shop, in pieces, and in a hall the panes
// of the stairs had squares. A pane that is seen mirrors the camera's side of it.
float indoors_at(float2 uv, float z) {
    float glass = glass_at(uv, z);
    if (pc.count != 0u && glass <= 0.0) InterlockedAdd(counts[16u + min(pc.kind, 1u)], 1u);
    if (glass <= 0.0) return indoors(uv, z);
    float side = smoothstep(0.45, 0.55, vk::RawBufferLoad<float>(pc.room_bda + SIDE_AT, 4));
    if (pc.count != 0u) {
        InterlockedAdd(counts[14], 1u);
        if (side > 0.5) InterlockedAdd(counts[15], 1u);
    }
    return lerp(indoors(uv, z), side, glass);
}

// The light of the room, of the indoor surfaces in the picture. The middle of
// the logarithms: a few lamps, or a floor that shines too much, hardly count,
// and what is behind a window is not indoors.
#define RX 64u
#define RY 36u
#define ROOM_LEAST 100.0

groupshared float4 sh_color[64];
groupshared float sh_log[64];
groupshared float3 sh_side[64]; // indoors, out of doors, behind a pane

// On which side the camera is now. Close to a door its frame, which is the
// room's, and the room behind the pane fill the picture: what is seen through
// glass tells nothing, and to go in takes a picture that is the room's nearly all.
float2 side_of(float3 seen, float2 was) {
    float known = seen.x + seen.y;
    if (known < 0.05 * (known + seen.z)) return was;
    float share = seen.x / known;
    if (was.y <= 0.0) return float2(share > 0.5 ? 1.0 : 0.0, 1.0);
    float to = was.x > 0.5 ? 1.0 : 0.0;
    if (share < 0.5) to = 0.0;
    else if (share > 0.85 && seen.x > 0.6 * (known + seen.z)) to = 1.0;
    return float2(was.x + clamp(to - was.x, -1.0 / 12.0, 1.0 / 12.0), 1.0);
}

[numthreads(64, 1, 1)]
void room(uint gi : SV_GroupIndex) {
    uint2 lit, rays;
    light.GetDimensions(lit.x, lit.y);
    normals.GetDimensions(rays.x, rays.y);
    uint mine = min(pc.kind, 1u);
    uint64_t panes_at = pc.room_bda + PANES_AT + uint64_t(gi) * 8u;
    uint2 others = vk::RawBufferLoad<uint2>(panes_at + uint64_t(1u - mine) * 512u, 8);
    uint2 panes = 0u;
    float3 side = 0.0;
    float4 color = 0.0;
    float logs = 0.0;
    for (uint i = gi; i < RX * RY; i += 64u) {
        float2 uv = (float2(i % RX, i / RX) + 0.5) / float2(RX, RY);
        float2 cell = interior(int2(uv * float2(PX, PY)));
        int2 ray = int2(uv * float2(rays));
        uint word = normals.Load(int3(ray, 0));
        uint bit = 1u << ((i / 64u) & 31u);
        bool low = i / 64u < 32u;
        if (countbits(word) != 32u && word >> 30u != 1u) {
            float z = starts.Load(int3(ray, 0));
            if (z > 0.05 && z < 3000.0 && glass_at(uv, z) > 0.5) {
                if (low) panes.x |= bit; else panes.y |= bit;
            }
        }
        uint pane = low ? (panes.x | others.x) & bit : (panes.y | others.y) & bit;
        // What is near tells more; the sky is out of doors.
        float w = max(1.0 - cell.x / 15.0, 0.2);
        side += pane != 0u ? float3(0.0, 0.0, w) : float3(w * cell.y, w * (1.0 - cell.y), 0.0);
        if (cell.y < 0.75) continue;
        float3 c = light.Load(int3(int2(uv * float2(lit)), 0)).rgb;
        if (bad(c)) continue;
        c = max(c, 0.0);
        float l = dot(c, LUMA) + 1e-5;
        color += float4(c / l, 1.0);
        logs += log2(l);
    }
    vk::RawBufferStore<uint2>(panes_at + uint64_t(mine) * 512u, panes, 8);
    sh_side[gi] = side;
    sh_color[gi] = color;
    sh_log[gi] = logs;
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0u) return;
    for (uint k = 1u; k < 64u; k++) {
        side += sh_side[k];
        color += sh_color[k];
        logs += sh_log[k];
    }
    uint64_t to = pc.room_bda + uint64_t(min(pc.kind, 1u)) * 16u;
    float4 was = vk::RawBufferLoad<float4>(to, 16);
    float4 now = 0.0;
    if (color.w >= ROOM_LEAST) {
        now = float4(color.rgb / color.w * exp2(logs / color.w) * brightness(), 1.0);
        if (bad(now.rgb)) now = 0.0;
        else if (was.w > 0.0 && !bad(was.rgb)) now.rgb = lerp(was.rgb, now.rgb, 0.15);
    }
    vk::RawBufferStore<float4>(to, now, 16);
    // Once a picture, by the pass the panes' own rays are in.
    if (mine == 1u) {
        float2 before = vk::RawBufferLoad<float2>(pc.room_bda + SIDE_AT, 8);
        vk::RawBufferStore<float2>(pc.room_bda + SIDE_AT, side_of(side, before), 8);
    }
    if (pc.count != 0u) counts[13] = asuint(dot(now.rgb, LUMA));
}

#define STEPS 36u
#define FARTHEST 400.0
// Water alone goes on after that, in steps that grow by this much: up to there
// a far shore stands nearly still along the ray, and a few looks find it.
#define FAR_STEPS 4u
#define FAR_GROW 3.0
// How much of half the picture's size is made up beyond its edge.
#define BEYOND 1.2
// Only what stands within about this many metres goes on there. A far shore does
// not: from the air whole pieces of the sea took its dark colour.
#define BEYOND_FAR 40.0
// A ray that stays behind things to its end met what they hide, not the sky:
// it takes the thing it went by closest to, up to this share of the distance.
#define CLOSE 0.4

float3 normal_of(uint w) {
    float2 f = float2(w & 0xfffu, (w >> 12u) & 0xfffu) * (2.0 / 4095.0) - 1.0;
    float3 n = float3(f, 1.0 - abs(f.x) - abs(f.y));
    float under = saturate(-n.z);
    n.xy += float2(n.x >= 0.0 ? -under : under, n.y >= 0.0 ? -under : under);
    return normalize(n);
}

float noise(uint2 at, uint turn) {
    uint v = (at.x * 0x9E3779B1u) ^ (at.y * 0x85EBCA77u) ^ (turn * 0xC2B2AE3Du);
    v = (v ^ (v >> 15u)) * 0x2C1B3C6Du;
    v = (v ^ (v >> 12u)) * 0x297A2D39u;
    return float((v ^ (v >> 15u)) >> 8u) / 16777216.0;
}

// Mirrored at the edges of the picture.
float2 inside(float2 spot) {
    return sign(spot) * max(1.0 - abs(1.0 - abs(spot)), 0.0);
}

int2 pixel(float2 spot, float2 size) {
    float2 uv = float2(spot.x * 0.5 + 0.5, 0.5 - spot.y * 0.5);
    return int2(clamp(uv * size, 0.0, size - 1.0));
}

// The surface the ray starts from: a point of it and its up.
static float3 from;
static float3 surface;
static float made_up; // how far ahead a thing beyond the edge may be, of this ray

// How far the ray is behind what the picture has at its place; below 0 also
// over the surface it comes from, which a far, flat look at it would find.
float behind(float3 p, float2 edge, float2 size, out float2 spot) {
    spot = p.xy / (p.z * edge);
    int2 at = pixel(inside(spot), size);
    float there = abs(distances.Load(int3(at, 0)));
    if (max(abs(spot.x), abs(spot.y)) >= 1.0 && there > made_up) return -1.0;
    float2 middle = (float2(at) + 0.5) / size;
    float3 seen = float3(float2(middle.x * 2.0 - 1.0, 1.0 - middle.y * 2.0) * edge, 1.0) * there;
    float high = dot(seen - from, surface);
    return high > 0.03 + 0.003 * there ? p.z - there : -1.0;
}

// Follows the ray. False: it is as lost as before.
bool follow(uint3 id, uint2 rays, uint word, float z) {
    if (noise(id.xy, pc.turn + 71u) >= pc.share) return false;
    tell(0u);

    // The picture's right and up edge and straight ahead: a row for each of the
    // world's x, y and z.
    float3 x = vk::RawBufferLoad<float3>(pc.camera_bda + 0x10u, 4);
    float3 y = vk::RawBufferLoad<float3>(pc.camera_bda + 0x1Cu, 4);
    float3 w = vk::RawBufferLoad<float3>(pc.camera_bda + 0x28u, 4);
    float3 right = float3(x.x, y.x, w.x);
    float3 up = float3(x.y, y.y, w.y);
    float3 ahead = float3(x.z, y.z, w.z);
    float2 edge = float2(length(right), length(up));
    float one = length(ahead);
    // Else these are no camera's constants.
    if (!(one > 0.9 && one < 1.1 && all(edge > 0.02) && all(edge < 8.0))) {
        tell(1u);
        return false;
    }
    ahead /= one;
    right /= edge.x;
    up /= edge.y;
    float2 uv = (float2(id.xy) + 0.5) / float2(rays);
    from = float3(float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * edge, 1.0) * z;
    float3 n = normal_of(word);
    n = float3(dot(n, right), dot(n, up), dot(n, ahead));
    float3 along = reflect(normalize(from), n);
    // Water lies flat, whatever way its waves lean.
    surface = pc.kind == 2u ? float3(right.z, up.z, ahead.z) : n;

    // Between half and one and a half of it, so that no edge shows.
    made_up = BEYOND_FAR * (0.5 + noise(id.xy, pc.turn + 53u));

    uint2 whole;
    distances.GetDimensions(whole.x, whole.y);
    float2 size = float2(whole);
    float first = 0.05 + z * 0.01;
    float grow = pow(FARTHEST / first, 1.0 / float(STEPS));
    float t = first * lerp(1.0, grow, noise(id.xy, pc.turn));
    float before = 0.0;
    float was = -1.0;
    float2 spot = 0.0;
    bool hit = false;
    float closest = CLOSE;
    float2 close = 0.0;
    uint steps = STEPS + (pc.kind == 2u ? FAR_STEPS : 0u);
    for (uint i = 0u; i < steps && !hit; i++) {
        float3 p = from + along * t;
        if (p.z < 0.1) break;
        float2 here;
        float now = behind(p, edge, size, here);
        if (max(abs(here.x), abs(here.y)) >= 1.0 + BEYOND) break;
        spot = here;
        if (now > 0.0 && now < closest * p.z) {
            closest = now / p.z;
            close = here;
        }
        if (now > 0.0 && was <= 0.0) {
            // Came behind something in this step: find the place.
            float a = before, b = t, last = now;
            float2 there = spot;
            for (uint k = 0u; k < 5u; k++) {
                float m = 0.5 * (a + b);
                float v = behind(from + along * m, edge, size, there);
                if (v > 0.0) { b = m; last = v; spot = there; } else { a = m; }
            }
            // Else it only went by behind the thing.
            hit = last < 0.3 + 0.06 * (from.z + along.z * b);
        }
        was = now;
        before = t;
        t *= i + 1u < STEPS ? grow : FAR_GROW;
    }
    if (!hit) {
        if (!(was > 0.0 && closest < CLOSE)) return false;
        spot = close;
    }

    tell(2u);

    // The farther beyond the edge, the less is known: the more keep the sky.
    float over = max(max(abs(spot.x), abs(spot.y)) - 1.0, 0.0) / BEYOND;
    if (noise(id.xy, pc.turn + 29u) < over * over) return false;

    float2 at = inside(spot);
    if (pc.kind == 0u) {
        float2 pixels = moved.Load(int3(pixel(at, size), 0));
        at += float2(pixels.x, -pixels.y) * 2.0 / size;
        if (max(abs(at.x), abs(at.y)) >= 1.0) return false;
    }
    uint2 lit;
    light.GetDimensions(lit.x, lit.y);
    float3 c = light.Load(int3(pixel(at, float2(lit)), 0)).rgb;
    c *= brightness();
    if (bad(c)) return false;
    result[id.xy] = float4(max(c, 0.0), 0.0);
    tell(3u);
    return true;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 rays;
    normals.GetDimensions(rays.x, rays.y);
    if (any(id.xy >= rays)) return;
    uint word = normals.Load(int3(id.xy, 0));
    // As the title's own program for lost rays tells them.
    // Not `word == 0xffffffff`: the RX 580's driver then takes it for that in all
    // that follows, for every ray, and each surface looks down.
    if (countbits(word) == 32u || word >> 30u == 1u) return;
    if (!(found.Load(int3(id.xy, 0)) < 0.0)) return;
    float z = starts.Load(int3(id.xy, 0));
    if (!(z > 0.05 && z < 3000.0)) return;
    if (follow(id, rays, word, z)) return;
    if (pc.interior_bda == 0 || pc.kind == 2u) return;
    float4 lit = vk::RawBufferLoad<float4>(pc.room_bda + uint64_t(min(pc.kind, 1u)) * 16u, 16);
    if (!(lit.w > 0.0)) return;
    float inner = indoors_at((float2(id.xy) + 0.5) / float2(rays), z);
    // What stands upright is a boundary of the room: a door's pane that is itself
    // in the picture of distances, or a shop's front. The map has it in the room,
    // in part and not the same part from every place; seen from the street it
    // mirrors the street. Floors and counters behind it keep their room.
    float side = smoothstep(0.45, 0.55, vk::RawBufferLoad<float>(pc.room_bda + SIDE_AT, 4));
    inner *= lerp(1.0, side, 1.0 - smoothstep(0.5, 0.8, normal_of(word).z));
    if (noise(id.xy, pc.turn + 97u) >= smoothstep(0.2, 0.55, inner)) return;
    result[id.xy] = float4(lit.rgb, 0.0);
    if (pc.count != 0u) InterlockedAdd(counts[12], 1u);
}
