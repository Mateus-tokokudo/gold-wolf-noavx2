// mvfg.hlsl - MVFG frame generation for Gold Wolf (FRAME_GENERATOR=1), ported from LARP's mvfg.hlsl
// (crates/larp-gpu/src/mvfg.rs + mvfg.hlsl, GPL-3.0), itself ported from the PS5 frame generator of the
// same title (ps5-mvfg fork, native/m3b3/mvfg.comp); the rules and their numbers were tuned there
// against real frames. This file is GPL-3.0-or-later, like the rest of this project; credit to the
// LARP / ps5-mvfg authors. One source, compiled once per pass with PASS defined (cs_5_1).
//
// What is the same as LARP: prep, clear, scatter keys (2x2 footprint, the nearest wins), scatter
// motion (the winners), pyramid down (farthest valid child), pyramid up (holes take the parent) and
// resolve (both frames where both see the point, one where only one does, the same place in both for
// shading/text the motion does not describe), at multiplier 2x-6x (FRAME_GEN).
//
// What differs here, honestly: Gold Wolf's frame generation runs on the finished window picture, so
// there are no title motion vectors or depth on this thread yet (wiring the Vulkan upscale hook's
// title MV/depth into this D3D12 thread is a separate, larger integration). Instead:
//  - Motion is this project's own estimated optical flow (frame_gen/flow.hlsl, smoothed, at 1/4 of
//    the picture; that size is rsz here). Convention conversion: the flow F is in UV units and points
//    from frame A (older, t=0) to frame B (newer, t=1), anchored at the midpoint between the two
//    (flow.hlsl compares uv-0.5*F in A with uv+0.5*F in B; warp.hlsl samples A at uv-t*F, B at
//    uv+(1-t)*F). MVFG wants m in rsz pixels pointing from B back to A, anchored at B's texel
//    (A(p+m)=B(p)). So m = -F * rsz, sampled at the midpoint p+0.5*m (two fixed-point iterations in
//    m_of below). The same estimated field stands in for both mvB and mvA (there is no second field),
//    so the resolve checks that compare A's own motion with the scattered one compare this field at
//    the landing place with itself scattered - weaker than with title vectors, but not vacuous.
//  - Depth is a synthetic flat plane (rz = 0.5 everywhere). Every depth comparison therefore ties:
//    prep's nearest-depth dilation and edge rule are dropped (the centre texel is taken), scatter's
//    nearest-wins degenerates to its own tie-break (of equal depth, the slower texel wins), the
//    pyramid fill's farthest-child is any valid child, and resolve's occlusion/fringe tests never
//    fire. Occlusion handling is thus only what the hole/gap logic and the both/one/shade rules give
//    from motion alone. Real title depth would restore the rest without changing these passes.
//  - The picture is the 8-bit window picture (no HDR/PQ path), and our HUD rectangle is copied from
//    frame B unmoved in resolve (instead of LARP's separate interface pass).
//
// Convention (as LARP): t=0 is A, t=1 is B; a generated frame at t samples A at c+t*m and B at
// c-(1-t)*m, m in rsz pixels scaled by osz/rsz. Depth rz: 1 near, 0 far (flat 0.5 here).

cbuffer Constants : register(b0)
{
    uint2 rsz;   // the estimated motion's size (1/4 of the picture); scatter/pyramid size
    uint2 osz;   // the picture's size
    float t;     // this generated frame's time, 0 (A) to 1 (B)
    uint level;  // passes 4 and 5: the finer level of the two
    uint flags;
    uint pad0;
    float4 hud;  // our HUD rectangle in picture pixels (left, top, right, bottom); empty: none
};

// flags (rule switches, as LARP; the host passes 0)
#define F_NOGAP 8u
#define F_NOEDGE 16u
#define F_NOSHADE 32u
#define F_NOCORE 64u
#define F_NOBOTH 128u
#define F_NOFRINGE 0x80000000u

Texture2D<float4> frameA : register(t0);
Texture2D<float4> frameB : register(t1);
// The estimated flow: UV units, A -> B, anchored at the midpoint (see the header).
Texture2D<float2> flow : register(t2);
RWTexture2D<float4> dil : register(u0);
RWBuffer<uint> keys : register(u1);
RWTexture2D<float4> lvl[7] : register(u2);
RWTexture2D<float4> outImg : register(u9);
SamplerState linearClamp : register(s0);

// The synthetic flat depth (see the header): one rz for the whole picture.
static const float FLAT_RZ = 0.5;
float meters(float rz) { return 1.0 / max(rz, 1e-6); }
// MVFG motion at rsz position p (B's texel): -flow * rsz, the flow sampled at the midpoint p+0.5*m
// it is anchored at, iterated twice from m=0 (the first sample is at p itself).
float2 m_of(float2 p)
{
    float2 m = float2(0.0, 0.0);
    [unroll] for (int i = 0; i < 2; ++i)
        m = -flow.SampleLevel(linearClamp, (p + 0.5 + 0.5 * m) / float2(rsz), 0).xy * float2(rsz);
    return m;
}
float rzB(int2 q) { return FLAT_RZ; }
float rzA(int2 q) { return FLAT_RZ; }
float2 mB(int2 q) { return m_of(float2(clamp(q, int2(0, 0), int2(rsz) - 1))); }
// No second field: A's motion is the same estimate (see the header).
float2 mA(int2 q) { return mB(q); }

#if PASS == 1 // ---------------- prep: the estimated flow as MVFG motion ----------------
// LARP dilates B's title motion by nearest depth here; with flat synthetic depth every texel ties,
// so the centre texel's converted motion is taken as it is (the flow is already median/bilateral
// smoothed by flow.hlsl's smooth pass).
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    dil[o] = float4(m_of(float2(o)), FLAT_RZ, 1.0);
}
#elif PASS == 0 // ---------------- clear: keys and level 0 ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    keys[uint(o.y) * rsz.x + uint(o.x)] = 0u;
    lvl[0][o] = float4(0.0, 0.0, 0.0, 0.0);
}
#elif PASS == 2 || PASS == 3 // ---------------- scatter: B's texels to their place at time t ----------------
void splat(float2 pos, uint key, float4 v)
{
    const int2 f = int2(floor(pos));
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = f + int2(j & 1, j >> 1);
        if (q.x < 0 || q.y < 0 || q.x >= int(rsz.x) || q.y >= int(rsz.y))
            continue;
        const uint i = uint(q.y) * rsz.x + uint(q.x);
#if PASS == 2
        uint was;
        InterlockedMax(keys[i], key, was);
#else
        if (keys[i] == key)
            lvl[0][q] = v;
#endif
    }
}
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 o = int2(id.xy);
    if (o.x >= int(rsz.x) || o.y >= int(rsz.y))
        return;
    const float4 v = dil[o];
    if (v.w < 0.5)
        return;
    // The nearest texel wins a place, but depth is B's, and the road just behind a car has come nearer since the time
    // being generated: depths within 20 % tie (log steps), and of those the slower texel wins - what stands still on
    // screen is what was in front.
    uint key = 1u; // the sky (depth 0) still counts
    if (v.z > 0.0)
    {
        const int q = max(int(floor((log2(v.z) + 40.0) * 3.8018)), 0); // 1 / log2(1.2)
        key = ((uint(q) << 8) | uint(255 - min(int(length(v.xy)), 255))) + 1u;
    }
    splat(float2(o) + (1.0 - t) * v.xy, key, float4(v.xy, v.z, 1.0));
}
#elif PASS == 4 // ---------------- pyramid down: each cell = its farthest valid child ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint sw, sh, dw, dh;
    lvl[level].GetDimensions(sw, sh);
    lvl[level + 1].GetDimensions(dw, dh);
    const int2 o = int2(id.xy);
    if (o.x >= int(dw) || o.y >= int(dh))
        return;
    float4 best = float4(0.0, 0.0, 0.0, 0.0);
    float bd = 1e30;
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = o * 2 + int2(j & 1, j >> 1);
        if (q.x >= int(sw) || q.y >= int(sh))
            continue;
        const float4 v = lvl[level][q];
        if (v.w > 0.5 && v.z < bd)
        {
            bd = v.z;
            best = v;
        }
    }
    lvl[level + 1][o] = best;
}
#elif PASS == 5 // ---------------- pyramid up: a hole takes its parent ----------------
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint fw, fh, pw, ph;
    lvl[level].GetDimensions(fw, fh);
    lvl[level + 1].GetDimensions(pw, ph);
    const int2 o = int2(id.xy);
    if (o.x >= int(fw) || o.y >= int(fh))
        return;
    if (lvl[level][o].w > 0.5)
        return;
    const float4 p = lvl[level + 1][min(o / 2, int2(pw, ph) - 1)];
    if (p.w > 0.5)
        lvl[level][o] = float4(p.xyz, 1.0);
}
#elif PASS == 6 // ---------------- resolve: the generated frame at time t ----------------
// Colors are worked on in "8-bit units", 0..255 of the window picture's encoding, so every
// threshold means what it meant on the PS5.
float4 enc(float4 c) { return c * 255.0; }
float4 fetch(Texture2D<float4> s, int2 q) { return enc(s.Load(int3(clamp(q, int2(0, 0), int2(osz) - 1), 0))); }
float4 bilinear(Texture2D<float4> s, float2 q) { return enc(s.SampleLevel(linearClamp, q / float2(osz), 0.0)); }
float3 lp5(Texture2D<float4> s, float2 q)
{
    const int2 c = int2(q);
    float3 a = float3(0.0, 0.0, 0.0);
    for (int k = 0; k < 5; ++k)
    {
        const int2 off = k == 0 ? int2(0, 0) : int2((k & 1) != 0 ? 8 : -8, k > 2 ? 8 : -8);
        a += fetch(s, c + off).rgb;
    }
    return a / 5.0;
}
float4 out_of(float3 c, float a) { return float4(saturate(c / 255.0), a / 255.0); }
// is a texel next to this one clearly nearer than zP? (a background sample taken right beside something nearer
// carries its color: soft edges)
bool near_edge(bool inA_, int2 q, float zP)
{
    for (int k = 0; k < 4; ++k)
    {
        const int2 n = q + (k == 0 ? int2(1, 0) : k == 1 ? int2(-1, 0) : k == 2 ? int2(0, 1) : int2(0, -1));
        if (meters(inA_ ? rzA(n) : rzB(n)) < zP * 0.8 - 0.1)
            return true;
    }
    return false;
}
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    const int2 p = int2(id.xy);
    if (p.x >= int(osz.x) || p.y >= int(osz.y))
        return;
    // Our HUD stays where it is: the real (newer) frame's, unmoved.
    if (float(p.x) >= hud.x && float(p.x) < hud.z && float(p.y) >= hud.y && float(p.y) < hud.w)
    {
        outImg[p] = frameB.Load(int3(p, 0));
        return;
    }
    const float2 sc = float2(osz) / float2(rsz);
    const float2 scA = sc; // one estimated field for both frames
    const int2 r = clamp(int2(float2(p) / sc), int2(0, 0), int2(rsz) - 1);
    float4 v = lvl[0][r];
    // no motion found at any pyramid level (a band wider than the coarsest cell where the scene enters the frame while
    // turning): B's own motion here
    if (v.w < 0.5)
        v = float4(mB(r), rzB(r), 1.0);
    const bool hole = keys[uint(r.y) * rsz.x + uint(r.x)] == 0u;
    // A gap because B's part has left the frame, not because something covers it (at speed: a line and a box along the
    // bottom and right): B's own motion continued past the frame edge, followed back to the last place inside the frame.
    bool offB = false;
    if (hole && (flags & F_NOCORE) == 0u)
    {
        float2 M = v.xy;
        const float2 pr = (float2(p) + 0.5) / sc, rlim = float2(rsz);
        for (int it = 0; it < 4 && !offB; ++it)
        {
            const float2 d = (1.0 - t) * M;
            float2 q = pr - d;
            const bool out_ = !(all(q >= float2(0.0, 0.0)) && all(q < rlim));
            if (out_)
            {
                float s = 1.0;
                if (q.x < 0.5)
                    s = min(s, (pr.x - 0.5) / max(d.x, 1e-3));
                if (q.x > rlim.x - 0.5)
                    s = min(s, (pr.x - (rlim.x - 0.5)) / min(d.x, -1e-3));
                if (q.y < 0.5)
                    s = min(s, (pr.y - 0.5) / max(d.y, 1e-3));
                if (q.y > rlim.y - 0.5)
                    s = min(s, (pr.y - (rlim.y - 0.5)) / min(d.y, -1e-3));
                q = pr - max(s, 0.0) * d;
            }
            const int2 iq = clamp(int2(q), int2(0, 0), int2(rsz) - 1);
            const float2 n = mB(iq);
            if (out_ && length(n - M) < 0.25 * length(M) + 2.0)
            {
                offB = true;
                v.xyz = float3(n, rzB(iq));
            }
            M = n;
        }
    }
    // A gap (nothing of B lands here: it was hidden in B, so it is background). The pyramid's fill often hands it the
    // motion of the object that left, a block-shaped ghost beside the character on camera turns. Candidates: that fill,
    // then A's own motion followed to this place; a candidate is valid when A, where it lands, moves the way it
    // assumes; of the valid ones the farthest wins.
    if (hole && !offB && (flags & F_NOGAP) == 0u)
    {
        float2 cm = v.xy;
        float3 best = v.xyz, near_ = v.xyz;
        float best_z = -1.0, near_r = 1e30;
        for (int it = 0; it < 5; ++it)
        {
            const float2 q = ((float2(p) + 0.5) / sc + t * cm) * (sc / scA);
            const bool in_ = all(q >= float2(0.0, 0.0)) && all(q < float2(rsz));
            const int2 iq = clamp(int2(q), int2(0, 0), int2(rsz) - 1);
            const float2 am = mA(iq);
            const float ad = rzA(iq);
            const float rr = length(am - cm);
            if (in_ && rr < near_r)
            {
                near_r = rr;
                near_ = float3(cm, ad);
            }
            if (in_ && rr < max(2.0, 0.25 * length(cm)) && meters(ad) > best_z)
            {
                best_z = meters(ad);
                best = float3(cm, ad);
            }
            cm = am;
        }
        v.xyz = best_z >= 0.0 ? best : near_;
    }
    const float2 m = v.xy * sc;
    const float2 c = float2(p) + 0.5;
    const float2 qA = c + t * m;
    const float2 qB = c - (1.0 - t) * m;
    const float4 cA = bilinear(frameA, qA);
    const float4 cB = bilinear(frameB, qB);
    const float2 lim = float2(osz);
    const bool inA = all(qA >= float2(0.0, 0.0)) && all(qA < lim);
    const bool inB = all(qB >= float2(0.0, 0.0)) && all(qB < lim);
    bool visA = inA;
    float softA = 1.0; // A's share, lowered step by step as A's own motion disagrees (a hard switch showed as outlines)
    float2 mA_land = float2(1e4, 1e4); // A's own motion where the A sample lands (unknown: huge)
    const bool visB0 = !hole && inB;
    if (visA)
    {
        // is the point hidden in A by something nearer, or did A show something much farther there?
        const int2 ra = clamp(int2(qA / scA), int2(0, 0), int2(rsz) - 1);
        mA_land = mA(ra);
        const float zA = meters(rzA(ra)), zP = meters(v.z);
        // the far limit grows with the motion: a road rushing at the camera is 2-3 m farther in A than in B
        const float far_k = (flags & F_NOCORE) == 0u ? length(m) / 150.0 : 0.0;
        visA = zA > zP * 0.97 - 0.05 && zA < zP * (1.3 + far_k) + 1.0;
        // a car's bumper and the road under it are almost equally far: compare A's own motion there too
        if (visA && visB0)
        {
            const float lim_m = max(4.0, 0.6 * length(v.xy));
            softA = 1.0 - saturate((length(mA_land - v.xy) - lim_m) / (0.5 * lim_m));
        }
    }
    const float dA0 = rzA(int2(float2(p) / scA));
    bool visB = visB0;
    // the character's outline as a hairline in the sky on both sides on camera turns: one sample lands right beside
    // the character in its frame and carries the soft edge; the other frame has a clean sample: use that one alone
    if (visA && visB && (flags & F_NOFRINGE) == 0u)
    {
        const float zE = meters(v.z);
        const bool eA = near_edge(true, int2(qA / scA), zE);
        const bool eB = near_edge(false, int2(qB / sc), zE);
        if (eA && !eB)
            visA = false;
        else if (eB && !eA)
            visB = false;
    }
    // near the edge of the frame a sample fades out, so the line where one frame stops having the scene does not show
    const float few = (flags & F_NOCORE) == 0u ? 200.0 : 48.0;
    const float fA = saturate(min(min(qA.x, lim.x - qA.x), min(qA.y, lim.y - qA.y)) / few);
    const float fB = saturate(min(min(qB.x, lim.x - qB.x), min(qB.y, lim.y - qB.y)) / few);
    const float shA = visA ? (1.0 - t) * softA * max(fA, 0.02) : 0.0;
    const float shB = visB ? t * max(fB, 0.02) : 0.0;
    // neither usable: if only one of the two samples is inside the frame, take that one
    const float wNone = inA != inB ? (inA ? 1.0 : 0.0) : 1.0 - t;
    const float wA = (shA + shB) > 0.0 ? shA / (shA + shB) : wNone;
    float4 o = cA * wA + cB * (1.0 - wA);
    const float4 a0 = fetch(frameA, p), b0 = fetch(frameB, p);
    const float3 dd = abs(a0.rgb - b0.rgb);
    const float du = max(dd.r, max(dd.g, dd.b));
    // Shading that stays in place on screen while the ground under it moves (the car's shadow, its contact strip): the
    // title's motion is the ground's, so the warp carries lit road into the shadow and the dark strip down the road.
    // Where only one frame gives the sample, or the two disagree, and the same place is about equally bright in both
    // real frames, take that place itself.
    if ((flags & F_NOSHADE) == 0u)
    {
        bool want = false;
        float kdis = 1.0;
        if (visA && visB && wA > 0.05 && wA < 0.95 && (flags & (F_NOCORE | F_NOBOTH)) == 0u)
        {
            const float3 dw3 = abs(cA.rgb - cB.rgb);
            kdis = saturate((max(dw3.r, max(dw3.g, dw3.b)) - 10.0) / 10.0);
            if (min(fA, fB) < 1.0)
                kdis = max(kdis, saturate((abs(wA - 0.5) * 2.0 - 0.1) / 0.8));
            want = kdis > 0.0;
        }
        else if (wA <= 0.05 && !hole && inA && inB)
            want = length(mA_land) * sc.x < 16.0;
        else if (wA >= 0.95 && hole && inA)
        {
            want = !inB;
            if (inB)
            {
                const float2 mBq = mB(int2(qB / sc));
                want = length(mBq - v.xy) < 0.35 * length(v.xy) + 2.0;
                // B moves faster there than the guess: followed with B's own motion, this place is past the frame edge
                if (!want && (flags & F_NOCORE) == 0u)
                {
                    const float2 u = c - (1.0 - t) * mBq * sc;
                    want = !(all(u >= float2(0.0, 0.0)) && all(u < lim));
                }
            }
        }
        if (want)
        {
            const float3 A0 = lp5(frameA, float2(p)), B0 = lp5(frameB, float2(p));
            const float3 d0 = abs(A0 - B0);
            const float kst = kdis * (1.0 - saturate((max(d0.r, max(d0.g, d0.b)) - 6.0) / 6.0));
            if (kst > 0.0 && (flags & F_NOCORE) == 0u)
                o.rgb = lerp(o.rgb, a0.rgb * (1.0 - t) + b0.rgb * t, kst);
            else if (kst > 0.0)
            {
                const float3 Aw = lp5(frameA, qA), Bw = lp5(frameB, qB);
                o.rgb = clamp(o.rgb + kst * ((A0 * (1.0 - t) + B0 * t) - (Aw * wA + Bw * (1.0 - wA))), 0.0, 255.0);
            }
        }
    }
    // B's part is past the frame edge and A, where the sample lands, shows something that stands still on screen (the
    // car): neither frame has this place, so the same place in both
    if (offB && inA && length(mA_land) * sc.x < 24.0 && length(mA_land - v.xy) > 0.6 * length(v.xy))
        o = a0 * (1.0 - t) + b0 * t;
    // a thin near thing (a pole, a wire) passing between its places in A and B: both frames show the far background
    const float z0 = min(meters(dA0), meters(rzB(r)));
    const bool thin = visA && visB && z0 > 15.0 && meters(v.z) < z0 * 0.9;
    // text that is not in the title's interface plane (subtitles): the place and at least three of its four neighbors
    // 2 px away unchanged between A and B
    bool text_here = false;
    if (du < 2.5 && length(m) > 2.0 && !thin)
    {
        int ns = 0;
        for (int k = 0; k < 4; ++k)
        {
            const int2 n = p + (k == 0 ? int2(2, 0) : k == 1 ? int2(-2, 0) : k == 2 ? int2(0, 2) : int2(0, -2));
            const float3 dn = abs(fetch(frameA, n).rgb - fetch(frameB, n).rgb);
            ns += max(dn.r, max(dn.g, dn.b)) < 2.5 ? 1 : 0;
        }
        text_here = ns >= 3;
    }
    if (text_here)
        o = (a0 + b0) * 0.5;
    // overlays the vectors do not describe: both warped samples valid but clearly disagreeing while the same place
    // barely changed -> the same place
    else if (visA && visB && !thin)
    {
        const float3 dwv = abs(cA.rgb - cB.rgb);
        const float dw = max(dwv.r, max(dwv.g, dwv.b));
        if (du < 0.25 * dw && du < 24.0 && dw > 48.0)
            o = a0 * (1.0 - t) + b0 * t;
    }
    outImg[p] = out_of(o.rgb, b0.a);
}
#endif
