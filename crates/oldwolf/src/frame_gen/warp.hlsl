#define RS "RootConstants(num32BitConstants=9, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=5), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float t;
    float hud_x1;
    float hud_y1;
    float inv_fw;
    float inv_fh;
    float max_uv_x;
    float max_uv_y;
    float hud_x0;
    float hud_y0;
};
Texture2D<float4> prev_tex : register(t0);
Texture2D<float4> curr_tex : register(t1);
Texture2D<float2> flow_tex : register(t2);
// What `choose_ps` found.
Texture2D<float4> other_tex : register(t3);
Texture2D<float4> weight_tex : register(t4);
SamplerState lin : register(s0);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
static const float3 L = float3(0.299, 0.587, 0.114);
// Texels of the motion (4 pixels each) between the nine that say what the
// surroundings do: close by, and far enough to see past a lamp.
static const float NEAR = 6.0;
static const float FAR = 24.0;
// The same between the nine that compare the frames.
static const float PATCH = 2.5;
// How much worse than the best a motion may fit and still count.
static const float SOFT = 0.1;
// Motions no further apart than this many of its texels are one.
static const float ONE = 0.06;

float2 motion(float2 uv) {
    float2 most = float2(max_uv_x, max_uv_y);
    return clamp(flow_tex.SampleLevel(lin, saturate(uv), 0).xy, -most, most);
}

void order(inout float2 a, inout float2 b) {
    float2 low = min(a, b);
    b = max(a, b);
    a = low;
}

// The motion of the surroundings: the middle of nine.
float2 around(float2 uv, float wide) {
    float2 v[9];
    [unroll] for (int i = 0; i < 9; i++) {
        v[i] = motion(uv + wide * float2(i % 3 - 1, i / 3 - 1) * float2(inv_fw, inv_fh));
    }
    order(v[1], v[2]); order(v[4], v[5]); order(v[7], v[8]);
    order(v[0], v[1]); order(v[3], v[4]); order(v[6], v[7]);
    order(v[1], v[2]); order(v[4], v[5]); order(v[7], v[8]);
    order(v[0], v[3]); order(v[5], v[8]); order(v[4], v[7]);
    order(v[3], v[6]); order(v[1], v[4]); order(v[2], v[5]);
    order(v[4], v[7]); order(v[4], v[2]); order(v[6], v[4]);
    order(v[4], v[2]);
    return v[4];
}

// How badly the two frames agree along `m`, with the patch's own change of
// brightness taken out: a picture that fades in or out, standing still, agrees
// best along zero. (Without that a dark fade matched random patches, and the
// loading screen's picture came out in smears.)
float mismatch(float2 uv, float2 m) {
    float2 a = uv - m * t;
    float2 b = uv + m * (1.0 - t);
    float3 P[9];
    float3 C[9];
    float3 mp = 0;
    float3 mc = 0;
    [unroll] for (int i = 0; i < 9; i++) {
        float2 k = PATCH * float2(i % 3 - 1, i / 3 - 1) * float2(inv_fw, inv_fh);
        P[i] = prev_tex.SampleLevel(lin, saturate(a + k), 0).rgb;
        C[i] = curr_tex.SampleLevel(lin, saturate(b + k), 0).rgb;
        mp += P[i] / 9.0;
        mc += C[i] / 9.0;
    }
    // A fade scales the picture: its contrast too.
    float g = clamp((dot(mc, L) + 0.01) / (dot(mp, L) + 0.01), 0.6, 1.6667);
    float3 e = 0;
    [unroll] for (int j = 0; j < 9; j++) e += abs((P[j] - mp) * g - (C[j] - mc));
    return dot(e, L) / 9.0 + 0.1 * dot(abs(mp * g - mc), L);
}

float inside(float2 uv) {
    return all(uv >= 0.0) && all(uv <= 1.0) ? 1.0 : 0.0;
}

// 1 where both frames show the same: what the title draws over its world (map,
// prompts), or a surface so even that it makes no difference.
float same(float2 uv) {
    float3 d = abs(prev_tex.SampleLevel(lin, saturate(uv), 0).rgb - curr_tex.SampleLevel(lin, saturate(uv), 0).rgb);
    return 1.0 - smoothstep(0.012, 0.03, max(d.x, max(d.y, d.z)));
}

// The picture half way along `m`; `seen` says how far each side shows it. What
// stands still on the screen moves with nothing: a side that would bring it
// here counts little.
float3 along(float2 uv, float2 m, float2 seen) {
    float2 a = saturate(uv - m * t);
    float2 b = saturate(uv + m * (1.0 - t));
    float3 p = prev_tex.SampleLevel(lin, a, 0).rgb;
    float3 c = curr_tex.SampleLevel(lin, b, 0).rgb;
    float3 pd = abs(p - curr_tex.SampleLevel(lin, a, 0).rgb);
    float3 cd = abs(c - prev_tex.SampleLevel(lin, b, 0).rgb);
    float2 moves = 0.2 + smoothstep(0.012, 0.03, float2(max(pd.x, max(pd.y, pd.z)), max(cd.x, max(cd.y, cd.z))));
    float2 side = float2(1.0 - t, t) * (seen + 1e-4) * moves * (float2(inside(uv - m * t), inside(uv + m * (1.0 - t))) + 1e-4);
    return (p * side.x + c * side.y) / (side.x + side.y);
}

bool same_motion(float2 a, float2 b) {
    return length((a - b) / float2(inv_fw, inv_fh)) < ONE;
}

// `b` counts with `a` where they are the same: one picture less to look up.
void join(float2 a, float2 b, inout float wa, inout float wb) {
    if (same_motion(a, b)) {
        wa += wb;
        wb = 0;
    }
}

struct Choice {
    // The motion of the neighbour that moves most, and that of the surroundings.
    float4 others : SV_Target0;
    // How much counts: the motion here, those two, standing still.
    float4 weights : SV_Target1;
};

// Which motion fits where. At the size of the motion: a patch that is compared
// is wider than its texels, so there is nothing finer to find.
[RootSignature(RS)]
Choice choose_ps(V v) {
    float2 here = motion(v.uv);
    // At silhouettes the foreground's motion: the neighbour that moves most.
    float2 next = here;
    [unroll] for (int i = 0; i < 4; i++) {
        float2 m = motion(v.uv + (i < 2 ? float2(i * 2 - 1, 0) : float2(0, i * 2 - 5)) * float2(inv_fw, inv_fh));
        if (dot(m, m) > dot(next, next) * 1.3) next = m;
    }
    float2 region = around(v.uv, NEAR);
    float2 most = around(v.uv, FAR);

    // Every motion's picture counts by how well the frames agree along it, over
    // a patch wider than a leaf: a choice by the pixel left specks in foliage.
    float4 e = mismatch(v.uv, here);
    [branch] if (!same_motion(here, next)) e.y = mismatch(v.uv, next);
    [branch] if (!same_motion(here, region)) e.z = mismatch(v.uv, region);
    [branch] if (!same_motion(here, 0)) e.w = mismatch(v.uv, 0);
    // A motion unlike that of everything around needs a better match: dark leaves
    // on both sides of a lamp agree with each other too.
    float2 texel = float2(inv_fw, inv_fh);
    e += 0.0015 * min(16.0, float4(length((here - most) / texel), length((next - most) / texel), length((region - most) / texel), length(most / texel)));
    float best = min(min(e.x, e.y), min(e.z, e.w));
    float4 w = float4(1.0, 0.7, 1.0, 0.5) * exp2(-(e - best) / (SOFT * best + 0.0006));
    join(here, next, w.x, w.y);
    join(here, region, w.x, w.z);
    join(here, 0, w.x, w.w);
    join(region, next, w.z, w.y);
    join(region, 0, w.z, w.w);
    w /= dot(w, 1.0);
    w *= w > 0.02;
    Choice c;
    c.others = float4(next, region);
    c.weights = w / dot(w, 1.0);
    return c;
}

[RootSignature(RS)]
float4 warp_ps(V v) : SV_Target {
    float3 now = curr_tex.SampleLevel(lin, v.uv, 0).rgb;
    if (v.uv.x >= hud_x0 && v.uv.x < hud_x1 && v.uv.y >= hud_y0 && v.uv.y < hud_y1) {
        return float4(now, 1.0);
    }
    float2 here = motion(v.uv);
    float4 w = weight_tex.SampleLevel(lin, v.uv, 0);
    float3 made = 0;
    [branch] if (w.x > 0.004) {
        // What one side hides: its motion there is another.
        float off = max(0.005, 0.25 * length(here));
        float2 seen = 1.0 - smoothstep(off, 3.0 * off, float2(length(motion(v.uv - here * t) - here), length(motion(v.uv + here * (1.0 - t)) - here)));
        made += w.x * along(v.uv, here, seen);
    }
    [branch] if (w.y + w.z > 0.004) {
        float4 others = other_tex.SampleLevel(lin, v.uv, 0);
        [branch] if (w.y > 0.004) made += w.y * along(v.uv, others.xy, 1.0);
        [branch] if (w.z > 0.004) made += w.z * along(v.uv, others.zw, 1.0);
    }
    [branch] if (w.w > 0.004) made += w.w * along(v.uv, 0, 1.0);
    made /= dot(w * (w > 0.004), 1.0);
    // What stands still on the screen stays; only where that is not so anyway.
    float3 d = abs(made - now);
    [branch] if (max(d.x, max(d.y, d.z)) > 0.004) {
        float stays = same(v.uv);
        [branch] if (stays > 0.0) {
            float near = 0;
            [unroll] for (int k = 0; k < 8; k++) {
                int n = k < 4 ? k : k + 1;
                near += same(v.uv + float2(n % 3 - 1, n / 3 - 1) * 0.25 * float2(inv_fw, inv_fh));
            }
            made = lerp(made, now, stays * smoothstep(3.0, 5.0, near));
        }
    }
    return float4(made, 1.0);
}
