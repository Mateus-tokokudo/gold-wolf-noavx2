#define RS "RootConstants(num32BitConstants=8, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=5), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP), StaticSampler(s1, filter=FILTER_MIN_MAG_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Params : register(b0) {
    float inv_w;
    float inv_h;
    float coarse_inv_w;
    float coarse_inv_h;
    float fine_inv_w;
    float fine_inv_h;
    float mode;
    float pad0;
};
Texture2D<float2> prev_lvl : register(t0);
Texture2D<float2> curr_lvl : register(t1);
Texture2D<float2> coarse_flow : register(t2);
Texture2D<float2> prev_fine : register(t3);
Texture2D<float2> curr_fine : register(t4);
SamplerState lin : register(s0);
SamplerState pt : register(s1);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
// How far patches of `n` differ, by `d`, the differences of their texels: what
// they differ by as a whole counts little, or a lamp that brightens between the
// frames matches some other bright spot far away.
// (Unrolled: arrays with an index of their own are slow on small cards.)
#define APART(N) \
float apart(float2 d[N]) { \
    float2 mean = 0; \
    [unroll] for (int i = 0; i < N; i++) mean += d[i]; \
    mean /= N; \
    float2 s = 0; \
    [unroll] for (int j = 0; j < N; j++) s += abs(d[j] - mean); \
    s = s / N + 0.25 * abs(mean); \
    return s.x + 0.35 * s.y; \
}
APART(5)
APART(9)
bool oob(float2 uv) {
    return uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0;
}
float oob_pen(float2 p, float2 c) {
    bool op = oob(p);
    bool oc = oob(c);
    if (op && oc) return 0.15;
    if (op || oc) return 0.02;
    return 0.0;
}
void swap_pair(inout float a, inout float b) {
    float mn = min(a, b);
    float mx = max(a, b);
    a = mn;
    b = mx;
}
float median9(float v[9]) {
    swap_pair(v[1], v[2]); swap_pair(v[4], v[5]); swap_pair(v[7], v[8]);
    swap_pair(v[0], v[1]); swap_pair(v[3], v[4]); swap_pair(v[6], v[7]);
    swap_pair(v[1], v[2]); swap_pair(v[4], v[5]); swap_pair(v[7], v[8]);
    swap_pair(v[0], v[3]); swap_pair(v[5], v[8]); swap_pair(v[4], v[7]);
    swap_pair(v[3], v[6]); swap_pair(v[1], v[4]); swap_pair(v[2], v[5]);
    swap_pair(v[4], v[7]); swap_pair(v[4], v[2]); swap_pair(v[6], v[4]);
    swap_pair(v[4], v[2]);
    return v[4];
}
// 13-tap +-2 diamond/box patch for 1/64 coarse search: ignores OOB clamped pairs so
// screen borders never create false low-SAD stripes under large +-200 px shifts.
float sad13(float2 uv, float2 d) {
    static const float2 OFFS[13] = {
        float2( 0,  0),
        float2(-1,  0), float2( 1,  0), float2( 0, -1), float2( 0,  1),
        float2(-1, -1), float2( 1, -1), float2(-1,  1), float2( 1,  1),
        float2(-2,  0), float2( 2,  0), float2( 0, -2), float2( 0,  2)
    };
    float2 px = float2(inv_w, inv_h);
    float2 p = uv - 0.5 * d;
    float2 c = uv + 0.5 * d;
    float2 d_[13];
    float in_[13];
    float2 mean = 0;
    float valid = 0;
    [unroll] for (int i = 0; i < 13; i++) {
        float2 po = p + OFFS[i] * px;
        float2 co = c + OFFS[i] * px;
        in_[i] = oob(po) || oob(co) ? 0.0 : 1.0;
        d_[i] = prev_lvl.SampleLevel(lin, po, 0) - curr_lvl.SampleLevel(lin, co, 0);
        mean += d_[i] * in_[i];
        valid += in_[i];
    }
    if (valid < 4.0) return 1.0;
    mean /= valid;
    float2 s = 0;
    [unroll] for (int j = 0; j < 13; j++) s += abs(d_[j] - mean) * in_[j];
    s = s / valid + 0.25 * abs(mean);
    return s.x + 0.35 * s.y + 0.004 * ((13.0 - valid) / 13.0);
}
float sad9(float2 uv, float2 d) {
    float2 px = float2(inv_w, inv_h);
    float2 p = uv - 0.5 * d;
    float2 c = uv + 0.5 * d;
    float2 d_[9];
    [unroll] for (int i = 0; i < 9; i++) {
        float2 o = float2(i % 3 - 1, i / 3 - 1) * px;
        d_[i] = prev_lvl.SampleLevel(lin, saturate(p + o), 0) - curr_lvl.SampleLevel(lin, saturate(c + o), 0);
    }
    return apart(d_) + oob_pen(p, c);
}
float sad5(float2 uv, float2 d) {
    // 1.5-texel cross widens the support footprint at zero extra texture taps,
    // preventing aperture drift inside smooth or diagonally-striped regions.
    float2 px = 1.5 * float2(inv_w, inv_h);
    float2 p = uv - 0.5 * d;
    float2 c = uv + 0.5 * d;
    static const float2 CROSS[5] = { float2(0, 0), float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1) };
    float2 d_[5];
    [unroll] for (int i = 0; i < 5; i++) {
        float2 o = CROSS[i] * px;
        d_[i] = prev_lvl.SampleLevel(lin, saturate(p + o), 0) - curr_lvl.SampleLevel(lin, saturate(c + o), 0);
    }
    return apart(d_) + oob_pen(p, c);
}
float sad5_fine(float2 uv, float2 d) {
    // 2.0-texel cross at 1/2 res (+-4 full-res px) for crisp sub-pixel lock without aperture drift.
    float2 px = 2.0 * float2(fine_inv_w, fine_inv_h);
    float2 p = uv - 0.5 * d;
    float2 c = uv + 0.5 * d;
    static const float2 CROSS[5] = { float2(0, 0), float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1) };
    float2 d_[5];
    [unroll] for (int i = 0; i < 5; i++) {
        float2 o = CROSS[i] * px;
        d_[i] = prev_fine.SampleLevel(lin, saturate(p + o), 0) - curr_fine.SampleLevel(lin, saturate(c + o), 0);
    }
    return apart(d_) + oob_pen(p, c);
}
float2 clamp_mv(float2 d) {
    return clamp(d, float2(-0.25, -0.25), float2(0.25, 0.25));
}
[RootSignature(RS)]
float2 coarse_ps(V v) : SV_Target {
    // 1/64 level (20x12 at 720p): 1-texel grid (9x7 = 63 cands covering +-256x+-180 px)
    // with 13-tap +-2 patch, followed by 3x3 +-0.5-texel (+-32 px) local refinement.
    float2 px = float2(inv_w, inv_h);
    float2 best = float2(0, 0);
    float best_cost = sad13(v.uv, best);
    [loop] for (int gy = -3; gy <= 3; gy++) {
        [loop] for (int gx = -4; gx <= 4; gx++) {
            if (gx == 0 && gy == 0) continue;
            float2 cand = clamp_mv(float2((float)gx, (float)gy) * px);
            float cost = sad13(v.uv, cand) + 0.002 * length(cand);
            if (cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        }
    }
    float2 center = best;
    float2 half_px = 0.5 * px;
    [loop] for (int oy = -1; oy <= 1; oy++) {
        [loop] for (int ox = -1; ox <= 1; ox++) {
            if (ox == 0 && oy == 0) continue;
            float2 cand = clamp_mv(center + float2((float)ox, (float)oy) * half_px);
            float cost = sad13(v.uv, cand) + 0.002 * length(cand);
            if (cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        }
    }
    return clamp_mv(best);
}
float2 sample_coarse_med(float2 uv, float2 cpx, out float2 s_c, out float2 s_r, out float2 s_l, out float2 s_d, out float2 s_u) {
    float xs[9];
    float ys[9];
    int idx = 0;
    s_c = float2(0, 0);
    s_r = float2(0, 0);
    s_l = float2(0, 0);
    s_d = float2(0, 0);
    s_u = float2(0, 0);
    [unroll] for (int oy = -1; oy <= 1; oy++) {
        [unroll] for (int ox = -1; ox <= 1; ox++) {
            float2 f = coarse_flow.SampleLevel(pt, saturate(uv + float2((float)ox, (float)oy) * cpx), 0);
            xs[idx] = f.x;
            ys[idx] = f.y;
            if (ox == 0 && oy == 0) s_c = f;
            else if (ox == 1 && oy == 0) s_r = f;
            else if (ox == -1 && oy == 0) s_l = f;
            else if (ox == 0 && oy == 1) s_d = f;
            else if (ox == 0 && oy == -1) s_u = f;
            idx++;
        }
    }
    return float2(median9(xs), median9(ys));
}
// How far a motion is from its surroundings', beyond what their coarser grid can tell.
float away(float2 d, float2 cpx) {
    return max(length(d) - 1.5 * cpx.x, 0.0);
}
[RootSignature(RS)]
float2 mid_ps(V v) : SV_Target {
    float2 px = float2(inv_w, inv_h);
    float2 cpx = float2(coarse_inv_w, coarse_inv_h);
    bool use9 = (mode > 0.5);

    float2 best;
    float2 prior;
    float best_cost;
    if (use9) {
        // 1/32 and 1/16: 3x3 median scrubs any isolated coarse outliers.
        float2 s_c, s_r, s_l, s_d, s_u;
        float2 med = sample_coarse_med(v.uv, cpx, s_c, s_r, s_l, s_d, s_u);
        prior = med;
        float2 seeds[6] = { med, s_c, s_r, s_l, s_d, s_u };
        best = seeds[0];
        best_cost = sad9(v.uv, best) + 0.001 * length(best);
        [loop] for (int i = 1; i < 6; i++) {
            float2 s = seeds[i];
            float c = sad9(v.uv, s) + 0.001 * length(s) + 0.8 * away(s - prior, cpx);
            if (c < best_cost) { best_cost = c; best = s; }
        }
        // At 1/32 (mode > 1.5), also test (0,0) and +-4x+-2 around zero (+-128x+-64 px)
        // so moving foreground objects over static backgrounds are discovered cleanly.
        if (mode > 1.5) {
            float cz = sad9(v.uv, float2(0, 0)) + 0.8 * away(prior, cpx);
            if (cz < best_cost) { best_cost = cz; best = float2(0, 0); }
            [loop] for (int gy = -2; gy <= 2; gy++) {
                [loop] for (int gx = -4; gx <= 4; gx++) {
                    if (gx == 0 && gy == 0) continue;
                    float2 cand = float2((float)gx, (float)gy) * px;
                    float c = sad9(v.uv, cand) + 0.0015 * length(cand) + 0.8 * away(cand - prior, cpx);
                    if (c < best_cost) { best_cost = c; best = cand; }
                }
            }
        }
        // Separable +-2, +-1, +-0.5 texel refinement (12 evals, resolves half-texel shifts).
        static const float STEPS[3] = { 2.0, 1.0, 0.5 };
        [loop] for (int s = 0; s < 3; s++) {
            float st = STEPS[s];
            float2 bx = best;
            float2 cx0 = clamp_mv(bx + float2(-st * px.x, 0));
            float2 cx1 = clamp_mv(bx + float2( st * px.x, 0));
            float k0 = sad9(v.uv, cx0) + 0.001 * length(cx0) + 0.8 * away(cx0 - prior, cpx);
            float k1 = sad9(v.uv, cx1) + 0.001 * length(cx1) + 0.8 * away(cx1 - prior, cpx);
            if (k0 < best_cost) { best_cost = k0; best = cx0; }
            if (k1 < best_cost) { best_cost = k1; best = cx1; }
            float2 by = best;
            float2 cy0 = clamp_mv(by + float2(0, -st * px.y));
            float2 cy1 = clamp_mv(by + float2(0,  st * px.y));
            float m0 = sad9(v.uv, cy0) + 0.001 * length(cy0) + 0.8 * away(cy0 - prior, cpx);
            float m1 = sad9(v.uv, cy1) + 0.001 * length(cy1) + 0.8 * away(cy1 - prior, cpx);
            if (m0 < best_cost) { best_cost = m0; best = cy0; }
            if (m1 < best_cost) { best_cost = m1; best = cy1; }
        }
    } else {
        // 1/8 level: the coarse motion here and the two this texel lies nearest
        // to, then +-1 and +-0.5 using widened sad5.
        float2 s_c = coarse_flow.SampleLevel(pt, v.uv, 0);
        float2 side = frac(v.uv / cpx) < 0.5 ? -cpx : cpx;
        prior = s_c;
        float2 seeds[2] = { coarse_flow.SampleLevel(pt, saturate(v.uv + float2(side.x, 0)), 0), coarse_flow.SampleLevel(pt, saturate(v.uv + float2(0, side.y)), 0) };
        best = s_c;
        best_cost = sad5(v.uv, best) + 0.001 * length(best);
        [loop] for (int i = 0; i < 2; i++) {
            float2 s = seeds[i];
            float c = sad5(v.uv, s) + 0.001 * length(s) + 0.08 * length(s - prior);
            if (c < best_cost) { best_cost = c; best = s; }
        }
        static const float STEPS[2] = { 1.0, 0.5 };
        [loop] for (int s = 0; s < 2; s++) {
            float st = STEPS[s];
            float2 bx = best;
            float2 cx0 = clamp_mv(bx + float2(-st * px.x, 0));
            float2 cx1 = clamp_mv(bx + float2( st * px.x, 0));
            float k0 = sad5(v.uv, cx0) + 0.001 * length(cx0) + 0.08 * length(cx0 - prior);
            float k1 = sad5(v.uv, cx1) + 0.001 * length(cx1) + 0.08 * length(cx1 - prior);
            if (k0 < best_cost) { best_cost = k0; best = cx0; }
            if (k1 < best_cost) { best_cost = k1; best = cx1; }
            float2 by = best;
            float2 cy0 = clamp_mv(by + float2(0, -st * px.y));
            float2 cy1 = clamp_mv(by + float2(0,  st * px.y));
            float m0 = sad5(v.uv, cy0) + 0.001 * length(cy0) + 0.08 * length(cy0 - prior);
            float m1 = sad5(v.uv, cy1) + 0.001 * length(cy1) + 0.08 * length(cy1 - prior);
            if (m0 < best_cost) { best_cost = m0; best = cy0; }
            if (m1 < best_cost) { best_cost = m1; best = cy1; }
        }
    }
    return clamp_mv(best);
}
[RootSignature(RS)]
float2 fine_ps(V v) : SV_Target {
    float2 px = float2(inv_w, inv_h);
    float2 cpx = float2(coarse_inv_w, coarse_inv_h);
    float2 fpx = float2(fine_inv_w, fine_inv_h);

    float2 s_c = coarse_flow.SampleLevel(pt, v.uv, 0);
    // Beside it, the two this texel lies nearest to.
    float2 side = frac(v.uv / cpx) < 0.5 ? -cpx : cpx;
    float2 seeds[2] = { coarse_flow.SampleLevel(pt, saturate(v.uv + float2(side.x, 0)), 0), coarse_flow.SampleLevel(pt, saturate(v.uv + float2(0, side.y)), 0) };
    float2 prior = s_c;

    float2 best = s_c;
    float best_cost = sad5(v.uv, best) + 0.001 * length(best);
    [loop] for (int i = 0; i < 2; i++) {
        float2 s = seeds[i];
        float c = sad5(v.uv, s) + 0.001 * length(s) + 0.08 * length(s - prior);
        if (c < best_cost) {
            best_cost = c;
            best = s;
        }
    }
    float2 bx;
    float2 by;
    // Pass 2: separable +-1 texel at 1/2 res (+-2 full-res px) using widened half-res pyramid.
    float c0 = sad5_fine(v.uv, best);
    best_cost = c0 + 0.001 * length(best) + 0.08 * length(best - prior);
    bx = best;
    [unroll] for (int fx = -1; fx <= 1; fx += 2) {
        float2 cand = clamp_mv(bx + float2((float)fx, 0) * fpx);
        float sc = sad5_fine(v.uv, cand);
        float c = sc + 0.001 * length(cand) + 0.08 * length(cand - prior);
        if (c < best_cost) { best_cost = c; c0 = sc; best = cand; }
    }
    by = best;
    [unroll] for (int fy = -1; fy <= 1; fy += 2) {
        float2 cand = clamp_mv(by + float2(0, (float)fy) * fpx);
        float sc = sad5_fine(v.uv, cand);
        float c = sc + 0.001 * length(cand) + 0.08 * length(cand - prior);
        if (c < best_cost) { best_cost = c; c0 = sc; best = cand; }
    }
    // Pass 3: +-0.5 texel at 1/2 res (+-1 full-res px) + parabolic sub-pixel fit.
    float2 center = best;
    float2 half_fpx = 0.5 * fpx;
    float cl = sad5_fine(v.uv, clamp_mv(center - float2(half_fpx.x, 0)));
    float cr = sad5_fine(v.uv, clamp_mv(center + float2(half_fpx.x, 0)));
    float cu = sad5_fine(v.uv, clamp_mv(center - float2(0, half_fpx.y)));
    float cd = sad5_fine(v.uv, clamp_mv(center + float2(0, half_fpx.y)));
    float dx_sub = 0.0;
    float dy_sub = 0.0;
    if (cl < c0 && cl <= cr) {
        dx_sub = -1.0;
    } else if (cr < c0 && cr < cl) {
        dx_sub = 1.0;
    } else {
        float denom = cl - 2.0 * c0 + cr;
        if (denom > 1e-4) dx_sub = clamp(0.5 * (cl - cr) / denom, -0.5, 0.5);
    }
    if (cu < c0 && cu <= cd) {
        dy_sub = -1.0;
    } else if (cd < c0 && cd < cu) {
        dy_sub = 1.0;
    } else {
        float denom = cu - 2.0 * c0 + cd;
        if (denom > 1e-4) dy_sub = clamp(0.5 * (cu - cd) / denom, -0.5, 0.5);
    }
    return clamp_mv(center + float2(dx_sub, dy_sub) * half_fpx);
}
[RootSignature(RS)]
float2 smooth_ps(V v) : SV_Target {
    float2 px = float2(inv_w, inv_h);
    float xs[9];
    float ys[9];
    float2 vals[9];
    int idx = 0;
    [unroll] for (int oy = -1; oy <= 1; oy++) {
        [unroll] for (int ox = -1; ox <= 1; ox++) {
            float2 f = prev_lvl.SampleLevel(lin, saturate(v.uv + float2((float)ox, (float)oy) * px), 0);
            vals[idx] = f;
            xs[idx] = f.x;
            ys[idx] = f.y;
            idx++;
        }
    }
    float2 med = float2(median9(xs), median9(ys));
    // Edge-preserving bilateral smooth around the 3x3 median.
    float2 acc = med * 2.0;
    float wsum = 2.0;
    [unroll] for (int k = 0; k < 9; k++) {
        float d = length(vals[k] - med);
        float w = saturate(1.0 - d / 0.004);
        acc += vals[k] * w;
        wsum += w;
    }
    return clamp_mv(acc / wsum);
}
