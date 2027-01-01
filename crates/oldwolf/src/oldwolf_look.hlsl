// The looks of LOOK_STYLE and the player's own values (look.rs), over the
// finished picture of the world. The interface is drawn after it.
[[vk::binding(0, 0)]] Texture2D<float4> source_tex;
[[vk::binding(1, 0)]] SamplerState source_sampler;

struct Look {
    float exposure, contrast, pivot, shadows;
    float vibrance, clarity, sharp, vignette;
    float3 dark; float pad0;
    float3 light; float far;
    float3 white; float pad;
    float2 texel; float2 pad2;
};
[[vk::push_constant]] Look look;

static const float3 W = float3(0.2126, 0.7152, 0.0722);

float luma(float2 uv) {
    return dot(source_tex.SampleLevel(source_sampler, uv, 0.0).rgb, W);
}

float4 ps_main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    float2 t = look.texel;
    float3 c = source_tex.SampleLevel(source_sampler, uv, 0.0).rgb;
    float y = dot(c, W);

    // Edges against the next pixels, shapes against a wide ring that leaves
    // out what lies over an edge, so nothing gets a halo.
    float near = 0.25 * (luma(uv + float2(t.x, 0)) + luma(uv - float2(t.x, 0))
        + luma(uv + float2(0, t.y)) + luma(uv - float2(0, t.y)));
    static const float2 RING[8] = {
        float2(1, .4) * 23, float2(.4, 1) * 11, float2(-.4, 1) * 23, float2(-1, .4) * 11,
        float2(-1, -.4) * 23, float2(-.4, -1) * 11, float2(.4, -1) * 23, float2(1, -.4) * 11 };
    float sum = 0.0, weight = 1e-4;
    [unroll] for (uint i = 0; i < 8; i++) {
        float l = luma(uv + RING[i] * look.far * t);
        float q = max(0.0, 1.0 - abs(l - y) * 2.2);
        sum += l * q;
        weight += q;
    }
    float d = clamp((y - near) * look.sharp * 2.0, -0.05, 0.05)
        + clamp((y - sum / weight) * look.clarity * 1.6, -0.09, 0.09) * saturate(y * 6.0) * saturate((1.0 - y) * 4.0);
    c *= clamp((y + d) / max(y, 0.004), 0.6, 1.6) * look.exposure * look.white;

    // The lights bend instead of breaking off; the darks open, black stays black.
    c = lerp(c, 0.8 + 0.2 * (1.0 - exp(-(c - 0.8) / 0.2)), step(0.8, c));
    y = dot(c, W);
    float o = max(0.0, 1.0 - y * 2.2);
    c *= 1.0 + look.shadows * o * o * saturate(y * 16.0);

    float p = look.pivot, e = look.contrast;
    float3 lo = p * pow(max(c, 1e-5) / p, e);
    float3 hi = 1.0 - (1.0 - p) * pow(max(1.0 - c, 1e-5) / (1.0 - p), 1.0 + (e - 1.0) * 0.55);
    c = lerp(hi, lo, step(c, p));

    y = saturate(dot(c, W));
    c *= 1.0 + (1.0 - y) * (1.0 - y) * look.dark * 1.6 + y * sqrt(y) * look.light;

    // Pale colours gain most and skin little. Under 0 all colour goes alike.
    y = dot(c, W);
    float mx = max(c.r, max(c.g, c.b)), mn = min(c.r, min(c.g, c.b));
    float sat = (mx - mn) / max(mx, 0.02);
    float skin = saturate(1.0 - abs((c.g - mn) / max(mx - mn, 0.02) - 0.42) * 3.0) * step(mx, c.r) * step(c.b, mn);
    float more = look.vibrance < 0.0 ? look.vibrance : look.vibrance * (1.0 - sat) * (1.0 - 0.6 * skin);
    c = y + (c - y) * (1.0 + more);

    float2 r = uv - 0.5;
    c *= 1.0 - look.vignette * pow(max(dot(r, r) * 2.0, 1e-6), 1.4);

    // Half a step of noise, so that skies show no bands.
    float noise = frac(52.9829189 * frac(dot(pos.xy, float2(0.06711056, 0.00583715)))) - 0.5;
    return float4(saturate(c + noise / 255.0), 1.0);
}
