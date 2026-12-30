#!/bin/sh
# AMD FidelityFX SDK v1.1.4 (MIT, see LICENSE.txt), FSR 3.1's upscaler, to SPIR-V. $1: the SDK's sdk folder, $2: where to.
set -e
in=$(mktemp -d); cp -r "$1/include/FidelityFX/gpu" "$in/gpu"; cp "$1"/src/backends/vk/shaders/fsr3upscaler/*.glsl "$in/"
calls="$in/gpu/fsr3upscaler/ffx_fsr3upscaler_callbacks_glsl.h"
# The host makes this one 16 bit, as in the D3D12 build; the GLSL still says rgba8.
sed -i 's/FSR3UPSCALER_BIND_UAV_LUMA_HISTORY, rgba8)/FSR3UPSCALER_BIND_UAV_LUMA_HISTORY, rgba16f)/' "$calls"
# The title wants the picture as R9G9B9E5, which this card cannot store to: the *_packed ones write its bits.
cat > "$in/packed.h" <<'END'
#if defined(FSR3UPSCALER_BIND_UAV_UPSCALED_OUTPUT)
layout (set = 0, binding = FSR3UPSCALER_BIND_UAV_UPSCALED_OUTPUT, r32ui) writeonly uniform uimage2D  rw_upscaled_output;

void StoreUpscaledOutput(FfxInt32x2 iPxPos, FfxFloat32x3 fColor)
{
    vec3 c = min(max(fColor, vec3(0.0)), vec3(65408.0));
    float most = max(max(c.r, c.g), c.b);
    int e = max(int(floatBitsToUint(most) >> 23) - 127, -16) + 1;
    float unit = uintBitsToFloat(uint(127 + 9 - e) << 23);
    if (floor(most * unit + 0.5) > 511.0) {
        unit *= 0.5;
        e += 1;
    }
    uvec3 v = uvec3(floor(c * unit + 0.5));
    imageStore(rw_upscaled_output, iPxPos, uvec4(uint(e + 15) << 27 | v.b << 18 | v.g << 9 | v.r));
}
#endif
END
cp -r "$in/gpu" "$in/gpu_packed"
sed -i -e "/^#if defined(FSR3UPSCALER_BIND_UAV_UPSCALED_OUTPUT)/,/^#endif/{/^#endif/r $in/packed.h
d}" "$in/gpu_packed/fsr3upscaler/ffx_fsr3upscaler_callbacks_glsl.h"
one() {
  O=FFX_FSR3UPSCALER_OPTION; gpu="$in/${4:-gpu}"
  glslangValidator --quiet --target-env vulkan1.2 -S comp -Os -g0 -DFFX_GLSL=1 -DFFX_GPU=1 -DFFX_HALF=0 \
    -D${O}_UPSAMPLE_SAMPLERS_USE_DATA_HALF=0 -D${O}_ACCUMULATE_SAMPLERS_USE_DATA_HALF=0 -D${O}_REPROJECT_SAMPLERS_USE_DATA_HALF=1 \
    -D${O}_POSTPROCESSLOCKSTATUS_SAMPLERS_USE_DATA_HALF=0 -D${O}_UPSAMPLE_USE_LANCZOS_TYPE=2 -D${O}_REPROJECT_USE_LANCZOS_TYPE=0 \
    -D${O}_HDR_COLOR_INPUT=1 -D${O}_LOW_RESOLUTION_MOTION_VECTORS=1 -D${O}_JITTERED_MOTION_VECTORS=0 -D${O}_INVERTED_DEPTH=1 \
    -D${O}_APPLY_SHARPENING=$3 -I"$gpu" -I"$gpu/fsr3upscaler" -o "$OUT/$2.spv" "$in/ffx_fsr3upscaler_$1_pass.glsl"
}
OUT=$2
for p in prepare_inputs luma_pyramid shading_change_pyramid shading_change prepare_reactivity luma_instability accumulate rcas; do one $p $p 0; done
one accumulate accumulate_sharpen 1
one accumulate accumulate_packed 0 gpu_packed
one rcas rcas_packed 0 gpu_packed
rm -rf "$in"
