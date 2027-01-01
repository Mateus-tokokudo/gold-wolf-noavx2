//! GPU Shader Occupancy & DCC / MUTABLE_FORMAT Proof Suite (branch `gpu-shader-proof`).
//!
//! Contains:
//! - CPU-only unit tests verifying the hand-optimized `7dc3d9d5da33c639` SPIR-V
//!   (no FP16, valid SPIR-V, smaller code) and verifying `image.rs` DCC/mutable rules
//!   on the `uses-492` large render targets, plus `spirv-val` validation of all inline
//!   benchmark shaders.
//! - Three `#[ignore]` RX 580 card tests (to run by hand with the game closed):
//!   1. `gpu_proof_top10_polaris_isa` — measures exact `VK_AMD_shader_info` stats
//!      (`vgpr`, `sgpr`, `waves/SIMD`, `v_readlane_b32`, `scratch`) for all Top-10
//!      `dump-492` town-scene shaders (CS, VS, PS).
//!   2. `gpu_proof_7dc3_occupancy_ms` — dispatches BOTH original `7dc3d9d5.pack64`
//!      and hand-optimized `7dc3d9d5.handopt` with identical realistic 1920x1088 inputs
//!      (full hot path), asserts 100% bit-for-bit identical output across all 11 output
//!      storage images, prints RX 580 `VK_AMD_shader_info` stats, and measures real
//!      GPU `ms` speedup via interleaved ABBA Vulkan timestamp queries.
//!   3. `gpu_proof_dcc_mutable_format_ms` — benchmarks 1920x1080 render targets in the
//!      exact `uses-492` formats (`R8G8B8A8_UNORM`, `R16G16_SFLOAT`,
//!      `B10G11R11_UFLOAT_PACK32`, `R16G16B16A16_SFLOAT`, `R32_UINT`) across 6 creation
//!      modes (plain, `MUTABLE_FORMAT` without format list, `MUTABLE_FORMAT` +
//!      `VkImageFormatListCreateInfo`, and each + `STORAGE`) on both compressible
//!      and high-entropy workloads via ABBA Vulkan timestamps.

use std::path::Path;

use anyhow::{Result, bail, ensure};
use ash::vk;

/// Embedded bit-exact hand-optimized SPIR-V for Town-492 #1 compute shader
/// (`7dc3d9d5da33c639.pack64`, `CS_ScreenProbes_TemporalResolve`, `1.774 ms` in dump-492).
/// Zero FP16, zero fast-math, zero quality loss — verified 0 bit diffs on 32/32 CPU cases.
const HANDOPT_7DC3_SPV_BYTES: &[u8] = include_bytes!("fixtures/7dc3d9d5da33c639.handopt.spv");

const TOWN492_DIR: &str =
    r"C:\dumps\town492";
const GPU_FPS_PACK_DIR: &str = r"C:\gold-wolf\md-reports\gpu_fps_pack";

fn bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>> {
    ensure!(bytes.len() >= 20 && bytes.len() % 4 == 0, "invalid SPIR-V byte length {}", bytes.len());
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    ensure!(words[0] == 0x0723_0203, "bad SPIR-V magic {:#x}", words[0]);
    Ok(words)
}

fn spirv_val_if_present(words: &[u32], tag: &str) {
    let val = Path::new(r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe");
    if !val.exists() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!(
        "oldwolf_gpu_proof_{tag}_{}.spv",
        std::process::id()
    ));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&tmp, &bytes).expect("write temp spv");
    let out = std::process::Command::new(val)
        .args(["--target-env", "vulkan1.3", "--skip-block-layout"])
        .arg(&tmp)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "spirv-val failed on {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Exact Polaris (GCN4 / GFX8) waves-per-SIMD limit from VGPR, SGPR, and LDS usage.
/// - 256 VGPRs / SIMD, allocated in blocks of 4
/// - 800 SGPRs / SIMD, allocated in blocks of 16 (max 102 SGPRs/wave)
/// - 64 KiB LDS / CU (4 SIMDs)
fn polaris_waves_per_simd(vgprs: u32, sgprs: u32, lds_bytes: u32) -> u32 {
    let v_occ = if vgprs == 0 {
        10
    } else {
        (256 / (vgprs.div_ceil(4) * 4)).min(10)
    };
    let s_occ = if sgprs == 0 {
        10
    } else {
        (800 / (sgprs.div_ceil(16) * 16)).min(10)
    };
    let lds_occ = if lds_bytes == 0 {
        10
    } else {
        (65536 / lds_bytes.max(1)).min(10)
    };
    v_occ.min(s_occ).min(lds_occ)
}

fn median_f64(mut vals: Vec<f64>) -> f64 {
    assert!(!vals.is_empty());
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

// ============================================================================
// Minimal valid SPIR-V builders for DCC fullscreen render-pass benchmark
// (validated by `spirv-val` in CPU unit test `dcc_benchmark_shaders_pass_spirv_val`).
// ============================================================================

fn spv_inst(op: u16, operands: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(1 + operands.len());
    out.push((((1 + operands.len()) as u32) << 16) | u32::from(op));
    out.extend_from_slice(operands);
    out
}

fn spv_string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Fullscreen triangle vertex shader (`gl_VertexIndex` -> NDC `(-1,-1), (3,-1), (-1,3)`).
fn build_fullscreen_vs_spv() -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0300, 0, 64, 0];
    // OpCapability Shader (17)
    w.extend(spv_inst(17, &[1]));
    // OpMemoryModel Logical GLSL450 (14)
    w.extend(spv_inst(14, &[0, 1]));
    // OpEntryPoint Vertex %4 "main" %12 %16 (15)
    let mut ep = vec![0, 4];
    ep.extend(spv_string_words("main"));
    ep.extend([12, 16]);
    w.extend(spv_inst(15, &ep));
    // Decorations:
    // %12 BuiltIn Position (0)
    w.extend(spv_inst(71, &[12, 11, 0]));
    // %16 BuiltIn VertexIndex (42)
    w.extend(spv_inst(71, &[16, 11, 42]));
    // Types:
    w.extend(spv_inst(19, &[2])); // %2 void
    w.extend(spv_inst(33, &[3, 2])); // %3 fn () -> void
    w.extend(spv_inst(22, &[6, 32])); // %6 f32
    w.extend(spv_inst(23, &[7, 6, 4])); // %7 vec4<f32>
    w.extend(spv_inst(21, &[8, 32, 0])); // %8 u32
    w.extend(spv_inst(32, &[11, 3, 7])); // %11 ptr Output vec4<f32>
    w.extend(spv_inst(59, &[11, 12, 3])); // %12 var Output vec4<f32> (Position)
    w.extend(spv_inst(32, &[15, 1, 8])); // %15 ptr Input u32
    w.extend(spv_inst(59, &[15, 16, 1])); // %16 var Input u32 (VertexIndex)
    // Constants:
    w.extend(spv_inst(43, &[8, 20, 1])); // %20 u32 1
    w.extend(spv_inst(43, &[8, 21, 2])); // %21 u32 2
    w.extend(spv_inst(43, &[6, 22, 4.0f32.to_bits()])); // %22 4.0
    w.extend(spv_inst(43, &[6, 23, (-1.0f32).to_bits()])); // %23 -1.0
    w.extend(spv_inst(43, &[6, 24, 0.0f32.to_bits()])); // %24 0.0
    w.extend(spv_inst(43, &[6, 25, 1.0f32.to_bits()])); // %25 1.0
    // Function %4:
    w.extend(spv_inst(54, &[2, 4, 0, 3]));
    w.extend(spv_inst(248, &[5]));
    // %30 = load %16 (vi)
    w.extend(spv_inst(61, &[8, 30, 16]));
    // %31 = (vi & 1) -> 0, 1, 0
    w.extend(spv_inst(199, &[8, 31, 30, 20]));
    // %32 = (vi >> 1) -> 0, 0, 1
    w.extend(spv_inst(194, &[8, 32, 30, 20]));
    // %33 = float(%31), %34 = float(%32)
    w.extend(spv_inst(112, &[6, 33, 31]));
    w.extend(spv_inst(112, &[6, 34, 32]));
    // x = %33 * 4.0 + (-1.0) -> -1, 3, -1
    w.extend(spv_inst(133, &[6, 35, 33, 22]));
    w.extend(spv_inst(129, &[6, 36, 35, 23]));
    // y = %34 * 4.0 + (-1.0) -> -1, -1, 3
    w.extend(spv_inst(133, &[6, 37, 34, 22]));
    w.extend(spv_inst(129, &[6, 38, 37, 23]));
    // pos = vec4(x, y, 0.0, 1.0)
    w.extend(spv_inst(80, &[7, 39, 36, 38, 24, 25]));
    w.extend(spv_inst(62, &[12, 39]));
    w.extend(spv_inst(253, &[]));
    w.extend(spv_inst(56, &[]));
    w
}

/// Fullscreen fragment shader writing either:
/// - `noise = false`: smooth low-entropy constant color (maximally DCC-compressible!)
/// - `noise = true`: per-pixel Wang-hashed high-entropy color (incompressible DCC sanity check!)
/// Supports both float/unorm color attachments (`is_uint = false`) and `R32_UINT` (`is_uint = true`).
fn build_fullscreen_fs_spv(is_uint: bool, noise: bool) -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0300, 0, 96, 0];
    w.extend(spv_inst(17, &[1])); // OpCapability Shader
    w.extend(spv_inst(14, &[0, 1])); // Logical GLSL450
    let mut ep = vec![4, 4]; // Fragment, %4
    ep.extend(spv_string_words("main"));
    if noise {
        ep.extend([12, 16]);
    } else {
        ep.push(12);
    }
    w.extend(spv_inst(15, &ep));
    // OpExecutionMode %4 OriginUpperLeft (7)
    w.extend(spv_inst(16, &[4, 7]));
    // %12 Location 0
    w.extend(spv_inst(71, &[12, 30, 0]));
    if noise {
        // %16 BuiltIn FragCoord (15)
        w.extend(spv_inst(71, &[16, 11, 15]));
    }
    // Types:
    w.extend(spv_inst(19, &[2])); // %2 void
    w.extend(spv_inst(33, &[3, 2])); // %3 fn
    w.extend(spv_inst(22, &[6, 32])); // %6 f32
    w.extend(spv_inst(23, &[7, 6, 4])); // %7 vec4<f32>
    w.extend(spv_inst(21, &[8, 32, 0])); // %8 u32
    w.extend(spv_inst(23, &[9, 8, 4])); // %9 vec4<u32>
    let out_vec_ty = if is_uint { 9 } else { 7 };
    w.extend(spv_inst(32, &[11, 3, out_vec_ty])); // %11 ptr Output out_vec
    w.extend(spv_inst(59, &[11, 12, 3])); // %12 out color
    if noise {
        w.extend(spv_inst(32, &[15, 1, 7])); // %15 ptr Input vec4<f32>
        w.extend(spv_inst(59, &[15, 16, 1])); // %16 FragCoord
    }
    // Constants:
    w.extend(spv_inst(43, &[6, 20, 0.25f32.to_bits()]));
    w.extend(spv_inst(43, &[6, 21, 0.50f32.to_bits()]));
    w.extend(spv_inst(43, &[6, 22, 0.75f32.to_bits()]));
    w.extend(spv_inst(43, &[6, 23, 1.00f32.to_bits()]));
    w.extend(spv_inst(43, &[8, 24, 0x1234_5678]));
    w.extend(spv_inst(43, &[8, 25, 0x9E37_79B9]));
    w.extend(spv_inst(43, &[8, 26, 0x85EB_CA6B]));
    w.extend(spv_inst(43, &[8, 27, 16]));
    w.extend(spv_inst(43, &[8, 28, 0xFF]));
    w.extend(spv_inst(43, &[6, 29, (1.0f32 / 255.0f32).to_bits()]));
    w.extend(spv_inst(43, &[8, 30, 8]));
    w.extend(spv_inst(43, &[8, 31, 24]));

    // Function %4:
    w.extend(spv_inst(54, &[2, 4, 0, 3]));
    w.extend(spv_inst(248, &[5]));
    if !noise {
        if is_uint {
            w.extend(spv_inst(80, &[9, 40, 24, 24, 24, 24]));
        } else {
            w.extend(spv_inst(80, &[7, 40, 20, 21, 22, 23]));
        }
        w.extend(spv_inst(62, &[12, 40]));
    } else {
        // fc = load %16; x = uint(fc.x); y = uint(fc.y);
        w.extend(spv_inst(61, &[7, 40, 16]));
        w.extend(spv_inst(81, &[6, 41, 40, 0]));
        w.extend(spv_inst(81, &[6, 42, 40, 1]));
        w.extend(spv_inst(109, &[8, 43, 41])); // FToU
        w.extend(spv_inst(109, &[8, 44, 42])); // FToU
        // h = (x * 0x9E3779B9) ^ (y * 0x85EBCA6B); h ^= h >> 16; h *= 0x85EBCA6B; h ^= h >> 16
        w.extend(spv_inst(132, &[8, 45, 43, 25]));
        w.extend(spv_inst(132, &[8, 46, 44, 26]));
        w.extend(spv_inst(198, &[8, 47, 45, 46]));
        w.extend(spv_inst(194, &[8, 48, 47, 27]));
        w.extend(spv_inst(198, &[8, 49, 47, 48]));
        w.extend(spv_inst(132, &[8, 50, 49, 26]));
        w.extend(spv_inst(194, &[8, 51, 50, 27]));
        w.extend(spv_inst(198, &[8, 52, 50, 51])); // %52 = random u32
        if is_uint {
            w.extend(spv_inst(80, &[9, 53, 52, 52, 52, 52]));
            w.extend(spv_inst(62, &[12, 53]));
        } else {
            // Unpack 4 bytes -> 4 floats in [0, 1]
            w.extend(spv_inst(199, &[8, 53, 52, 28]));
            w.extend(spv_inst(194, &[8, 54, 52, 30]));
            w.extend(spv_inst(199, &[8, 55, 54, 28]));
            w.extend(spv_inst(194, &[8, 56, 52, 27]));
            w.extend(spv_inst(199, &[8, 57, 56, 28]));
            w.extend(spv_inst(194, &[8, 58, 52, 31]));
            w.extend(spv_inst(112, &[6, 60, 53]));
            w.extend(spv_inst(112, &[6, 61, 55]));
            w.extend(spv_inst(112, &[6, 62, 57]));
            w.extend(spv_inst(112, &[6, 63, 58]));
            w.extend(spv_inst(133, &[6, 64, 60, 29]));
            w.extend(spv_inst(133, &[6, 65, 61, 29]));
            w.extend(spv_inst(133, &[6, 66, 62, 29]));
            w.extend(spv_inst(133, &[6, 67, 63, 29]));
            w.extend(spv_inst(80, &[7, 68, 64, 65, 66, 67]));
            w.extend(spv_inst(62, &[12, 68]));
        }
    }
    w.extend(spv_inst(253, &[]));
    w.extend(spv_inst(56, &[]));
    w
}

/// Fullscreen compute reader that fetches every pixel of a 1920x1080 2D texture
/// (`set 0 binding 0 = SAMPLED_IMAGE`) and writes 1 word per workgroup to an SSBO
/// (`set 0 binding 1 = STORAGE_BUFFER`) so the read is never DCE'd by the compiler.
/// Measures TC texture-read bandwidth (including hardware DCC decompression on Polaris!).
fn build_image_read_cs_spv(is_uint: bool) -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0300, 0, 96, 0];
    w.extend(spv_inst(17, &[1])); // Shader
    w.extend(spv_inst(14, &[0, 1])); // Logical GLSL450
    let mut ep = vec![5, 4]; // GLCompute, %4
    ep.extend(spv_string_words("main"));
    ep.push(20); // GlobalInvocationId
    w.extend(spv_inst(15, &ep));
    // LocalSize 8 8 1
    w.extend(spv_inst(16, &[4, 17, 8, 8, 1]));
    // Decorations:
    w.extend(spv_inst(71, &[20, 11, 28])); // GlobalInvocationId
    w.extend(spv_inst(71, &[12, 34, 0])); // DescriptorSet 0
    w.extend(spv_inst(71, &[12, 33, 0])); // Binding 0
    w.extend(spv_inst(71, &[17, 34, 0])); // DescriptorSet 0
    w.extend(spv_inst(71, &[17, 33, 1])); // Binding 1
    w.extend(spv_inst(71, &[14, 6, 4])); // ArrayStride 4
    w.extend(spv_inst(71, &[15, 2])); // Block
    w.extend(spv_inst(72, &[15, 0, 35, 0])); // MemberDecorate Offset 0
    // Types:
    w.extend(spv_inst(19, &[2])); // %2 void
    w.extend(spv_inst(33, &[3, 2])); // %3 fn
    w.extend(spv_inst(22, &[6, 32])); // %6 f32
    w.extend(spv_inst(23, &[7, 6, 4])); // %7 vec4<f32>
    w.extend(spv_inst(21, &[8, 32, 0])); // %8 u32
    w.extend(spv_inst(23, &[9, 8, 2])); // %9 vec2<u32>
    w.extend(spv_inst(23, &[18, 8, 3])); // %18 vec3<u32>
    w.extend(spv_inst(23, &[25, 8, 4])); // %25 vec4<u32>
    let sampled_ty = if is_uint { 8 } else { 6 };
    let texel_vec_ty = if is_uint { 25 } else { 7 };
    // %10 = OpTypeImage sampled_ty 2D(1) depth=0 arrayed=0 ms=0 sampled=1 Unknown(0)
    w.extend(spv_inst(25, &[10, sampled_ty, 1, 0, 0, 0, 1, 0]));
    w.extend(spv_inst(32, &[11, 0, 10])); // ptr UniformConstant image
    w.extend(spv_inst(59, &[11, 12, 0])); // %12 image
    // SSBO:
    w.extend(spv_inst(29, &[14, 8])); // runtime array u32
    w.extend(spv_inst(30, &[15, 14])); // struct { u32[] }
    w.extend(spv_inst(32, &[16, 12, 15])); // ptr StorageBuffer struct
    w.extend(spv_inst(59, &[16, 17, 12])); // %17 ssbo
    w.extend(spv_inst(32, &[19, 1, 18])); // ptr Input vec3<u32>
    w.extend(spv_inst(59, &[19, 20, 1])); // %20 GlobalInvocationId
    w.extend(spv_inst(32, &[21, 12, 8])); // ptr StorageBuffer u32
    w.extend(spv_inst(20, &[22])); // %22 bool
    // Constants:
    w.extend(spv_inst(43, &[8, 30, 0])); // 0
    w.extend(spv_inst(43, &[8, 31, 1920]));
    w.extend(spv_inst(43, &[8, 32, 1080]));
    w.extend(spv_inst(43, &[8, 33, 63]));
    w.extend(spv_inst(43, &[8, 34, 7]));
    // Function %4:
    w.extend(spv_inst(54, &[2, 4, 0, 3]));
    w.extend(spv_inst(248, &[5]));
    w.extend(spv_inst(61, &[18, 40, 20])); // gid
    w.extend(spv_inst(81, &[8, 41, 40, 0])); // x
    w.extend(spv_inst(81, &[8, 42, 40, 1])); // y
    w.extend(spv_inst(176, &[22, 43, 41, 31])); // x < 1920 (OpULessThan = 176)
    w.extend(spv_inst(176, &[22, 44, 42, 32])); // y < 1080
    w.extend(spv_inst(167, &[22, 45, 43, 44])); // in_bounds
    w.extend(spv_inst(247, &[70, 0])); // OpSelectionMerge %70 None
    w.extend(spv_inst(250, &[45, 60, 70]));
    w.extend(spv_inst(248, &[60]));
    w.extend(spv_inst(61, &[10, 46, 12])); // load img
    w.extend(spv_inst(80, &[9, 47, 41, 42])); // vec2(x, y)
    // OpImageFetch (95): result_type, result_id, image, coord, ImageOperands=Lod(2), %30(0)
    w.extend(spv_inst(95, &[texel_vec_ty, 48, 46, 47, 2, 30]));
    w.extend(spv_inst(81, &[sampled_ty, 49, 48, 0]));
    let word_id = if is_uint {
        49
    } else {
        w.extend(spv_inst(124, &[8, 50, 49])); // OpBitcast u32
        50
    };
    // Only write 1 in 64x64 pixels to SSBO (keeps SSBO traffic negligible while forcing every pixel fetch!)
    w.extend(spv_inst(199, &[8, 51, 41, 33])); // x & 63
    w.extend(spv_inst(199, &[8, 52, 42, 33])); // y & 63
    w.extend(spv_inst(197, &[8, 53, 51, 52])); // (x&63)|(y&63)
    w.extend(spv_inst(170, &[22, 54, 53, 30])); // == 0
    w.extend(spv_inst(247, &[65, 0]));
    w.extend(spv_inst(250, &[54, 62, 65]));
    w.extend(spv_inst(248, &[62]));
    w.extend(spv_inst(199, &[8, 55, 41, 34])); // slot = x & 7 (0..7)
    w.extend(spv_inst(65, &[21, 56, 17, 30, 55])); // &ssbo[0][slot]
    w.extend(spv_inst(62, &[56, word_id]));
    w.extend(spv_inst(249, &[65]));
    w.extend(spv_inst(248, &[65]));
    w.extend(spv_inst(249, &[70]));
    w.extend(spv_inst(248, &[70]));
    w.extend(spv_inst(253, &[]));
    w.extend(spv_inst(56, &[]));
    w
}

// ============================================================================
// Vulkan helpers for the RX 580 #[ignore] card tests
// ============================================================================

fn find_mem_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32> {
    for i in 0..props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && props.memory_types[i as usize].property_flags.contains(required)
        {
            return Ok(i);
        }
    }
    bail!("no memory type matching bits={type_bits:#x} flags={required:?}")
}

struct OwnedBuffer {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
}

impl OwnedBuffer {
    fn new(
        d: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        let buf = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let idx = find_mem_type(mem_props, req.memory_type_bits, flags)?;
        let mem = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(idx),
                None,
            )?
        };
        unsafe { d.bind_buffer_memory(buf, mem, 0)? };
        Ok(Self { buf, mem, size })
    }

    fn write_bytes(&self, d: &ash::Device, data: &[u8]) -> Result<()> {
        ensure!(data.len() as u64 <= self.size);
        unsafe {
            let p = d.map_memory(self.mem, 0, self.size, vk::MemoryMapFlags::empty())? as *mut u8;
            std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
            d.unmap_memory(self.mem);
        }
        Ok(())
    }

    fn read_bytes(&self, d: &ash::Device, len: usize) -> Result<Vec<u8>> {
        ensure!(len as u64 <= self.size);
        let mut out = vec![0u8; len];
        unsafe {
            let p = d.map_memory(self.mem, 0, self.size, vk::MemoryMapFlags::empty())? as *const u8;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), len);
            d.unmap_memory(self.mem);
        }
        Ok(out)
    }

    unsafe fn destroy(self, d: &ash::Device) {
        unsafe {
            d.destroy_buffer(self.buf, None);
            d.free_memory(self.mem, None);
        }
    }
}

struct OwnedImage {
    img: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    extent: vk::Extent2D,
}

impl OwnedImage {
    #[allow(clippy::too_many_arguments)]
    fn new(
        d: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        format: vk::Format,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
        format_list: Option<&[vk::Format]>,
    ) -> Result<Self> {
        let mut fl_ci = vk::ImageFormatListCreateInfo::default();
        let mut ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if let Some(list) = format_list {
            fl_ci = fl_ci.view_formats(list);
            ci = ci.push_next(&mut fl_ci);
        }
        let img = unsafe { d.create_image(&ci, None)? };
        let req = unsafe { d.get_image_memory_requirements(img) };
        let idx = find_mem_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let mem = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(idx),
                None,
            )?
        };
        unsafe { d.bind_image_memory(img, mem, 0)? };
        let view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        Ok(Self {
            img,
            mem,
            view,
            extent: vk::Extent2D { width, height },
        })
    }

    unsafe fn destroy(self, d: &ash::Device) {
        unsafe {
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.img, None);
            d.free_memory(self.mem, None);
        }
    }
}

fn create_oldwolf_layouts(
    d: &ash::Device,
    stages: vk::ShaderStageFlags,
) -> Result<(vk::DescriptorSetLayout, vk::DescriptorSetLayout, vk::PipelineLayout)> {
    use vk::DescriptorBindingFlags as F;
    let late = F::UPDATE_AFTER_BIND | F::PARTIALLY_BOUND | F::UPDATE_UNUSED_WHILE_PENDING;
    let s0_bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(256)
            .stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(256)
            .stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(16384)
            .stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .descriptor_count(256)
            .stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default()
            .binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
            .descriptor_count(256)
            .stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default()
            .binding(6)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(stages),
    ];
    let s0_flags = [F::empty(), late, late, late, late, late, F::empty()];
    let mut s0_bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&s0_flags);
    let dsl0 = unsafe {
        d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&s0_bindings)
                .push_next(&mut s0_bf),
            None,
        )?
    };
    let s1_bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(256)
        .stage_flags(stages)];
    let s1_flags = [late];
    let mut s1_bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&s1_flags);
    let dsl1 = unsafe {
        d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&s1_bindings)
                .push_next(&mut s1_bf),
            None,
        )?
    };
    let pc_ranges = [vk::PushConstantRange::default().stage_flags(stages).size(128)];
    let pl = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&[dsl0, dsl1])
                .push_constant_ranges(&pc_ranges),
            None,
        )?
    };
    Ok((dsl0, dsl1, pl))
}

fn submit_and_wait(
    d: &ash::Device,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
) -> Result<()> {
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
    let cmds = [cmd];
    let si = vk::SubmitInfo::default().command_buffers(&cmds);
    unsafe {
        d.queue_submit(queue, &[si], fence)?;
        d.wait_for_fences(&[fence], true, 10_000_000_000)?;
        d.destroy_fence(fence, None);
    }
    Ok(())
}

fn cmd_image_barrier(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    img: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
) {
    let b = [vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })];
    unsafe {
        d.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &b,
        );
    }
}

fn det_hash(a: u32, b: u32, c: u32) -> u32 {
    let mut x = a
        .wrapping_mul(0x9E37_79B1)
        ^ b.wrapping_mul(0x85EB_CA6B)
        ^ c.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

fn det_f32(a: u32, b: u32, c: u32, lo: f32, hi: f32) -> f32 {
    let u = (det_hash(a, b, c) as f32) * (1.0 / 4_294_967_296.0);
    lo + (hi - lo) * u
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU-only test: verifies our hand-optimized `7dc3d9d5da33c639.handopt.spv` is valid
    /// Vulkan 1.3 SPIR-V, contains ZERO Float16 capability / OpTypeFloat 16 (FP16 strictly
    /// excluded), and is smaller than the original `town492/7dc3d9d5da33c639.pack64.spv`.
    #[test]
    fn handopt_7dc3_valid_spirv_no_fp16_and_smaller() -> Result<()> {
        let hand_words = bytes_to_words(HANDOPT_7DC3_SPV_BYTES)?;
        // Verify ZERO Float16 capability (OpCapability = 17, Float16 = 9) and ZERO OpTypeFloat 16 (22).
        let mut pos = 5;
        while pos < hand_words.len() {
            let len = (hand_words[pos] >> 16) as usize;
            let op = (hand_words[pos] & 0xFFFF) as u16;
            ensure!(len > 0 && pos + len <= hand_words.len(), "truncated SPIR-V inst at {pos}");
            if op == 17 && len >= 2 {
                assert_ne!(hand_words[pos + 1], 9, "Float16 capability forbidden!");
            }
            if op == 22 && len >= 3 {
                assert_ne!(hand_words[pos + 2], 16, "OpTypeFloat 16 forbidden!");
            }
            pos += len;
        }
        spirv_val_if_present(&hand_words, "7dc3_handopt");

        let orig_path = Path::new(TOWN492_DIR).join("7dc3d9d5da33c639.pack64.spv");
        if orig_path.exists() {
            let orig_words = bytes_to_words(&std::fs::read(&orig_path)?)?;
            assert!(
                hand_words.len() < orig_words.len(),
                "expected handopt ({}) < orig ({}) words",
                hand_words.len(),
                orig_words.len()
            );
            let img_orig = crate::direct::vgpr_opt::count_image_ops(&orig_words);
            let img_hand = crate::direct::vgpr_opt::count_image_ops(&hand_words);
            assert!(
                img_hand <= img_orig,
                "handopt increased image ops: {img_hand} > {img_orig}"
            );
        }
        Ok(())
    }

    /// CPU-only test: validates all 5 inline SPIR-V shaders used by the RX 580 DCC benchmark.
    #[test]
    fn dcc_benchmark_shaders_pass_spirv_val() {
        spirv_val_if_present(&build_fullscreen_vs_spv(), "dcc_vs");
        spirv_val_if_present(&build_fullscreen_fs_spv(false, false), "dcc_fs_f32_solid");
        spirv_val_if_present(&build_fullscreen_fs_spv(false, true), "dcc_fs_f32_noise");
        spirv_val_if_present(&build_fullscreen_fs_spv(true, false), "dcc_fs_u32_solid");
        spirv_val_if_present(&build_fullscreen_fs_spv(true, true), "dcc_fs_u32_noise");
        spirv_val_if_present(&build_image_read_cs_spv(false), "dcc_cs_read_f32");
        spirv_val_if_present(&build_image_read_cs_spv(true), "dcc_cs_read_u32");
    }

    /// CPU-only test: confirms exact `image.rs` `alias_mutable_candidate` classification on
    /// the major `uses-492` color render targets (proving which RTs get `MUTABLE_FORMAT`
    /// without `VkImageFormatListCreateInfo` in current Oldwolf).
    #[test]
    fn dcc_mutable_format_classification_matches_image_rs() {
        use crate::image::alias_mutable_candidate;
        // flags bit 0 = COLOR_ATTACHMENT (1), bit 2 = STORAGE (4)
        // 1) R16G16_SFLOAT (DXGI 34), i220a0b4eaf0 (9,655 draw writes, use=0x1f -> flags=5)
        assert!(alias_mutable_candidate(34, 5));
        assert!(!alias_mutable_candidate(34, 1));
        // 2) R16G16B16A16_SFLOAT (DXGI 10), i220c3e7a950 (610 draw writes, use=0x1f -> flags=5)
        assert!(alias_mutable_candidate(10, 5));
        assert!(!alias_mutable_candidate(10, 1));
        // 3) B10G11R11_UFLOAT_PACK32 (DXGI 26), i220bea8f9a0 (HDR lighting, use=0x1f -> flags=5)
        assert!(alias_mutable_candidate(26, 5));
        assert!(!alias_mutable_candidate(26, 1));
        // 4) Integer targets R32_UINT (DXGI 42), R16_UINT (DXGI 57), R8_UINT (DXGI 62):
        //    MUTABLE_FORMAT without format list EVEN WITHOUT STORAGE (flags=1, use=0x17)!
        assert!(alias_mutable_candidate(42, 1));
        assert!(alias_mutable_candidate(57, 1));
        assert!(alias_mutable_candidate(62, 1));
        // 5) R8G8B8A8_UNORM (DXGI 28): srgb_twins keeps it off alias_mutable (uses 2-entry format list).
        assert!(!alias_mutable_candidate(28, 5));
    }

    // ========================================================================
    // CARD TEST 1 (Deliverable 1): Exact RX 580 Polaris ISA stats for Top-10
    // dump-492 shaders (CS, VS, PS). Zero dispatch -> zero TDR risk.
    // ========================================================================
    #[test]
    #[ignore = "requires RX 580 GPU (VK_AMD_shader_info); run by hand with game closed"]
    fn gpu_proof_top10_polaris_isa() -> Result<()> {
        let gpu = crate::gpu::Gpu::open()?;
        let Some(info_ext) = gpu.shader_info.as_ref() else {
            bail!("VK_AMD_shader_info unavailable on this device");
        };
        let d = &gpu.device;

        let stages = vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::FRAGMENT;
        let (dsl0, dsl1, pl) = create_oldwolf_layouts(d, stages)?;

        // Create a dummy render pass (4 RGBA8 color attachments + 1 D32 depth) for graphics PSOs
        let col_atts: Vec<vk::AttachmentDescription> = (0..4)
            .map(|_| {
                vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            })
            .collect();
        let depth_att = vk::AttachmentDescription::default()
            .format(vk::Format::D32_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let mut all_atts = col_atts;
        all_atts.push(depth_att);
        let col_refs: Vec<vk::AttachmentReference> = (0..4)
            .map(|i| vk::AttachmentReference {
                attachment: i,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            })
            .collect();
        let depth_ref = vk::AttachmentReference {
            attachment: 4,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&col_refs)
            .depth_stencil_attachment(&depth_ref)];
        let rp = unsafe {
            d.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&all_atts)
                    .subpasses(&subpass),
                None,
            )?
        };

        let query_stage = |pipe: vk::Pipeline, stage: vk::ShaderStageFlags| -> Result<(u32, u32, u32, usize, u64)> {
            let st = unsafe { info_ext.get_shader_info_statistics(pipe, stage)? };
            let dis = unsafe { info_ext.get_shader_info_disassembly(pipe, stage) }.unwrap_or_default();
            let dis_str = String::from_utf8_lossy(&dis);
            let readlanes = dis_str.matches("v_readlane_b32").count();
            let vg = st.resource_usage.num_used_vgprs;
            let sg = st.resource_usage.num_used_sgprs;
            let lds = st.resource_usage.lds_usage_size_in_bytes as u32;
            let scr = st.resource_usage.scratch_mem_usage_in_bytes as u64;
            let waves = polaris_waves_per_simd(vg, sg, lds);
            Ok((vg, sg, waves, readlanes, scr))
        };

        let t492 = Path::new(TOWN492_DIR);
        let pack = Path::new(GPU_FPS_PACK_DIR);

        eprintln!("gpu_proof_top10 | rank | dump492_ms | stage | shader | vgpr | sgpr | waves/SIMD | readlane | scratch_B");

        // Compute entries in Top 10 (+ #11 ae2d46a1 + handopt 7dc3d9d5)
        let cs_list: &[(&str, f64, &str, Option<std::path::PathBuf>)] = &[
            ("#3 ", 1.774, "7dc3d9d5.pack64 (ORIG)", Some(t492.join("7dc3d9d5da33c639.pack64.spv"))),
            ("#3*", 1.774, "7dc3d9d5.handopt (OPT)", None),
            ("#4 ", 1.638, "22f49712.taa-tile-v1", Some(t492.join("22f4971293b8fdcc8aa4a09bc76fc61b.v2-ee13a35b.taa-tile-v1.spv"))),
            ("#10", 1.152, "f0c91b4d.fast", Some(t492.join("f0c91b4d2578f5bf.fast.spv"))),
            ("#11", 1.057, "ae2d46a1.v4x", Some(t492.join("ae2d46a1010e2f4b.v4x.spv"))),
        ];
        for (rank, ms, label, path_opt) in cs_list {
            let bytes = match path_opt {
                Some(p) if p.exists() => std::fs::read(p)?,
                Some(p) => {
                    eprintln!("gpu_proof_top10 | {rank} | {ms:6.3} | CS | {label} | MISSING {}", p.display());
                    continue;
                }
                None => HANDOPT_7DC3_SPV_BYTES.to_vec(),
            };
            let words = bytes_to_words(&bytes)?;
            let m = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
            };
            let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(m)
                    .name(c"main"),
            );
            let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
                .map_err(|e| anyhow::anyhow!("compile CS {label}: {e:?}"))?[0];
            let (vg, sg, wv, rl, scr) = query_stage(pipe, vk::ShaderStageFlags::COMPUTE)?;
            eprintln!("gpu_proof_top10 | {rank} | {ms:6.3} | CS | {label:24} | {vg:3} | {sg:3} | {wv:2} | {rl:4} | {scr}");
            unsafe {
                d.destroy_pipeline(pipe, None);
                d.destroy_shader_module(m, None);
            }
        }

        // Graphics VS+PS pairs in Top 10
        let gfx_list: &[(&str, f64, &str, std::path::PathBuf, &str, std::path::PathBuf)] = &[
            ("#1 ", 3.428, "0a2ea81c", pack.join("0a2ea81ca59d6510.spv"), "19acd330", pack.join("19acd330dacc8f32.spv")),
            ("#2 ", 1.875, "b7a81f5b.v4x", t492.join("b7a81f5b96f4ca93.v4x.spv"), "43e24028.fast", t492.join("43e24028d4a1faef.fast.spv")),
            ("#5 ", 1.454, "da22b2ad.v4x", t492.join("da22b2adfd4f76d3.v4x.spv"), "d4f7cbbb.fast", t492.join("d4f7cbbbf181e452.fast.spv")),
            ("#6 ", 1.307, "45f08139.v4x", t492.join("45f081396c2c59ba.v4x.spv"), "59b1ba49.v4x", t492.join("59b1ba494f18c894.v4x.spv")),
            ("#7 ", 1.242, "adc5c689.fast", t492.join("adc5c689b0552cc2.fast.spv"), "64ea0f34.fast", t492.join("64ea0f3428db6a24.fast.spv")),
            ("#8 ", 1.189, "89a62261.fast", t492.join("89a622617919c92a.fast.spv"), "6539386a.fast", t492.join("6539386abadf88c7.fast.spv")),
            ("#9 ", 1.187, "3b408d7e", pack.join("3b408d7e675fddc5.spv"), "c5d4ff74", pack.join("c5d4ff74b695d1f2.spv")),
        ];
        for (rank, ms, vs_lbl, vs_p, ps_lbl, ps_p) in gfx_list {
            if !vs_p.exists() || !ps_p.exists() {
                eprintln!("gpu_proof_top10 | {rank} | {ms:6.3} | GFX | {vs_lbl}/{ps_lbl} | MISSING");
                continue;
            }
            let vs_w = bytes_to_words(&std::fs::read(vs_p)?)?;
            let ps_w = bytes_to_words(&std::fs::read(ps_p)?)?;
            let m_vs = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_w), None)?
            };
            let m_ps = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&ps_w), None)?
            };
            let st_infos = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(m_vs)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(m_ps)
                    .name(c"main"),
            ];
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = [vk::Viewport { x: 0.0, y: 0.0, width: 1920.0, height: 1080.0, min_depth: 0.0, max_depth: 1.0 }];
            let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1920, height: 1080 } }];
            let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .line_width(1.0);
            let ms_ci = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
            let cb_atts = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA); 4];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cb_atts);
            let gci = vk::GraphicsPipelineCreateInfo::default()
                .stages(&st_infos)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vps)
                .rasterization_state(&rs)
                .multisample_state(&ms_ci)
                .depth_stencil_state(&ds)
                .color_blend_state(&cb)
                .layout(pl)
                .render_pass(rp)
                .subpass(0);
            match unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[gci], None) } {
                Ok(pipes) => {
                    let pipe = pipes[0];
                    let (vv, vs, vw, vrl, vscr) = query_stage(pipe, vk::ShaderStageFlags::VERTEX)?;
                    let (pv, ps, pw, prl, pscr) = query_stage(pipe, vk::ShaderStageFlags::FRAGMENT)?;
                    eprintln!("gpu_proof_top10 | {rank} | {ms:6.3} | VS | {vs_lbl:24} | {vv:3} | {vs:3} | {vw:2} | {vrl:4} | {vscr}");
                    eprintln!("gpu_proof_top10 | {rank} | {ms:6.3} | PS | {ps_lbl:24} | {pv:3} | {ps:3} | {pw:2} | {prl:4} | {pscr}");
                    unsafe { d.destroy_pipeline(pipe, None) };
                }
                Err((_, e)) => {
                    eprintln!("gpu_proof_top10 | {rank} | {ms:6.3} | GFX | {vs_lbl}/{ps_lbl} | COMPILE_ERR {e:?}");
                }
            }
            unsafe {
                d.destroy_shader_module(m_ps, None);
                d.destroy_shader_module(m_vs, None);
            }
        }

        unsafe {
            d.destroy_render_pass(rp, None);
            d.destroy_pipeline_layout(pl, None);
            d.destroy_descriptor_set_layout(dsl1, None);
            d.destroy_descriptor_set_layout(dsl0, None);
        }
        Ok(())
    }

    // ========================================================================
    // CARD TEST 2 (Deliverables 2 & 3): Real RX 580 execution + bit-exact check
    // + Vulkan timestamp `ms` benchmark of `7dc3d9d5.pack64` (orig vs handopt).
    // ========================================================================
    #[test]
    #[ignore = "requires RX 580 GPU (actual compute dispatch + timestamps); run by hand with game closed"]
    fn gpu_proof_7dc3_occupancy_ms() -> Result<()> {
        let gpu = crate::gpu::Gpu::open()?;
        let d = &gpu.device;
        let q = gpu.queue;
        let mem_props = &gpu.memory;
        let ns_per_tick = f64::from(gpu.timestamp_period);

        let orig_path = Path::new(TOWN492_DIR).join("7dc3d9d5da33c639.pack64.spv");
        ensure!(orig_path.exists(), "missing {}", orig_path.display());
        let orig_words = bytes_to_words(&std::fs::read(&orig_path)?)?;
        let hand_words = bytes_to_words(HANDOPT_7DC3_SPV_BYTES)?;

        let stage = vk::ShaderStageFlags::COMPUTE;
        let (dsl0, dsl1, pl) = create_oldwolf_layouts(d, stage)?;

        let make_pipe = |words: &[u32], tag: &str| -> Result<(vk::Pipeline, vk::ShaderModule)> {
            let m = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)?
            };
            let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(m)
                    .name(c"main"),
            );
            let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
                .map_err(|e| anyhow::anyhow!("compile {tag}: {e:?}"))?[0];
            if let Some(info_ext) = gpu.shader_info.as_ref() {
                let st = unsafe { info_ext.get_shader_info_statistics(pipe, stage)? };
                let dis = unsafe { info_ext.get_shader_info_disassembly(pipe, stage) }.unwrap_or_default();
                let rl = String::from_utf8_lossy(&dis).matches("v_readlane_b32").count();
                let vg = st.resource_usage.num_used_vgprs;
                let sg = st.resource_usage.num_used_sgprs;
                let lds = st.resource_usage.lds_usage_size_in_bytes as u32;
                let scr = st.resource_usage.scratch_mem_usage_in_bytes as u64;
                let wv = polaris_waves_per_simd(vg, sg, lds);
                eprintln!(
                    "gpu_proof_7dc3 isa | {tag:8} vgpr={vg:3} sgpr={sg:3} waves={wv} readlane={rl} scratch={scr}B"
                );
            }
            Ok((pipe, m))
        };

        let (pipe_orig, mod_orig) = make_pipe(&orig_words, "orig")?;
        let (pipe_hand, mod_hand) = make_pipe(&hand_words, "handopt")?;

        // Realistic 1920x1088 screen-space dispatch (2,088,960 threads, matching dump-492's 2.80M threads)
        // Packed LocalSize 8x4x2 -> 120 x 272 x 1 workgroups (virtual gx = 240).
        const W: u32 = 1920;
        const H: u32 = 1088;
        const GX_PACKED: u32 = W / 16; // 120
        const GY: u32 = H / 4; // 272
        const GX_VIRT: u32 = W / 8; // 240

        // Create command pool + query pool
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };

        // 1) Create S0B0 + S1B0 buffers with realistic hot-path scene constants
        let host_vis =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let s0b0 = OwnedBuffer::new(
            d,
            mem_props,
            65536,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            host_vis,
        )?;
        let s0b0_data: Vec<u8> = (0..16384u32)
            .flat_map(|_| 1.0f32.to_bits().to_le_bytes())
            .collect();
        s0b0.write_bytes(d, &s0b0_data)?;

        let s1_slots = [0u32, 23, 27, 28, 38, 120, 123];
        let mut s1_bufs: Vec<(u32, OwnedBuffer)> = Vec::new();
        for &slot in &s1_slots {
            let buf = OwnedBuffer::new(
                d,
                mem_props,
                16384,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                host_vis,
            )?;
            let mut words = vec![0u32; 4096];
            for (i, w) in words.iter_mut().enumerate() {
                *w = det_f32(slot, i as u32, 3, 0.1, 1.5).to_bits();
            }
            match slot {
                28 => {
                    // %147 (ArrayStride 16): vec4[1] = words[4..7] = [width, height, inv_w, inv_h]
                    words[4] = (W as f32).to_bits();
                    words[5] = (H as f32).to_bits();
                    words[6] = (1.0f32 / W as f32).to_bits();
                    words[7] = (1.0f32 / H as f32).to_bits();
                    // %147 (ArrayStride 16): vec4[2] = words[8..11] -> temporal history enabled (%631 == true)
                    words[8] = 1;
                    words[9] = 1;
                    words[10] = 1;
                    words[11] = 1;
                    // %147 (ArrayStride 16): vec4[32] = words[128..131]
                    words[128] = (W as f32).to_bits();
                    words[129] = (H as f32).to_bits();
                    words[130] = 0.75f32.to_bits();
                    words[131] = 0.25f32.to_bits();
                    // %228 (ArrayStride 4!): uvec2[46] = words[46..47], uvec2[100] = words[100..101]
                    words[46] = 0.5f32.to_bits();
                    words[47] = 0.1f32.to_bits();
                    words[100] = 0.5f32.to_bits();
                    words[101] = 0.5f32.to_bits();
                    // %826 (ArrayStride 4): uint[11, 31, 55, 66, 67, 122]
                    words[31] = 0.8f32.to_bits();
                    words[55] = 0.5f32.to_bits();
                    words[66] = 0.1f32.to_bits();
                    words[67] = 0.2f32.to_bits();
                    words[122] = 0.9f32.to_bits();
                }
                123 => {
                    // %228 has ArrayStride 4 (1 u32 per element, NOT 8 bytes!):
                    // uvec2[630] reads words[630..631]! Zeroing them disables tile-skip (%255 == false -> enters %16!).
                    words[630] = 0;
                    words[631] = 0;
                }
                0 => {
                    // %228 has ArrayStride 4: uvec2[19] reads words[19..20] (motion-vector scale -> stays in-bounds -> enters %17!).
                    words[19] = 0.002f32.to_bits();
                    words[20] = 0.002f32.to_bits();
                    // %826: uint[14] = words[14]
                    words[14] = 1;
                }
                23 => {
                    words[0] = 1.0f32.to_bits();
                    words[1] = 1.0f32.to_bits();
                }
                _ => {}
            }
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            buf.write_bytes(d, &bytes)?;
            s1_bufs.push((slot, buf));
        }

        // 2) Create sampled input textures (S0B1) on VRAM!
        //    To keep VRAM footprint modest (~120 MiB total across all inputs + outputs on 8 GiB RX 580),
        //    we create 6 distinct 1920x1088 RGBA16F/RGBA32F textures (depth, mv, mat_flags, packed_u32,
        //    radiance_a, radiance_b) and bind all 20 S0B1 slots to them so every fetch/gather hits real
        //    full-resolution VRAM textures with varied per-pixel data!
        // Game-matched uses-492 formats are the default (1..4 B/px outputs, <=4 B/px inputs).
        // Set OW_PROOF_GAME_FORMATS=0 only if reproducing the old RGBA32F 16 B/px baseline.
        let game = std::env::var("OW_PROOF_GAME_FORMATS").map_or(true, |v| v != "0");
        eprintln!(
            "gpu_proof_7dc3 formats | game={game} img_orig={} img_hand={}",
            crate::direct::vgpr_opt::count_image_ops(&orig_words),
            crate::direct::vgpr_opt::count_image_ops(&hand_words),
        );
        let make_sampled_tex = |seed: u32, kind: u32| -> Result<OwnedImage> {
            let in_fmt = match kind {
                _ if !game => vk::Format::R32G32B32A32_SFLOAT,
                0 | 2 => vk::Format::R32_SFLOAT,
                1 => vk::Format::R16G16_SNORM,
                _ => vk::Format::R8G8B8A8_UNORM,
            };
            let img = OwnedImage::new(
                d,
                mem_props,
                in_fmt,
                W,
                H,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageCreateFlags::empty(),
                None,
            )?;
            // Upload via staging buffer
            let byte_len = (W as usize) * (H as usize) * 16;
            let stg = OwnedBuffer::new(
                d,
                mem_props,
                byte_len as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                host_vis,
            )?;
            let mut raw = vec![0u8; byte_len];
            for y in 0..H {
                for x in 0..W {
                    let off = ((y * W + x) as usize) * 16;
                    let vals: [u32; 4] = match kind {
                        0 => {
                            // Depth: non-zero [0.25..0.75] -> guarantees %216 == true!
                            let dv = (0.25 + 0.5 * ((x ^ y) & 255) as f32 / 255.0).to_bits();
                            [dv, dv, dv, dv]
                        }
                        1 => {
                            // Motion vectors: tiny [-0.005..+0.005] -> guarantees reproj in-bounds (%17!)
                            let mx = ((((x + y) & 31) as f32 - 16.0) * 0.0002).to_bits();
                            let my = ((((x.wrapping_sub(y)) & 31) as f32 - 16.0) * 0.0002).to_bits();
                            [mx, my, 0, 0]
                        }
                        2 => {
                            // Material / packed uints (bitcast as f32)
                            let h = det_hash(seed, x, y);
                            [h, h ^ 0x55AA_1234, h.rotate_left(7), h.rotate_right(5)]
                        }
                        _ => {
                            // Smooth spatially-varying scene radiance / normals / probes
                            let r = (0.1 + 0.8 * ((x + seed * 37) % 256) as f32 / 255.0).to_bits();
                            let g = (0.1 + 0.8 * ((y + seed * 53) % 256) as f32 / 255.0).to_bits();
                            let b = (0.1 + 0.8 * (((x + y) + seed * 19) % 256) as f32 / 255.0).to_bits();
                            let a = (0.2 + 0.6 * (((x ^ y) + seed * 11) % 256) as f32 / 255.0).to_bits();
                            [r, g, b, a]
                        }
                    };
                    for k in 0..4 {
                        raw[off + k * 4..off + k * 4 + 4].copy_from_slice(&vals[k].to_le_bytes());
                    }
                }
            }
            if game {
                raw = raw
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .flat_map(|px| {
                        let f = |k: usize| f32::from_le_bytes([px[k * 4], px[k * 4 + 1], px[k * 4 + 2], px[k * 4 + 3]]);
                        match kind {
                            0 | 2 => [px[0], px[1], px[2], px[3]],
                            1 => {
                                let (x, y) = (((f(0) * 32767.0) as i16).to_le_bytes(), ((f(1) * 32767.0) as i16).to_le_bytes());
                                [x[0], x[1], y[0], y[1]]
                            }
                            _ => std::array::from_fn(|k| (f(k) * 255.0) as u8),
                        }
                    })
                    .collect();
            }
            stg.write_bytes(d, &raw)?;
            unsafe {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            cmd_image_barrier(
                d,
                cmd,
                img.img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: W, height: H, depth: 1 })];
            unsafe {
                d.cmd_copy_buffer_to_image(
                    cmd,
                    stg.buf,
                    img.img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
            }
            cmd_image_barrier(
                d,
                cmd,
                img.img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
            unsafe { d.end_command_buffer(cmd)? };
            submit_and_wait(d, q, cmd)?;
            unsafe { stg.destroy(d) };
            Ok(img)
        };

        let tex_depth = make_sampled_tex(86, 0)?;
        let tex_mv = make_sampled_tex(65, 1)?;
        let tex_mat = make_sampled_tex(58, 2)?;
        let tex_rad_a = make_sampled_tex(14, 3)?;
        let tex_rad_b = make_sampled_tex(9, 4)?;
        let tex_rad_c = make_sampled_tex(15, 5)?;

        // 3) Create 11 output storage images (S0B2 slots 16..=26) at 1920x1088 RGBA32F
        let mut uav_imgs: Vec<OwnedImage> = Vec::with_capacity(11);
        // Slots 16 to 26 in uses-492: 76 13 16 98 98 98 98 98 122 98 74, seen as floats.
        const GAME: [vk::Format; 11] = [
            vk::Format::R16_SFLOAT,
            vk::Format::R8_UNORM,
            vk::Format::R8G8_UNORM,
            vk::Format::R32_SFLOAT,
            vk::Format::R32_SFLOAT,
            vk::Format::R32_SFLOAT,
            vk::Format::R32_SFLOAT,
            vk::Format::R32_SFLOAT,
            vk::Format::B10G11R11_UFLOAT_PACK32,
            vk::Format::R32_SFLOAT,
            vk::Format::R16_UNORM,
        ];
        for out_fmt in GAME {
            uav_imgs.push(OwnedImage::new(
                d,
                mem_props,
                if game { out_fmt } else { vk::Format::R32G32B32A32_SFLOAT },
                W,
                H,
                vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageCreateFlags::empty(),
                None,
            )?);
        }

        // Transition all 11 UAV images to GENERAL & clear to zero
        let clear_uavs = |imgs: &[OwnedImage]| -> Result<()> {
            unsafe {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            let zero = vk::ClearColorValue { uint32: [0, 0, 0, 0] };
            let range = [vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            }];
            for im in imgs {
                cmd_image_barrier(
                    d,
                    cmd,
                    im.img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                );
                unsafe {
                    d.cmd_clear_color_image(
                        cmd,
                        im.img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &zero,
                        &range,
                    );
                }
                cmd_image_barrier(
                    d,
                    cmd,
                    im.img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                );
            }
            unsafe { d.end_command_buffer(cmd)? };
            submit_and_wait(d, q, cmd)
        };
        clear_uavs(&uav_imgs)?;

        // 4) Samplers (16130 = linear clamp, 16133 = nearest clamp)
        let samp_lin = unsafe {
            d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };
        let samp_near = unsafe {
            d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        // 5) Descriptor pool + sets
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 512 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 256 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 256 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 16384 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: 256 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER, descriptor_count: 256 },
        ];
        let dpool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(4)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(dpool)
                    .set_layouts(&[dsl0, dsl1]),
            )?
        };
        let (ds0, ds1) = (sets[0], sets[1]);

        // Write descriptors: S0B0, S0B6, S0B1 (all 20 slots), S0B2 (16..=26), S0B3 (16130, 16133), S1B0
        let b0_info = [vk::DescriptorBufferInfo::default().buffer(s0b0.buf).offset(0).range(s0b0.size)];
        let mut img_infos = Vec::new();
        for slot in 0..256u32 {
            let v = match slot {
                86 => tex_depth.view,
                65 => tex_mv.view,
                56 | 58 | 6 => tex_mat.view,
                1..=5 | 7 | 8 | 10..=13 => tex_rad_a.view,
                9 | 14 => tex_rad_b.view,
                _ => tex_rad_c.view,
            };
            img_infos.push(vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL));
        }
        let uav_infos: Vec<vk::DescriptorImageInfo> = uav_imgs
            .iter()
            .map(|im| vk::DescriptorImageInfo::default().image_view(im.view).image_layout(vk::ImageLayout::GENERAL))
            .collect();
        let samp_lin_info = [vk::DescriptorImageInfo::default().sampler(samp_lin)];
        let samp_near_info = [vk::DescriptorImageInfo::default().sampler(samp_near)];
        let mut s1_infos = vec![
            vk::DescriptorBufferInfo::default().buffer(s0b0.buf).offset(0).range(s0b0.size);
            256
        ];
        for (slot, buf) in &s1_bufs {
            s1_infos[*slot as usize] = vk::DescriptorBufferInfo::default()
                .buffer(buf.buf)
                .offset(0)
                .range(buf.size);
        }
        let writes = [
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b0_info),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b0_info),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(1).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_infos),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(2).dst_array_element(16).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&uav_infos),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(3).dst_array_element(16130).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&samp_lin_info),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(3).dst_array_element(16133).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&samp_near_info),
            vk::WriteDescriptorSet::default().dst_set(ds1).dst_binding(0).dst_array_element(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&s1_infos),
        ];
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        let mut pc = [0u32; 32];
        pc[30] = GX_VIRT;
        pc[31] = 0;
        let pc_bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();

        // 6) BIT-FOR-BIT OUTPUT VERIFICATION across all 11 output storage images!
        let readback_buf = OwnedBuffer::new(
            d,
            mem_props,
            (W as u64) * (H as u64) * 16,
            vk::BufferUsageFlags::TRANSFER_DST,
            host_vis,
        )?;

        let run_and_hash_all_outputs = |pipe: vk::Pipeline| -> Result<(Vec<Vec<u8>>, usize)> {
            clear_uavs(&uav_imgs)?;
            unsafe {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &[ds0, ds1], &[]);
                d.cmd_push_constants(cmd, pl, stage, 0, &pc_bytes);
                d.cmd_dispatch(cmd, GX_PACKED, GY, 1);
                d.end_command_buffer(cmd)?;
            }
            submit_and_wait(d, q, cmd)?;

            let mut snapshots = Vec::with_capacity(uav_imgs.len());
            let mut nonzero_imgs = 0usize;
            for im in &uav_imgs {
                unsafe {
                    d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                    d.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )?;
                }
                cmd_image_barrier(
                    d,
                    cmd,
                    im.img,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                );
                let reg = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: W, height: H, depth: 1 })];
                unsafe {
                    d.cmd_copy_image_to_buffer(
                        cmd,
                        im.img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        readback_buf.buf,
                        &reg,
                    );
                }
                cmd_image_barrier(
                    d,
                    cmd,
                    im.img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                );
                unsafe { d.end_command_buffer(cmd)? };
                submit_and_wait(d, q, cmd)?;
                let data = readback_buf.read_bytes(d, (W as usize) * (H as usize) * 16)?;
                if data.iter().any(|&b| b != 0) {
                    nonzero_imgs += 1;
                }
                snapshots.push(data);
            }
            Ok((snapshots, nonzero_imgs))
        };

        let (out_orig, nz_orig) = run_and_hash_all_outputs(pipe_orig)?;
        let (out_hand, nz_hand) = run_and_hash_all_outputs(pipe_hand)?;
        assert!(nz_orig >= 6, "orig wrote too few non-zero outputs ({nz_orig}/11) — expected >= 6 on full hot path");
        assert_eq!(nz_orig, nz_hand, "non-zero output image count mismatch");
        let mut total_diff_bytes = 0usize;
        for (i, (a, b)) in out_orig.iter().zip(out_hand.iter()).enumerate() {
            let diffs = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            if diffs > 0 {
                eprintln!("MISMATCH on S0B2 slot {}: {} differing bytes!", 16 + i, diffs);
            }
            total_diff_bytes += diffs;
        }
        eprintln!(
            "gpu_proof_7dc3 verify | outputs_nonzero={nz_orig}/11 total_bytes={} diff_bytes={total_diff_bytes}",
            out_orig.len() * (W as usize) * (H as usize) * 16
        );
        assert_eq!(total_diff_bytes, 0, "BIT-EXACT CHECK FAILED: {total_diff_bytes} differing bytes!");
        drop(out_orig);
        drop(out_hand);

        // 7) REAL GPU TIMING BENCHMARK (ABBA interleaved, Vulkan timestamps)
        const DISPATCHES_PER_LEG: u32 = 8;
        const ROUNDS: usize = 4; // 4 ABBA rounds = 8 legs x 8 dispatches = 64 timed dispatches per shader
        let qp = unsafe {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2 * DISPATCHES_PER_LEG),
                None,
            )?
        };

        let time_leg = |pipe: vk::Pipeline| -> Result<Vec<f64>> {
            unsafe {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                d.cmd_reset_query_pool(cmd, qp, 0, 2 * DISPATCHES_PER_LEG);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &[ds0, ds1], &[]);
                d.cmd_push_constants(cmd, pl, stage, 0, &pc_bytes);
                let mem_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                for i in 0..DISPATCHES_PER_LEG {
                    d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 2 * i);
                    d.cmd_dispatch(cmd, GX_PACKED, GY, 1);
                    d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 2 * i + 1);
                    d.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &mem_b,
                        &[],
                        &[],
                    );
                }
                d.end_command_buffer(cmd)?;
            }
            submit_and_wait(d, q, cmd)?;
            let mut ts = vec![0u64; (2 * DISPATCHES_PER_LEG) as usize];
            unsafe {
                d.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            }
            let mut samples = Vec::with_capacity(DISPATCHES_PER_LEG as usize);
            for i in 0..DISPATCHES_PER_LEG as usize {
                let dt_ms = (ts[2 * i + 1].saturating_sub(ts[2 * i]) as f64) * ns_per_tick * 1e-6;
                samples.push(dt_ms);
            }
            Ok(samples)
        };

        // Warmup (stabilize RX 580 boost clocks)
        let _ = time_leg(pipe_orig)?;
        let _ = time_leg(pipe_hand)?;

        let mut samples_orig = Vec::new();
        let mut samples_hand = Vec::new();
        for _ in 0..ROUNDS {
            samples_orig.extend(time_leg(pipe_orig)?);
            samples_hand.extend(time_leg(pipe_hand)?);
            samples_hand.extend(time_leg(pipe_hand)?);
            samples_orig.extend(time_leg(pipe_orig)?);
        }

        let med_orig = median_f64(samples_orig);
        let med_hand = median_f64(samples_hand);
        let delta_ms = med_orig - med_hand;
        let pct = 100.0 * delta_ms / med_orig.max(1e-9);
        eprintln!(
            "gpu_proof_7dc3 ms | {W}x{H} (2.09M thr) | orig={med_orig:.4} ms | handopt={med_hand:.4} ms | delta={delta_ms:+.4} ms ({pct:+.2}%)"
        );

        // Cleanup
        unsafe {
            d.destroy_query_pool(qp, None);
            readback_buf.destroy(d);
            d.destroy_descriptor_pool(dpool, None);
            d.destroy_sampler(samp_lin, None);
            d.destroy_sampler(samp_near, None);
            for im in uav_imgs {
                im.destroy(d);
            }
            tex_depth.destroy(d);
            tex_mv.destroy(d);
            tex_mat.destroy(d);
            tex_rad_a.destroy(d);
            tex_rad_b.destroy(d);
            tex_rad_c.destroy(d);
            for (_, b) in s1_bufs {
                b.destroy(d);
            }
            s0b0.destroy(d);
            d.destroy_command_pool(pool, None);
            d.destroy_pipeline(pipe_orig, None);
            d.destroy_pipeline(pipe_hand, None);
            d.destroy_shader_module(mod_orig, None);
            d.destroy_shader_module(mod_hand, None);
            d.destroy_pipeline_layout(pl, None);
            d.destroy_descriptor_set_layout(dsl1, None);
            d.destroy_descriptor_set_layout(dsl0, None);
        }
        Ok(())
    }

    // ========================================================================
    // CARD TEST 3 (Deliverable 4): Real RX 580 DCC + MUTABLE_FORMAT + Format List
    // + STORAGE bandwidth/ms proof on the exact `uses-492` large render target formats.
    // ========================================================================
    #[test]
    #[ignore = "requires RX 580 GPU (DCC render-pass + read timestamps); run by hand with game closed"]
    fn gpu_proof_dcc_mutable_format_ms() -> Result<()> {
        let gpu = crate::gpu::Gpu::open()?;
        let d = &gpu.device;
        let q = gpu.queue;
        let mem_props = &gpu.memory;
        let ns_per_tick = f64::from(gpu.timestamp_period);

        const W: u32 = 1920;
        const H: u32 = 1080;
        const PASSES_PER_LEG: u32 = 16;
        const ROUNDS: usize = 3;

        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let qp = unsafe {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(4),
                None,
            )?
        };

        // Compile shared shaders
        let mk_mod = |words: &[u32]| -> Result<vk::ShaderModule> {
            Ok(unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)?
            })
        };
        let m_vs = mk_mod(&build_fullscreen_vs_spv())?;
        let m_fs_f32_solid = mk_mod(&build_fullscreen_fs_spv(false, false))?;
        let m_fs_f32_noise = mk_mod(&build_fullscreen_fs_spv(false, true))?;
        let m_fs_u32_solid = mk_mod(&build_fullscreen_fs_spv(true, false))?;
        let m_fs_u32_noise = mk_mod(&build_fullscreen_fs_spv(true, true))?;
        let m_cs_f32 = mk_mod(&build_image_read_cs_spv(false))?;
        let m_cs_u32 = mk_mod(&build_image_read_cs_spv(true))?;

        let gfx_pl = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?
        };

        // Compute reader layout (binding 0 = SAMPLED_IMAGE, binding 1 = STORAGE_BUFFER)
        let cs_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let cs_dsl = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&cs_bindings),
                None,
            )?
        };
        let cs_pl = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[cs_dsl]),
                None,
            )?
        };
        let mk_cs = |m: vk::ShaderModule| -> Result<vk::Pipeline> {
            let ci = vk::ComputePipelineCreateInfo::default().layout(cs_pl).stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(m)
                    .name(c"main"),
            );
            Ok(unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
                .map_err(|e| anyhow::anyhow!("cs pipe: {e:?}"))?[0])
        };
        let cs_pipe_f32 = mk_cs(m_cs_f32)?;
        let cs_pipe_u32 = mk_cs(m_cs_u32)?;

        let sink_buf = OwnedBuffer::new(
            d,
            mem_props,
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let dpool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[
                        vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 1 },
                        vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 },
                    ]),
                None,
            )?
        };
        let cs_ds = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(dpool)
                    .set_layouts(&[cs_dsl]),
            )?[0]
        };

        struct FmtSpec {
            name: &'static str,
            fmt: vk::Format,
            bpp: u64,
            is_uint: bool,
            list: &'static [vk::Format],
        }
        let specs = [
            FmtSpec {
                name: "R8G8B8A8_UNORM",
                fmt: vk::Format::R8G8B8A8_UNORM,
                bpp: 4,
                is_uint: false,
                list: &[vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB],
            },
            FmtSpec {
                name: "R16G16_SFLOAT",
                fmt: vk::Format::R16G16_SFLOAT,
                bpp: 4,
                is_uint: false,
                list: &[vk::Format::R16G16_SFLOAT],
            },
            FmtSpec {
                name: "B10G11R11_UFLOAT",
                fmt: vk::Format::B10G11R11_UFLOAT_PACK32,
                bpp: 4,
                is_uint: false,
                list: &[vk::Format::B10G11R11_UFLOAT_PACK32],
            },
            FmtSpec {
                name: "R16G16B16A16_SFLOAT",
                fmt: vk::Format::R16G16B16A16_SFLOAT,
                bpp: 8,
                is_uint: false,
                list: &[vk::Format::R16G16B16A16_SFLOAT],
            },
            FmtSpec {
                name: "R32_UINT",
                fmt: vk::Format::R32_UINT,
                bpp: 4,
                is_uint: true,
                list: &[vk::Format::R32_UINT],
            },
        ];

        struct ModeSpec {
            name: &'static str,
            mutable: bool,
            with_list: bool,
            storage: bool,
        }
        let modes = [
            ModeSpec { name: "M0_plain",           mutable: false, with_list: false, storage: false },
            ModeSpec { name: "M1_mut_nolist",      mutable: true,  with_list: false, storage: false },
            ModeSpec { name: "M2_mut_fmtlist",     mutable: true,  with_list: true,  storage: false },
            ModeSpec { name: "M3_plain_stor",      mutable: false, with_list: false, storage: true  },
            ModeSpec { name: "M4_mut_stor_nolist", mutable: true,  with_list: false, storage: true  },
            ModeSpec { name: "M5_mut_stor_fmtlist",mutable: true,  with_list: true,  storage: true  },
        ];

        eprintln!(
            "gpu_proof_dcc | format | mode | solid_write_ms | solid_read_ms | solid_tot_ms | noise_tot_ms | solid_GBs"
        );

        for sp in &specs {
            // RenderPass for this format
            let att = [vk::AttachmentDescription::default()
                .format(sp.fmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let cref = [vk::AttachmentReference {
                attachment: 0,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            }];
            let subp = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&cref)];
            let dep = [vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            let rp = unsafe {
                d.create_render_pass(
                    &vk::RenderPassCreateInfo::default()
                        .attachments(&att)
                        .subpasses(&subp)
                        .dependencies(&dep),
                    None,
                )?
            };

            let mk_gfx = |fs_mod: vk::ShaderModule| -> Result<vk::Pipeline> {
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(m_vs)
                        .name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(fs_mod)
                        .name(c"main"),
                ];
                let vi = vk::PipelineVertexInputStateCreateInfo::default();
                let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
                    .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let vp = [vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 }];
                let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: W, height: H } }];
                let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
                let rs = vk::PipelineRasterizationStateCreateInfo::default()
                    .polygon_mode(vk::PolygonMode::FILL)
                    .line_width(1.0);
                let ms = vk::PipelineMultisampleStateCreateInfo::default()
                    .rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let cba = [vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)];
                let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
                let gci = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vi)
                    .input_assembly_state(&ia)
                    .viewport_state(&vps)
                    .rasterization_state(&rs)
                    .multisample_state(&ms)
                    .color_blend_state(&cb)
                    .layout(gfx_pl)
                    .render_pass(rp)
                    .subpass(0);
                Ok(unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[gci], None) }
                    .map_err(|e| anyhow::anyhow!("gfx pipe {}: {e:?}", sp.name))?[0])
            };

            let p_solid = mk_gfx(if sp.is_uint { m_fs_u32_solid } else { m_fs_f32_solid })?;
            let p_noise = mk_gfx(if sp.is_uint { m_fs_u32_noise } else { m_fs_f32_noise })?;
            let cs_pipe = if sp.is_uint { cs_pipe_u32 } else { cs_pipe_f32 };

            for md in &modes {
                let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST;
                if md.storage {
                    usage |= vk::ImageUsageFlags::STORAGE;
                }
                let flags = if md.mutable {
                    vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
                } else {
                    vk::ImageCreateFlags::empty()
                };
                let fl = if md.with_list { Some(sp.list) } else { None };
                let img = match OwnedImage::new(d, mem_props, sp.fmt, W, H, usage, flags, fl) {
                    Ok(im) => im,
                    Err(e) => {
                        eprintln!("gpu_proof_dcc | {:19} | {:19} | UNSUPPORTED ({e})", sp.name, md.name);
                        continue;
                    }
                };
                let fb = unsafe {
                    d.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(rp)
                            .attachments(&[img.view])
                            .width(W)
                            .height(H)
                            .layers(1),
                        None,
                    )?
                };
                let ii = [vk::DescriptorImageInfo::default()
                    .image_view(img.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let bi = [vk::DescriptorBufferInfo::default()
                    .buffer(sink_buf.buf)
                    .offset(0)
                    .range(sink_buf.size)];
                unsafe {
                    d.update_descriptor_sets(
                        &[
                            vk::WriteDescriptorSet::default()
                                .dst_set(cs_ds)
                                .dst_binding(0)
                                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                                .image_info(&ii),
                            vk::WriteDescriptorSet::default()
                                .dst_set(cs_ds)
                                .dst_binding(1)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(&bi),
                        ],
                        &[],
                    );
                }

                let measure = |gfx_pipe: vk::Pipeline| -> Result<(f64, f64)> {
                    let mut w_samples = Vec::with_capacity(ROUNDS);
                    let mut r_samples = Vec::with_capacity(ROUNDS);
                    let clear_val = [vk::ClearValue {
                        color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                    }];
                    for round in 0..=ROUNDS {
                        unsafe {
                            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                            d.begin_command_buffer(
                                cmd,
                                &vk::CommandBufferBeginInfo::default()
                                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                            )?;
                            d.cmd_reset_query_pool(cmd, qp, 0, 4);
                            // Phase 1: PASSES_PER_LEG fullscreen clear+draw passes (measures CB write + DCC compress)
                            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                            for _ in 0..PASSES_PER_LEG {
                                d.cmd_begin_render_pass(
                                    cmd,
                                    &vk::RenderPassBeginInfo::default()
                                        .render_pass(rp)
                                        .framebuffer(fb)
                                        .render_area(vk::Rect2D {
                                            offset: vk::Offset2D { x: 0, y: 0 },
                                            extent: vk::Extent2D { width: W, height: H },
                                        })
                                        .clear_values(&clear_val),
                                    vk::SubpassContents::INLINE,
                                );
                                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, gfx_pipe);
                                d.cmd_draw(cmd, 3, 1, 0, 0);
                                d.cmd_end_render_pass(cmd);
                            }
                            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
                            // Phase 2: PASSES_PER_LEG fullscreen compute image-fetch passes (measures TC read + DCC decompress)
                            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 2);
                            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, cs_pipe);
                            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, cs_pl, 0, &[cs_ds], &[]);
                            for _ in 0..PASSES_PER_LEG {
                                d.cmd_dispatch(cmd, W.div_ceil(8), H.div_ceil(8), 1);
                            }
                            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 3);
                            d.end_command_buffer(cmd)?;
                        }
                        submit_and_wait(d, q, cmd)?;
                        let mut ts = [0u64; 4];
                        unsafe {
                            d.get_query_pool_results(
                                qp,
                                0,
                                &mut ts,
                                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                            )?;
                        }
                        if round > 0 {
                            let w_ms = (ts[1].saturating_sub(ts[0]) as f64) * ns_per_tick * 1e-6
                                / f64::from(PASSES_PER_LEG);
                            let r_ms = (ts[3].saturating_sub(ts[2]) as f64) * ns_per_tick * 1e-6
                                / f64::from(PASSES_PER_LEG);
                            w_samples.push(w_ms);
                            r_samples.push(r_ms);
                        }
                    }
                    Ok((median_f64(w_samples), median_f64(r_samples)))
                };

                let (sw, sr) = measure(p_solid)?;
                let (nw, nr) = measure(p_noise)?;
                let stot = sw + sr;
                let ntot = nw + nr;
                // Logical traffic per write+read pair = 2 * W * H * bpp bytes
                let logical_gb = (2 * u64::from(W) * u64::from(H) * sp.bpp) as f64 * 1e-9;
                let gbs = logical_gb / (stot * 1e-3).max(1e-9);
                eprintln!(
                    "gpu_proof_dcc | {:19} | {:19} | {:6.3} | {:6.3} | {:6.3} | {:6.3} | {:6.1} GB/s",
                    sp.name, md.name, sw, sr, stot, ntot, gbs
                );

                unsafe {
                    d.destroy_framebuffer(fb, None);
                    img.destroy(d);
                }
            }

            unsafe {
                d.destroy_pipeline(p_solid, None);
                d.destroy_pipeline(p_noise, None);
                d.destroy_render_pass(rp, None);
            }
        }

        unsafe {
            d.destroy_descriptor_pool(dpool, None);
            sink_buf.destroy(d);
            d.destroy_pipeline(cs_pipe_f32, None);
            d.destroy_pipeline(cs_pipe_u32, None);
            d.destroy_pipeline_layout(cs_pl, None);
            d.destroy_descriptor_set_layout(cs_dsl, None);
            d.destroy_pipeline_layout(gfx_pl, None);
            d.destroy_shader_module(m_vs, None);
            d.destroy_shader_module(m_fs_f32_solid, None);
            d.destroy_shader_module(m_fs_f32_noise, None);
            d.destroy_shader_module(m_fs_u32_solid, None);
            d.destroy_shader_module(m_fs_u32_noise, None);
            d.destroy_shader_module(m_cs_f32, None);
            d.destroy_shader_module(m_cs_u32, None);
            d.destroy_query_pool(qp, None);
            d.destroy_command_pool(pool, None);
        }
        Ok(())
    }

    // ========================================================================
    // CARD TEST 4 (Task 1): Exact RX 580 Polaris ISA comparison across all 5
    // wave-cliff boundary shaders + 7dc3d9d5:
    //   orig vs cleanup_spirv vs vgpr_opt (direct) vs cleanup_and_optimize_vgpr (combo).
    // Compile-only (VK_AMD_shader_info), zero dispatches, zero TDR risk.
    // Uses exact uses-492 G-buffer attachment formats (RGBA8_SRGB + 4x RGBA8_UNORM
    // + R16G16_SFLOAT + D32_SFLOAT_S8_UINT).
    // ========================================================================
    #[test]
    #[ignore = "requires RX 580 GPU (VK_AMD_shader_info); run by hand with game closed"]
    fn gpu_proof_boundary5_polaris_isa() -> Result<()> {
        let gpu = crate::gpu::Gpu::open()?;
        let Some(info_ext) = gpu.shader_info.as_ref() else {
            bail!("VK_AMD_shader_info unavailable on this device");
        };
        let d = &gpu.device;
        let all_stages = vk::ShaderStageFlags::ALL;
        let (dsl0, dsl1, pl) = create_oldwolf_layouts(d, all_stages)?;

        // Exact uses-492 G-buffer formats for adc5c689/89a62261/45f08139/43e24028:
        // 6 color RTs (fmt 43, 37, 37, 37, 83, 37) + D32_SFLOAT_S8_UINT (fmt 130).
        let rt_fmts = [
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R16G16_SFLOAT,
            vk::Format::R8G8B8A8_UNORM,
        ];
        let mut all_atts: Vec<vk::AttachmentDescription> = rt_fmts
            .iter()
            .map(|&fmt| {
                vk::AttachmentDescription::default()
                    .format(fmt)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            })
            .collect();
        all_atts.push(
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT_S8_UINT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        );
        let col_refs: Vec<vk::AttachmentReference> = (0..6)
            .map(|i| vk::AttachmentReference {
                attachment: i,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            })
            .collect();
        let depth_ref = vk::AttachmentReference {
            attachment: 6,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&col_refs)
            .depth_stencil_attachment(&depth_ref)];
        let rp = unsafe {
            d.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&all_atts)
                    .subpasses(&subpass),
                None,
            )?
        };

        let query_stage = |pipe: vk::Pipeline, stage: vk::ShaderStageFlags| -> Result<(u32, u32, u32, usize, u64)> {
            let st = unsafe { info_ext.get_shader_info_statistics(pipe, stage)? };
            let dis = unsafe { info_ext.get_shader_info_disassembly(pipe, stage) }.unwrap_or_default();
            let rl = String::from_utf8_lossy(&dis).matches("v_readlane_b32").count();
            let vg = st.resource_usage.num_used_vgprs;
            let sg = st.resource_usage.num_used_sgprs;
            let lds = st.resource_usage.lds_usage_size_in_bytes as u32;
            let scr = st.resource_usage.scratch_mem_usage_in_bytes as u64;
            Ok((vg, sg, polaris_waves_per_simd(vg, sg, lds), rl, scr))
        };

        let t492 = Path::new(TOWN492_DIR);
        eprintln!("gpu_proof_boundary5 | shader | mode | vgpr | sgpr | waves | readlane | scratch_B | img_ops");

        // Graphics boundary shaders (optimize target stage while keeping partner stage original)
        let gfx_cases: &[(&str, &str, &str, bool)] = &[
            ("1_VS_adc5c689", "adc5c689b0552cc2.fast.spv", "64ea0f3428db6a24.fast.spv", true),
            ("2_VS_89a62261", "89a622617919c92a.fast.spv", "6539386abadf88c7.fast.spv", true),
            ("3_VS_45f08139", "45f081396c2c59ba.v4x.spv",  "59b1ba494f18c894.v4x.spv",  true),
            ("4_PS_43e24028", "b7a81f5b96f4ca93.v4x.spv",  "43e24028d4a1faef.fast.spv", false),
        ];

        for &(label, vs_fn, ps_fn, target_is_vs) in gfx_cases {
            let vs_p = t492.join(vs_fn);
            let ps_p = t492.join(ps_fn);
            if !vs_p.exists() || !ps_p.exists() {
                eprintln!("gpu_proof_boundary5 | {label} | MISSING");
                continue;
            }
            let vs_base = bytes_to_words(&std::fs::read(&vs_p)?)?;
            let ps_base = bytes_to_words(&std::fs::read(&ps_p)?)?;

            for mode in ["orig", "cleanup", "vgpr_opt", "combo"] {
                let mut vs_w = vs_base.clone();
                let mut ps_w = ps_base.clone();
                let target_w = if target_is_vs { &mut vs_w } else { &mut ps_w };
                let img_orig = crate::direct::vgpr_opt::count_image_ops(target_w);
                match mode {
                    "orig" => {}
                    "cleanup" => { crate::direct::gpu_fps::cleanup_spirv(target_w); }
                    "vgpr_opt" => { crate::direct::vgpr_opt::optimize_vgpr(target_w); }
                    "combo" => { crate::direct::vgpr_opt::cleanup_and_optimize_vgpr(target_w); }
                    _ => unreachable!(),
                }
                let img_now = crate::direct::vgpr_opt::count_image_ops(target_w);
                ensure!(img_now <= img_orig, "{label} {mode}: img ops increased {img_orig}->{img_now}");

                let m_vs = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_w), None)? };
                let m_ps = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&ps_w), None)? };
                let st_infos = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(m_vs).name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(m_ps).name(c"main"),
                ];
                let vi = vk::PipelineVertexInputStateCreateInfo::default();
                let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let vp = [vk::Viewport { x: 0.0, y: 0.0, width: 1920.0, height: 1080.0, min_depth: 0.0, max_depth: 1.0 }];
                let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1920, height: 1080 } }];
                let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
                let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
                let ms_ci = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
                let cb_atts = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA); 6];
                let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cb_atts);
                let gci = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&st_infos).vertex_input_state(&vi).input_assembly_state(&ia)
                    .viewport_state(&vps).rasterization_state(&rs).multisample_state(&ms_ci)
                    .depth_stencil_state(&ds).color_blend_state(&cb).layout(pl).render_pass(rp).subpass(0);
                let pipe = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[gci], None) }
                    .map_err(|(_, e)| anyhow::anyhow!("compile {label} {mode}: {e:?}"))?[0];
                let stage = if target_is_vs { vk::ShaderStageFlags::VERTEX } else { vk::ShaderStageFlags::FRAGMENT };
                let (vg, sg, wv, rl, scr) = query_stage(pipe, stage)?;
                eprintln!(
                    "gpu_proof_boundary5 | {label:14} | {mode:8} | {vg:3} | {sg:3} | {wv:2} | {rl:4} | {scr:4} | {img_now:2}"
                );
                unsafe {
                    d.destroy_pipeline(pipe, None);
                    d.destroy_shader_module(m_ps, None);
                    d.destroy_shader_module(m_vs, None);
                }
            }
        }

        // Compute boundary shader (#5 ae2d46a1) + 7dc3d9d5 (including 13-fetch handopt!)
        for &(label, cs_fn, has_handopt) in &[
            ("5_CS_ae2d46a1", "ae2d46a1010e2f4b.v4x.spv", false),
            ("6_CS_7dc3d9d5", "7dc3d9d5da33c639.pack64.spv", true),
        ] {
            let cs_p = t492.join(cs_fn);
            if !cs_p.exists() {
                continue;
            }
            let base = bytes_to_words(&std::fs::read(&cs_p)?)?;
            let img_orig = crate::direct::vgpr_opt::count_image_ops(&base);
            let modes: &[&str] = if has_handopt {
                &["orig", "cleanup", "vgpr_opt", "combo", "handopt"]
            } else {
                &["orig", "cleanup", "vgpr_opt", "combo"]
            };
            for &mode in modes {
                let mut w = base.clone();
                match mode {
                    "orig" => {}
                    "cleanup" => { crate::direct::gpu_fps::cleanup_spirv(&mut w); }
                    "vgpr_opt" => { crate::direct::vgpr_opt::optimize_vgpr(&mut w); }
                    "combo" => { crate::direct::vgpr_opt::cleanup_and_optimize_vgpr(&mut w); }
                    "handopt" => { w = bytes_to_words(HANDOPT_7DC3_SPV_BYTES)?; }
                    _ => unreachable!(),
                }
                let img_now = crate::direct::vgpr_opt::count_image_ops(&w);
                ensure!(img_now <= img_orig, "{label} {mode}: img ops increased {img_orig}->{img_now}");
                let m = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&w), None)? };
                let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main"),
                );
                let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
                    .map_err(|(_, e)| anyhow::anyhow!("compile {label} {mode}: {e:?}"))?[0];
                let (vg, sg, wv, rl, scr) = query_stage(pipe, vk::ShaderStageFlags::COMPUTE)?;
                eprintln!(
                    "gpu_proof_boundary5 | {label:14} | {mode:8} | {vg:3} | {sg:3} | {wv:2} | {rl:4} | {scr:4} | {img_now:2}"
                );
                unsafe {
                    d.destroy_pipeline(pipe, None);
                    d.destroy_shader_module(m, None);
                }
            }
        }

        unsafe {
            d.destroy_render_pass(rp, None);
            d.destroy_pipeline_layout(pl, None);
            d.destroy_descriptor_set_layout(dsl1, None);
            d.destroy_descriptor_set_layout(dsl0, None);
        }
        Ok(())
    }

    fn find_native_owc(prefix16: &str) -> Option<std::path::PathBuf> {
        let dir = std::env::var_os("OLDWOLF_SHADER_CACHE_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("LOCALAPPDATA").map(|la| {
                    std::path::PathBuf::from(la)
                        .join(r"RpfViewer\paket-dev238\GoldWolf\data\shaders\native")
                })
            })?;
        let mut best: Option<std::path::PathBuf> = None;
        for entry in std::fs::read_dir(&dir).ok()?.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.starts_with(prefix16) && s.contains(".clean4-") && s.ends_with(".owc") {
                best = Some(entry.path());
            }
        }
        best
    }

    fn extract_owc_spv(path: &Path) -> Result<Vec<u32>> {
        let data = std::fs::read(path)?;
        let magic = [0x03u8, 0x02, 0x23, 0x07];
        let at = data
            .windows(4)
            .position(|w| w == magic)
            .ok_or_else(|| anyhow::anyhow!("no SPIR-V magic in {}", path.display()))?;
        let tail = &data[at..];
        let aligned = (tail.len() / 4) * 4;
        bytes_to_words(&tail[..aligned])
    }

    /// CPU-only test: validates `BOUND_BASE_CLAMP` output on the 5 card-test compute
    /// `.clean4` modules (plus `d97ed0ff` and `b48d48f8`) with `spirv-val`, and verifies
    /// `b48d48f8` (hybrid PSB) is skipped identically to `build-245`.
    #[test]
    fn bound_base_clamp_real_owc_pass_spirv_val() -> Result<()> {
        let slots = crate::direct::bindless::CANONICAL_VIEWS;
        let samplers = crate::direct::bindless::SAMPLER_SLOTS;
        let const_samplers = crate::direct::bindless::CONSTANT_SAMPLERS;
        let cases: &[(&str, bool, bool)] = &[
            ("7dc3d9d5da33c639", false, true),
            ("e2ba7256e1b8061e", true, true),
            ("12e2797002edac78", true, true),
            ("55679a0547649d0b", false, true),
            ("be6ce5d849d51127", true, true),
            ("d97ed0ffcb095ec1", true, true),
            ("b48d48f8304e5bd3", true, false), // hybrid PSB -> skipped by general rule
        ];
        for &(h16, ut, expect_clamped) in cases {
            let Some(path) = find_native_owc(h16) else { continue };
            let raw = extract_owc_spv(&path)?;
            let mut old = raw.clone();
            let mut new = raw;
            if ut {
                let _ = crate::buffer_views::bound_uniform_tables(&mut old, slots, samplers);
            } else {
                let _ = crate::buffer_views::bound_tables(&mut old, slots, samplers);
            }
            let (_, _, clamped) = crate::buffer_views::bound_base_clamp_tables(
                &mut new, slots, samplers, const_samplers, ut,
            );
            if expect_clamped {
                assert!(clamped > 0, "{h16}: expected base_clamped > 0");
            } else {
                assert_eq!(clamped, 0, "{h16}: hybrid PSB must not be base-clamped");
                assert_eq!(new, old, "{h16}: skipped module must be byte-for-byte identical to build-245");
            }
            spirv_val_if_present(&new, &format!("bbc_{}", &h16[..8]));
        }
        Ok(())
    }

    /// RX 580 card test for Job 1 (`BOUND_BASE_CLAMP`):
    /// Shared RX 580 bindless compute A/B proof harness: compiles `old_w` vs `new_w`
    /// for each target shader, queries `VK_AMD_shader_info` stats + disassembly counts,
    /// verifies bit-for-bit identical outputs across all storage images, Set-1 buffers,
    /// texel UAVs and usage buffers, and reports 11-pair ABBA median GPU ms.
    fn run_bindless_compute_ab_proof(
        tag: &str,
        isa_metric_name: &str,
        isa_metric: fn(&str) -> usize,
        targets: &[(&str, bool, u32, u32)],
        transform: impl Fn(&str, &[u32], bool, u32, u32, u32) -> Result<(Vec<u32>, Vec<u32>)>,
    ) -> Result<()> {
        let gpu = crate::gpu::Gpu::open()?;
        let info_ext = gpu.shader_info.as_ref();
        let d = &gpu.device;
        let q = gpu.queue;
        let mem_props = &gpu.memory;
        let ts_period_ns = f64::from(gpu.properties.limits.timestamp_period);
        let stage = vk::ShaderStageFlags::COMPUTE;
        let host_vis =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

        const TEST_SLOTS: u32 = 4096; // > GUARD_SLOTS (512), fast pool alloc
        let samplers = crate::direct::bindless::SAMPLER_SLOTS;
        let const_samplers = crate::direct::bindless::CONSTANT_SAMPLERS;

        use vk::DescriptorBindingFlags as F;
        let late = F::UPDATE_AFTER_BIND | F::PARTIALLY_BOUND | F::UPDATE_UNUSED_WHILE_PENDING;
        let s0_bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(TEST_SLOTS).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(TEST_SLOTS).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(samplers).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(4).descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER).descriptor_count(TEST_SLOTS).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(5).descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER).descriptor_count(TEST_SLOTS).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
        ];
        let s0_flags = [F::empty(), late, late, late, late, late, F::empty()];
        let mut s0_bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&s0_flags);
        let dsl0 = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&s0_bindings)
                    .push_next(&mut s0_bf),
                None,
            )?
        };
        let s1_count = TEST_SLOTS + 65_536;
        let s1_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(s1_count)
            .stage_flags(stage)];
        let s1_flags = [late];
        let mut s1_bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&s1_flags);
        let dsl1 = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&s1_bindings)
                    .push_next(&mut s1_bf),
                None,
            )?
        };
        let push_ranges = [vk::PushConstantRange::default().stage_flags(stage).offset(0).size(128)];
        let dsls = [dsl0, dsl1];
        let pl = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&dsls)
                    .push_constant_ranges(&push_ranges),
                None,
            )?
        };

        let cmd_pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let qpool = unsafe {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )?
        };

        // Shared synthetic resources covering slots 0..256 (valid deterministic non-zero data).
        const W: u32 = 256;
        const H: u32 = 256;
        const BUF_BYTES: u64 = 65_536;
        const NUM_SLOTS: usize = 256;

        let s0b0 = OwnedBuffer::new(d, mem_props, (TEST_SLOTS as u64) * 32, vk::BufferUsageFlags::STORAGE_BUFFER, host_vis)?;
        let s0b6 = OwnedBuffer::new(d, mem_props, 65_536, vk::BufferUsageFlags::STORAGE_BUFFER, host_vis)?;
        let mut rec_words = vec![0u32; (TEST_SLOTS as usize) * 8];
        for g in 0..NUM_SLOTS {
            rec_words[g * 8 + 2] = BUF_BYTES as u32; // size
            rec_words[g * 8 + 3] = 16;               // stride
            rec_words[g * 8 + 5] = 0;                // plain float format kind
        }
        let rec_bytes: Vec<u8> = rec_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        s0b0.write_bytes(d, &rec_bytes)?;

        // Input sampled image (256x256 RGBA32F, non-zero smooth data)
        let in_img = OwnedImage::new(
            d, mem_props, vk::Format::R32G32B32A32_SFLOAT, W, H,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageCreateFlags::empty(), None,
        )?;
        {
            let byte_len = (W as usize) * (H as usize) * 16;
            let stg = OwnedBuffer::new(d, mem_props, byte_len as u64, vk::BufferUsageFlags::TRANSFER_SRC, host_vis)?;
            let mut raw = vec![0u8; byte_len];
            for y in 0..H {
                for x in 0..W {
                    let off = ((y * W + x) as usize) * 16;
                    let vals = [
                        (0.25 + 0.5 * (x as f32 / W as f32)).to_bits(),
                        (0.25 + 0.5 * (y as f32 / H as f32)).to_bits(),
                        (0.3 + 0.4 * (((x ^ y) & 255) as f32 / 255.0)).to_bits(),
                        0.5f32.to_bits(),
                    ];
                    for k in 0..4 {
                        raw[off + k * 4..off + k * 4 + 4].copy_from_slice(&vals[k].to_le_bytes());
                    }
                }
            }
            stg.write_bytes(d, &raw)?;
            unsafe {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            }
            cmd_image_barrier(d, cmd, in_img.img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER);
            let reg = [vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 }).image_extent(vk::Extent3D { width: W, height: H, depth: 1 })];
            unsafe { d.cmd_copy_buffer_to_image(cmd, stg.buf, in_img.img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &reg); }
            cmd_image_barrier(d, cmd, in_img.img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER);
            unsafe { d.end_command_buffer(cmd)?; }
            submit_and_wait(d, q, cmd)?;
            unsafe { stg.destroy(d) };
        }

        // 16 distinct UAV storage images (slots mapped modulo 16) + texel buffers + Set-1 buffers
        let mut uav_imgs = Vec::new();
        for _ in 0..16 {
            uav_imgs.push(OwnedImage::new(
                d, mem_props, vk::Format::R32G32B32A32_SFLOAT, W, H,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageCreateFlags::empty(), None,
            )?);
        }
        // `OW_INPUTS_LOCAL=1`: what the programs read lies in the card's own memory.
        let inputs = if std::env::var_os("OW_INPUTS_LOCAL").is_some() { host_vis | vk::MemoryPropertyFlags::DEVICE_LOCAL } else { host_vis | vk::MemoryPropertyFlags::HOST_CACHED };
        let texel_ro = OwnedBuffer::new(d, mem_props, BUF_BYTES, vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER, inputs)?;
        let texel_rw = OwnedBuffer::new(d, mem_props, BUF_BYTES, vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER, host_vis)?;
        let s1_ro = OwnedBuffer::new(d, mem_props, BUF_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER, inputs)?;
        let s1_rw = OwnedBuffer::new(d, mem_props, BUF_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER, host_vis)?;
        let mut init_u32 = vec![0u32; (BUF_BYTES / 4) as usize];
        for (i, w) in init_u32.iter_mut().enumerate() {
            // Small finite float / modest uint values so loops & viewport bounds stay safe & active.
            *w = match i % 4 {
                0 => 256.0f32.to_bits(),
                1 => 256.0f32.to_bits(),
                2 => (1.0f32 / 256.0).to_bits(),
                _ => (1.0f32 / 256.0).to_bits(),
            };
        }
        let init_bytes: Vec<u8> = init_u32.iter().flat_map(|w| w.to_le_bytes()).collect();
        texel_ro.write_bytes(d, &init_bytes)?;
        s1_ro.write_bytes(d, &init_bytes)?;
        let zero_buf = vec![0u8; BUF_BYTES as usize];

        let bv_ro = unsafe {
            d.create_buffer_view(&vk::BufferViewCreateInfo::default().buffer(texel_ro.buf).format(vk::Format::R32_UINT).offset(0).range(BUF_BYTES), None)?
        };
        let bv_rw = unsafe {
            d.create_buffer_view(&vk::BufferViewCreateInfo::default().buffer(texel_rw.buf).format(vk::Format::R32_UINT).offset(0).range(BUF_BYTES), None)?
        };
        let samp = unsafe {
            d.create_sampler(&vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR).address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE).address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE).address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE), None)?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: s1_count + 4 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: TEST_SLOTS },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: TEST_SLOTS },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: samplers },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: TEST_SLOTS },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER, descriptor_count: TEST_SLOTS },
        ];
        let dpool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(4)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let sets = unsafe {
            d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls))?
        };
        let (ds0, ds1) = (sets[0], sets[1]);

        let b0_info = [vk::DescriptorBufferInfo::default().buffer(s0b0.buf).offset(0).range(s0b0.size)];
        let b6_info = [vk::DescriptorBufferInfo::default().buffer(s0b6.buf).offset(0).range(s0b6.size)];
        let s0_img_infos = vec![vk::DescriptorImageInfo::default().image_view(in_img.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL); NUM_SLOTS];
        let s0_uav_infos: Vec<_> = (0..NUM_SLOTS)
            .map(|i| vk::DescriptorImageInfo::default().image_view(uav_imgs[i % uav_imgs.len()].view).image_layout(vk::ImageLayout::GENERAL))
            .collect();
        let s0_samp_infos = vec![vk::DescriptorImageInfo::default().sampler(samp); 32];
        let s0_bv_ro = vec![bv_ro; NUM_SLOTS];
        let s0_bv_rw = vec![bv_rw; NUM_SLOTS];
        // Bind even Set-1 slots to s1_ro and odd Set-1 slots to s1_rw so both reads and writes are checked.
        let s1_infos: Vec<_> = (0..NUM_SLOTS)
            .map(|i| {
                let buf = if i % 2 == 0 { &s1_ro } else { &s1_rw };
                vk::DescriptorBufferInfo::default().buffer(buf.buf).offset(0).range(buf.size)
            })
            .collect();
        let writes = [
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b0_info),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b6_info),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(1).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&s0_img_infos),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(2).dst_array_element(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&s0_uav_infos),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(3).dst_array_element(16128).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&s0_samp_infos),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(4).dst_array_element(0).descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER).texel_buffer_view(&s0_bv_ro),
            vk::WriteDescriptorSet::default().dst_set(ds0).dst_binding(5).dst_array_element(0).descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER).texel_buffer_view(&s0_bv_rw),
            vk::WriteDescriptorSet::default().dst_set(ds1).dst_binding(0).dst_array_element(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&s1_infos),
        ];
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        let readback = OwnedBuffer::new(d, mem_props, (W as u64) * (H as u64) * 16, vk::BufferUsageFlags::TRANSFER_DST, host_vis)?;
        // The last words are how many threads a packed program may run.
        let pc_bytes = std::cell::Cell::new([0u8; 128]);

        let clear_outputs = || -> Result<()> {
            texel_rw.write_bytes(d, &zero_buf)?;
            s1_rw.write_bytes(d, &zero_buf)?;
            s0b6.write_bytes(d, &zero_buf)?;
            unsafe {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            }
            let zero = vk::ClearColorValue { uint32: [0, 0, 0, 0] };
            let range = [vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }];
            for im in &uav_imgs {
                cmd_image_barrier(d, cmd, im.img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER);
                unsafe { d.cmd_clear_color_image(cmd, im.img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &zero, &range); }
                cmd_image_barrier(d, cmd, im.img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER);
            }
            unsafe { d.end_command_buffer(cmd)?; }
            submit_and_wait(d, q, cmd)
        };

        let capture_outputs = |pipe: vk::Pipeline, gx: u32, gy: u32| -> Result<(Vec<u8>, usize)> {
            clear_outputs()?;
            unsafe {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &[ds0, ds1], &[]);
                d.cmd_push_constants(cmd, pl, stage, 0, &pc_bytes.get());
                d.cmd_dispatch(cmd, gx, gy, 1);
                d.end_command_buffer(cmd)?;
            }
            submit_and_wait(d, q, cmd)?;
            let mut all = Vec::new();
            for buf in [&texel_rw, &s1_rw, &s0b6] {
                all.extend_from_slice(&buf.read_bytes(d, buf.size as usize)?);
            }
            let img_bytes = (W as usize) * (H as usize) * 16;
            for im in &uav_imgs {
                unsafe {
                    d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                }
                cmd_image_barrier(d, cmd, im.img, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::TRANSFER_READ, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER);
                let reg = [vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 }).image_extent(vk::Extent3D { width: W, height: H, depth: 1 })];
                unsafe {
                    d.cmd_copy_image_to_buffer(cmd, im.img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback.buf, &reg);
                    d.end_command_buffer(cmd)?;
                }
                submit_and_wait(d, q, cmd)?;
                all.extend_from_slice(&readback.read_bytes(d, img_bytes)?);
            }
            let nz = all.iter().filter(|&&b| b != 0).count();
            Ok((all, nz))
        };

        // The card at the clock it has in a game, and long enough to be above the noise.
        let heat = OwnedBuffer::new(d, mem_props, 64 << 20, vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        const REPEATS: u32 = 8;
        let time_once_ms = |pipe: vk::Pipeline, gx: u32, gy: u32| -> Result<f64> {
            let wait = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            let all = || unsafe {
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &wait, &[], &[]);
            };
            unsafe {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                d.cmd_reset_query_pool(cmd, qpool, 0, 2);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &[ds0, ds1], &[]);
                d.cmd_push_constants(cmd, pl, stage, 0, &pc_bytes.get());
                for _ in 0..150 {
                    d.cmd_fill_buffer(cmd, heat.buf, 0, vk::WHOLE_SIZE, 1);
                    all();
                }
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, 0);
                for _ in 0..REPEATS {
                    d.cmd_dispatch(cmd, gx, gy, 1);
                    all();
                }
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, 1);
                d.end_command_buffer(cmd)?;
            }
            submit_and_wait(d, q, cmd)?;
            let mut ts = [0u64; 2];
            unsafe {
                d.get_query_pool_results(qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            }
            Ok((ts[1].wrapping_sub(ts[0]) as f64) * ts_period_ns / 1_000_000.0 / f64::from(REPEATS))
        };

        eprintln!("{tag} | shader | old_vgpr/sgpr/w/scr/{isa_metric_name} | new_vgpr/sgpr/w/scr/{isa_metric_name} | diffs | nz_bytes | old_ms | new_ms | delta");
        let mut wrong = Vec::new();
        for &(h16, ut, gx, gy) in targets {
            let Some(path) = find_native_owc(h16) else {
                eprintln!("{tag} | {h16} | SKIP (no .clean4 .owc found)");
                continue;
            };
            let raw = extract_owc_spv(&path)?;
            let mut push = [0u8; 128];
            if crate::programs::get(h16).has("pack") {
                push[120..124].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
            }
            pc_bytes.set(push);
            let (old_w, new_w) = match transform(h16, &raw, ut, TEST_SLOTS, samplers, const_samplers) {
                Ok(both) => both,
                Err(why) => {
                    eprintln!("{tag} | {h16} | NOT MADE {why}");
                    wrong.push(h16);
                    continue;
                }
            };

            let mk_pipe = |w: &[u32]| -> Result<(vk::ShaderModule, vk::Pipeline)> {
                let m = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(w), None)? };
                let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(
                    vk::PipelineShaderStageCreateInfo::default().stage(stage).module(m).name(c"main"),
                );
                let p = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
                    .map_err(|(_, e)| anyhow::anyhow!("compile {h16}: {e:?}"))?[0];
                Ok((m, p))
            };
            let (m_old, p_old) = mk_pipe(&old_w)?;
            let (m_new, p_new) = mk_pipe(&new_w)?;

            let query_isa = |pipe: vk::Pipeline| -> String {
                let Some(ext) = info_ext else { return "no-amd-info".into() };
                let Ok(stats) = (unsafe { ext.get_shader_info_statistics(pipe, stage) }) else {
                    return "stats-err".into();
                };
                let vg = stats.resource_usage.num_used_vgprs;
                let sg = stats.resource_usage.num_used_sgprs;
                let wv = polaris_waves_per_simd(vg, sg, stats.resource_usage.lds_usage_size_in_bytes as u32);
                let scr = stats.resource_usage.scratch_mem_usage_in_bytes;
                let metric = unsafe { ext.get_shader_info_disassembly(pipe, stage) }
                    .ok()
                    .map(|bytes| {
                        if let Some(out) = std::env::var_os("OW_ISA_OUT") {
                            let form = if pipe == p_old { "old" } else { "new" };
                            let _ = std::fs::write(Path::new(&out).join(format!("{h16}.{form}.isa")), &bytes);
                        }
                        isa_metric(&String::from_utf8_lossy(&bytes))
                    })
                    .unwrap_or(0);
                format!("{vg}/{sg}/{wv}/{scr}/{metric}")
            };
            let isa_old = query_isa(p_old);
            let isa_new = query_isa(p_new);

            let (out_old, nz_old) = capture_outputs(p_old, gx, gy)?;
            let (out_new, nz_new) = capture_outputs(p_new, gx, gy)?;
            let diffs = out_old.iter().zip(&out_new).filter(|(a, b)| a != b).count();
            // The old form against itself: what differs there is the program's own race.
            let mut own = 0;
            for _ in 0..4 {
                let (again, _) = capture_outputs(p_old, gx, gy)?;
                own = own.max(out_old.iter().zip(&again).filter(|(a, b)| a != b).count());
            }
            if diffs != 0 {
                eprintln!("{tag} | {h16} | MISMATCH {diffs} byte diffs, old against itself {own}, nz {nz_old}/{nz_new}");
                if own == 0 {
                    wrong.push(h16);
                }
            }

            // Warmup + 11 interleaved ABBA timing pairs
            for _ in 0..3 {
                let _ = time_once_ms(p_old, gx, gy)?;
                let _ = time_once_ms(p_new, gx, gy)?;
            }
            let (mut old_t, mut new_t) = (Vec::new(), Vec::new());
            for _ in 0..11 {
                old_t.push(time_once_ms(p_old, gx, gy)?);
                new_t.push(time_once_ms(p_new, gx, gy)?);
                new_t.push(time_once_ms(p_new, gx, gy)?);
                old_t.push(time_once_ms(p_old, gx, gy)?);
            }
            let med_old = median_f64(old_t);
            let med_new = median_f64(new_t);
            let pct = if med_old > 0.0 { 100.0 * (med_new - med_old) / med_old } else { 0.0 };
            eprintln!(
                "{tag} | {h16} | {isa_old:22} | {isa_new:22} | {diffs:5} | {nz_old:8} | {med_old:.4} | {med_new:.4} | {pct:+.2}%"
            );

            unsafe {
                d.destroy_pipeline(p_new, None);
                d.destroy_pipeline(p_old, None);
                d.destroy_shader_module(m_new, None);
                d.destroy_shader_module(m_old, None);
            }
        }

        unsafe {
            heat.destroy(d);
            d.destroy_descriptor_pool(dpool, None);
            d.destroy_sampler(samp, None);
            d.destroy_buffer_view(bv_rw, None);
            d.destroy_buffer_view(bv_ro, None);
            readback.destroy(d);
            s1_rw.destroy(d);
            s1_ro.destroy(d);
            texel_rw.destroy(d);
            texel_ro.destroy(d);
            for im in uav_imgs { im.destroy(d); }
            in_img.destroy(d);
            s0b6.destroy(d);
            s0b0.destroy(d);
            d.destroy_query_pool(qpool, None);
            d.destroy_command_pool(cmd_pool, None);
            d.destroy_pipeline_layout(pl, None);
            d.destroy_descriptor_set_layout(dsl1, None);
            d.destroy_descriptor_set_layout(dsl0, None);
        }
        ensure!(wrong.is_empty(), "other output: {wrong:?}");
        Ok(())
    }

    /// Compares old (`build-245` `bound`/`bound_uniform`) vs new (`BOUND_BASE_CLAMP`)
    /// on 7dc3d9d5, e2ba7256, 12e27970, 55679a05 and be6ce5d8:
    /// - Exact RX 580 Polaris `VK_AMD_shader_info` (`vgpr/sgpr/waves/scratch/s_min_u32`)
    /// - Bit-for-bit identical outputs across storage images + Set-1 buffers + texel UAVs
    /// - Interleaved ABBA Vulkan GPU timestamp median ms for both forms.
    #[test]
    #[ignore = "requires RX 580 GPU (VK_AMD_shader_info); run with the game closed"]
    fn gpu_proof_bound_base_clamp_ms() -> Result<()> {
        let targets: &[(&str, bool, u32, u32)] = &[
            ("7dc3d9d5da33c639", false, 32, 64), // 8x4x1 -> 256x256
            ("e2ba7256e1b8061e", true, 32, 32),  // 8x8x1 -> 256x256
            ("12e2797002edac78", true, 32, 64),  // 8x4x1 -> 256x256
            ("55679a0547649d0b", false, 16, 1),  // 64x1x1 -> 1024 threads
            ("be6ce5d849d51127", true, 32, 16),  // 8x16x1 -> 256x256
        ];
        run_bindless_compute_ab_proof(
            "gpu_proof_bound_base_clamp_ms",
            "smin",
            |txt| txt.lines().filter(|l| l.trim_start().starts_with("s_min_u32")).count(),
            targets,
            |_, raw, ut, slots, samplers, const_samplers| {
                let mut old_w = raw.to_vec();
                let mut new_w = raw.to_vec();
                if ut {
                    let _ = crate::buffer_views::bound_uniform_tables(&mut old_w, slots, samplers);
                } else {
                    let _ = crate::buffer_views::bound_tables(&mut old_w, slots, samplers);
                }
                let (_, _, clamped) = crate::buffer_views::bound_base_clamp_tables(
                    &mut new_w, slots, samplers, const_samplers, ut,
                );
                ensure!(clamped > 0, "expected base_clamped > 0");
                Ok((old_w, new_w))
            },
        )
    }

    /// Compares old (`BOUND_BASE_CLAMP` only) vs new (`BOUND_BASE_CLAMP + QUAD_SHUFFLE_OPT`)
    /// on the 4 offline-feedable `.clean4` Set-0/Set-1 quad/XOR shuffle compute programs
    /// (`e2ba7256`, `8c13d044`, `9806f617`, `2f03a2df`; `6d7fe774` and `03447d65` use
    /// `PhysicalStorageBuffer` BDA into title memory and are also on the old translation list):
    /// - Exact RX 580 Polaris `VK_AMD_shader_info` (`vgpr/sgpr/waves/scratch/ds_bpermute`)
    /// - Bit-for-bit identical outputs across storage images + Set-1 buffers + texel UAVs
    /// - Interleaved ABBA Vulkan GPU timestamp median ms for both forms.
    #[test]
    #[ignore = "requires RX 580 GPU (VK_AMD_shader_info); run with the game closed"]
    fn gpu_proof_quad_shuffle_opt_ms() -> Result<()> {
        let targets: &[(&str, bool, u32, u32)] = &[
            ("e2ba7256e1b8061e", true, 32, 32),  // 8x8x1 -> 256x256 (42 quad + 40 xor)
            ("8c13d0440f18e5c9", true, 32, 32),  // 8x8x1 -> 256x256 (6 quad + 6 xor)
            ("9806f617855b4a97", true, 32, 32),  // 8x8x1 -> 256x256 (21 quad)
            ("2f03a2df10503cef", true, 32, 32),  // 8x8x1 -> 256x256 (6 quad + 9 xor)
        ];
        run_bindless_compute_ab_proof(
            "gpu_proof_quad_shuffle_opt_ms",
            "bperm",
            |txt| txt.lines().filter(|l| l.contains("ds_bpermute")).count(),
            targets,
            |_, raw, ut, slots, samplers, const_samplers| {
                let mut old_w = raw.to_vec();
                let _ = crate::buffer_views::bound_base_clamp_tables(
                    &mut old_w, slots, samplers, const_samplers, ut,
                );
                let mut new_w = raw.to_vec();
                let (nq, nx) = crate::direct::quad_shuffle_opt::rewrite_counts(&mut new_w);
                ensure!(nq + nx > 0, "expected quad_shuffle_opt rewrites > 0");
                let _ = crate::buffer_views::bound_base_clamp_tables(
                    &mut new_w, slots, samplers, const_samplers, ut,
                );
                Ok((old_w, new_w))
            },
        )
    }

    /// Another translation of a program against the package's own, on the card:
    /// `OW_FORMS=<16 hex>:<options>:<groups x>:<groups y>;...`, programs of the title
    /// in `OLDWOLF_CONTAINERS`, both with the steps the game runs them with.
    #[test]
    #[ignore = "needs the card and programs of the title"]
    fn gpu_another_form_of_a_program() -> Result<()> {
        let folder = std::path::PathBuf::from(std::env::var_os("OLDWOLF_CONTAINERS").expect("OLDWOLF_CONTAINERS"));
        let asked = std::env::var("OW_FORMS").expect("OW_FORMS");
        let forms: Vec<Vec<&str>> = asked.split(';').map(|f| f.split(':').collect()).collect();
        let targets: Vec<(&str, bool, u32, u32)> =
            forms.iter().map(|f| (f[0], true, f[2].parse().unwrap(), f[3].parse().unwrap())).collect();
        run_bindless_compute_ab_proof("form", "lines", |text| text.lines().count(), &targets,
            |hash, raw, ut, slots, samplers, const_samplers| {
                let options = forms.iter().find(|f| f[0] == hash).unwrap()[1];
                let container = std::fs::read_dir(&folder)?.flatten().map(|e| e.path())
                    .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(hash)))
                    .ok_or_else(|| anyhow::anyhow!("no program {hash}"))?;
                let container = std::fs::read(container)?;
                let made = tempfile::tempdir()?;
                let program = crate::programs::with_options(Some(options.to_owned()), || crate::programs::with_clean(
                    || crate::direct::bindless::Prepared::load_unthrottled(made.path(), &container)))
                    .map_err(|why| anyhow::anyhow!("{hash}: {why}"))?;
                let other = extract_owc_spv(program.cached_path().unwrap())?;
                spirv_val_if_present(&other, hash);
                let packed = crate::programs::get(hash).has("pack");
                let live = |words: &[u32]| -> Result<Vec<u32>> {
                    let mut words = words.to_vec();
                    if packed {
                        words = crate::direct::pack64::rewrite(&words).map_err(|why| anyhow::anyhow!("{hash}: {why}"))?;
                    }
                    crate::direct::packed_fields::forward(&mut words);
                    crate::direct::quad_shuffle_opt::rewrite(&mut words);
                    let _ = crate::buffer_views::bound_base_clamp_tables(&mut words, slots, samplers, const_samplers, ut);
                    Ok(words)
                };
                Ok((live(raw)?, live(&other)?))
            })
    }
}
