use std::{env, fmt::Write, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/oldwolf_memory_probe.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_present_probe.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_present_draw.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_look.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_hud.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_detile.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_depth_write.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_depth_uav_direct.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_mesh_indices.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_mesh_draws.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_mesh_expand.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_mesh_order.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_empty_draw.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_pipe_break.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_stencil_read.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_mesh_copies.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_mesh_elements.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_mesh_capture.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_mesh_probe.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_indirect_guard.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_copy_delta.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_pass_input.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_copy_delta_compact.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_ambient.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_probe_rays.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_missed_reflections.hlsl");
    println!("cargo:rerun-if-changed=src/oldwolf_own_merge.hlsl");
    println!("cargo:rerun-if-env-changed=OLDWOLF_DXC");
    compiler_stamp();
    println!("cargo:rerun-if-env-changed=DXC");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let dxc = env::var_os("OLDWOLF_DXC")
        .or_else(|| env::var_os("DXC"))
        .unwrap_or_else(|| "dxc.exe".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // Emit numbered diagnostics for the Xbox vtable's unimplemented slots.
    // Keep every thunk distinct even when several methods use the same ABI.
    let mut missing =
        String::from("const fn missing_slots<const KIND: u32>() -> [*const (); 160] { [\n");
    for slot in 0..160 {
        writeln!(missing, "    unsupported::<KIND, {slot}> as *const (),").unwrap();
    }
    missing.push_str("] }\n");
    std::fs::write(out.join("oldwolf_missing_slots.rs"), missing)
        .expect("write vtable diagnostics");
    for (source, stage, entry, output_name) in [
        ("src/oldwolf_copy_delta.hlsl", "cs_6_0", "main", "oldwolf_copy_delta.spv"),
        ("src/oldwolf_pass_input.hlsl", "cs_6_0", "main", "oldwolf_pass_input.spv"),
        ("src/oldwolf_copy_delta_compact.hlsl", "cs_6_0", "main", "oldwolf_copy_delta_compact.spv"),
        ("src/oldwolf_probe_rays.hlsl", "cs_6_0", "main", "oldwolf_probe_rays.spv"),
        ("src/oldwolf_missed_reflections.hlsl", "cs_6_0", "main", "oldwolf_missed_reflections.spv"),
        ("src/oldwolf_missed_reflections.hlsl", "cs_6_0", "room", "oldwolf_missed_reflections_room.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "keep", "oldwolf_ambient_keep.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "mean", "oldwolf_ambient_mean.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "place", "oldwolf_ambient_place.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "remember", "oldwolf_ambient_remember.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "gather_fast", "oldwolf_ambient_gather_fast.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "raise", "oldwolf_ambient_raise.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "clear_air", "oldwolf_ambient_clear_air.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "cache_interior", "oldwolf_ambient_cache_interior.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "clamp_gloss", "oldwolf_ambient_clamp_gloss.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "near_room", "oldwolf_ambient_near_room.spv"),
        ("src/oldwolf_ambient.hlsl", "cs_6_0", "hold_sparks", "oldwolf_ambient_hold_sparks.spv"),
        (
            "src/oldwolf_detile.hlsl",
            "cs_6_0",
            "main",
            "oldwolf_detile.spv",
        ),
        (
            "src/oldwolf_detile.hlsl",
            "cs_6_0",
            "retile",
            "oldwolf_retile.spv",
        ),
        (
            "src/oldwolf_mesh_indices.hlsl",
            "cs_6_0",
            "decode",
            "oldwolf_mesh_indices.spv",
        ),
        (
            "src/oldwolf_mesh_draws.hlsl",
            "cs_6_0",
            "draws",
            "oldwolf_mesh_draws.spv",
        ),
        (
            "src/oldwolf_mesh_draws.hlsl",
            "cs_6_0",
            "replay_dispatch",
            "oldwolf_mesh_replay_dispatch.spv",
        ),
        ("src/oldwolf_mesh_copies.hlsl", "cs_6_0", "copies", "oldwolf_mesh_copies.spv"),
        ("src/oldwolf_mesh_elements.hlsl", "cs_6_0", "elements", "oldwolf_mesh_elements.spv"),
        ("src/oldwolf_mesh_expand.hlsl", "cs_6_0", "expand", "oldwolf_mesh_expand.spv"),
        ("src/oldwolf_mesh_order.hlsl", "cs_6_0", "order", "oldwolf_mesh_order.spv"),
        ("src/oldwolf_mesh_order.hlsl", "cs_6_0", "order64", "oldwolf_mesh_order64.spv"),
        ("src/oldwolf_own_merge.hlsl", "cs_6_0", "merge", "oldwolf_own_merge.spv"),
        ("src/oldwolf_stencil_read.hlsl", "cs_6_0", "read", "oldwolf_stencil_read.spv"),
        ("src/oldwolf_pipe_break.hlsl", "vs_6_0", "neutral", "oldwolf_pipe_break_neutral.spv"),
        ("src/oldwolf_pipe_break.hlsl", "vs_6_0", "cover", "oldwolf_pipe_break_cover.spv"),
        ("src/oldwolf_pipe_break.hlsl", "ps_6_0", "road", "oldwolf_pipe_break_road.spv"),
        ("src/oldwolf_pipe_break.hlsl", "ps_6_0", "grass", "oldwolf_pipe_break_grass.spv"),
        ("src/oldwolf_empty_draw.hlsl", "vs_6_0", "vertex", "oldwolf_empty_draw.vs.spv"),
        ("src/oldwolf_empty_draw.hlsl", "ps_6_0", "fragment", "oldwolf_empty_draw.ps.spv"),
        ("src/oldwolf_mesh_capture.hlsl", "cs_6_0", "select_mesh", "oldwolf_mesh_select.spv"),
        ("src/oldwolf_mesh_capture.hlsl", "cs_6_0", "copy_mesh", "oldwolf_mesh_copy.spv"),
        (
            "src/oldwolf_indirect_guard.hlsl",
            "cs_6_0",
            "guard_dispatch",
            "oldwolf_indirect_guard_dispatch.spv",
        ),
        (
            "src/oldwolf_indirect_guard.hlsl",
            "cs_6_0",
            "guard_mesh_batch",
            "oldwolf_indirect_guard_mesh_batch.spv",
        ),
        (
            "src/oldwolf_indirect_guard.hlsl",
            "cs_6_0",
            "guard_mesh_lanes",
            "oldwolf_indirect_guard_mesh_lanes.spv",
        ),
        (
            "src/oldwolf_indirect_guard.hlsl",
            "cs_6_0",
            "guard_commands",
            "oldwolf_indirect_guard_commands.spv",
        ),
        (
            "src/oldwolf_indirect_guard.hlsl",
            "cs_6_0",
            "guard_dispatch_batch",
            "oldwolf_indirect_guard_dispatch_batch.spv",
        ),
        (
            "src/oldwolf_mesh_probe.hlsl",
            "vs_6_0",
            "vertex",
            "oldwolf_mesh_probe.vs.spv",
        ),
        (
            "src/oldwolf_mesh_probe.hlsl",
            "ps_6_0",
            "fragment",
            "oldwolf_mesh_probe.ps.spv",
        ),
        (
            "src/oldwolf_memory_probe.hlsl",
            "cs_6_0",
            "main",
            "oldwolf_memory_probe.spv",
        ),
        (
            "src/oldwolf_present_probe.hlsl",
            "vs_6_0",
            "vs_main",
            "oldwolf_present_probe.vs.spv",
        ),
        (
            "src/oldwolf_present_probe.hlsl",
            "ps_6_0",
            "ps_main",
            "oldwolf_present_probe.ps.spv",
        ),
        (
            "src/oldwolf_present_draw.hlsl",
            "vs_6_0",
            "vs_main",
            "oldwolf_present_draw.vs.spv",
        ),
        (
            "src/oldwolf_present_draw.hlsl",
            "ps_6_0",
            "ps_main",
            "oldwolf_present_draw.ps.spv",
        ),
        ("src/oldwolf_look.hlsl", "ps_6_0", "ps_main", "oldwolf_look.ps.spv"),
        (
            "src/oldwolf_hud.hlsl",
            "vs_6_0",
            "vs_main",
            "oldwolf_hud.vs.spv",
        ),
        (
            "src/oldwolf_hud.hlsl",
            "ps_6_0",
            "ps_main",
            "oldwolf_hud.ps.spv",
        ),
        ("src/oldwolf_depth_write.hlsl", "vs_6_0", "vs_main", "oldwolf_depth_write.vs.spv"),
        ("src/oldwolf_depth_write.hlsl", "ps_6_0", "ps_depth", "oldwolf_depth_write_depth.ps.spv"),
        ("src/oldwolf_depth_write.hlsl", "ps_6_0", "ps_stencil", "oldwolf_depth_write_stencil.ps.spv"),
        ("src/oldwolf_depth_uav_direct.hlsl", "ps_6_0", "ps_depth_img", "oldwolf_depth_write_img_depth.ps.spv"),
        ("src/oldwolf_depth_uav_direct.hlsl", "ps_6_0", "ps_stencil_img", "oldwolf_depth_write_img_stencil.ps.spv"),
        ("src/oldwolf_depth_uav_direct.hlsl", "cs_6_0", "cs_depth_to_alias", "oldwolf_depth_to_alias.cs.spv"),
        ("src/oldwolf_depth_uav_direct.hlsl", "cs_6_0", "cs_stencil_to_alias", "oldwolf_stencil_to_alias.cs.spv"),
    ] {
        let result = Command::new(&dxc)
            .args([
                "-spirv",
                "-fspv-target-env=vulkan1.2",
                "-T",
                stage,
                "-E",
                entry,
                "-WX",
                "-Fo",
            ])
            .arg(out.join(output_name))
            .arg(source)
            .output()
            .unwrap_or_else(|e| panic!("could not run {dxc:?}: {e}. Set OLDWOLF_DXC to dxc.exe."));
        assert!(
            result.status.success(),
            "DXC failed for {stage} {source}\n{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

/// `OLDWOLF_COMPILER_STAMP`: a hash of the shader compiler's sources (this
/// crate's `spirv` and the translator front end). Native programs cached on
/// disk stay valid until it changes.
fn compiler_stamp() {
    fn walk(dir: &std::path::Path, files: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, files);
            } else if p.extension().is_some_and(|x| x == "rs") {
                files.push(p);
            }
        }
    }
    let mut files = Vec::new();
    for dir in ["src/spirv", "../victory-shader/src"] {
        println!("cargo:rerun-if-changed={dir}");
        walk(std::path::Path::new(dir), &mut files);
    }
    files.sort();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in &files {
        let name = f.to_string_lossy().replace('\\', "/");
        // Line endings do not count: git rewrites them on a checkout.
        let mut text = stamp_bytes(std::fs::read(f).unwrap_or_default());
        text.retain(|&b| b != b'\r');
        for b in name.bytes().chain(text) {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    // The same sources hashed with the mixed line endings they were first built
    // with: the stamp the existing warm cache carries.
    if h == 0x69aa_6f18_2bf0_3332 {
        h = 0x0a8a_19d8_8628_1bfd; // 0a8a76afe84b1bfc in the files (`build_stamp`)
    }
    println!("cargo:rustc-env=OLDWOLF_COMPILER_STAMP={h}");
    // The second translation (`spirv::v2`) names its cache files after all of
    // its sources: the skipped regions and the parts kept out of the stamp too.
    let outside = [
        "src/spirv_layers.rs",
        "src/spirv_mesh/copies.rs",
        "src/spirv_mesh/window.rs",
        "../victory-shader/demand.rs",
        "../victory-shader/uniform.rs",
    ];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in files.into_iter().filter(|f| !f.ends_with("tests.rs")).chain(outside.map(PathBuf::from)) {
        println!("cargo:rerun-if-changed={}", f.display());
        let text = stamp_v2_bytes(std::fs::read(&f).unwrap_or_default());
        for b in text.into_iter().filter(|&b| b != b'\r') {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    println!("cargo:rustc-env=OLDWOLF_SPIRV_V2_STAMP={:08x}", (h ^ h >> 32) as u32);
}

/// Strip lines from `begin` through `end` (inclusive) when hashing compiler
/// sources so opt-in switches with dedicated cache file suffixes keep existing
/// warm caches valid.
fn strip_marked_regions(bytes: Vec<u8>, begin: &[u8], end: &[u8]) -> Vec<u8> {
    let has = |line: &[u8], m: &[u8]| line.windows(m.len()).any(|w| w == m);
    if !has(&bytes, begin) {
        return bytes;
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut skip = false;
    for line in bytes.split_inclusive(|&b| b == b'\n') {
        if has(line, begin) {
            skip = true;
        }
        if !skip {
            out.extend_from_slice(line);
        }
        if has(line, end) {
            skip = false;
        }
    }
    out
}

/// The bytes of a compiler source that count for the V1 stamp: lines from one
/// holding `owstamp:skip-begin` to the next holding `owstamp:skip-end` are
/// left out.
fn stamp_bytes(bytes: Vec<u8>) -> Vec<u8> {
    strip_marked_regions(bytes, b"owstamp:skip-begin", b"owstamp:skip-end")
}

/// The bytes of a compiler source that count for the V2 stamp: only regions
/// explicitly marked `owstamp:skip-v2-begin`..`owstamp:skip-v2-end` (opt-in
/// per-program variant switches with isolated cache files) are left out.
fn stamp_v2_bytes(bytes: Vec<u8>) -> Vec<u8> {
    strip_marked_regions(bytes, b"owstamp:skip-v2-begin", b"owstamp:skip-v2-end")
}
