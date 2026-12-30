//! One-use shader variant. Keep the original loads, predicates and atomic.
//! Count what executed, including the bin and the table word seen by the lane.
//! A private device buffer address goes only into this temporary pipeline.

use super::{FOG, GI};
use crate::direct::bindless::{self, NativeCompute, OwnedPipeline};
use crate::memory::{Buffer, Placement};
use anyhow::{Context, Result, ensure};
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

mod walk;

const BINS: usize = 1 << 14;
const HEADER: usize = 8;
pub(super) const WORDS: usize = HEADER + BINS * 2;

// IDs are specific to these cached modules. Never match just by shader name
// or word count. Updating a translation requires rechecking all four sites.
struct Sites {
    block_ptr: u32,
    zero: u32,
    one: u32,
    triangle: u32,
    reject: u32,
    table_pass: u32,
    atomic: u32,
}

fn sites(name: &str, words: &[u32]) -> Option<Sites> {
    let bytes: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let digest = blake3::hash(&bytes).to_hex();
    let (block_ptr, zero) = match name {
        FOG => (385, 403),
        GI => (945, 965),
        _ => return None,
    };
    let (one, triangle, reject, table_pass, atomic) = match (name, &digest[..24]) {
        (FOG, "a699d5000873abfe4994209a") => (586, 2185, 9308, 9323, 9346),
        (GI, "499247f8de57413c926b968e" | "7e3eca24e708c6bfadcdb0b6") => {
            (1180, 3236, 19656, 19671, 19694)
        }
        (FOG, "347cefaab927b88036bbdb9b") => (601, 2409, 10285, 10327, 10366),
        (GI, "a8d66ded992df923730691ff") => (1176, 3515, 21693, 21735, 21774),
        _ => return None,
    };
    Some(Sites {
        block_ptr,
        zero,
        one,
        triangle,
        reject,
        table_pass,
        atomic,
    })
}

struct Writer {
    out: Vec<u32>,
    next: u32,
    address: u32,
    index: u32,
    sites: Sites,
}

impl Writer {
    fn value(&mut self, opcode: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.next;
        self.next += 1;
        self.out
            .extend([((args.len() as u32 + 3) << 16) | opcode, ty, id]);
        self.out.extend_from_slice(args);
        id
    }

    fn conditional(&mut self, predicate: u32) -> u32 {
        self.value(169, 1, &[predicate, self.sites.one, self.sites.zero]) // OpSelect
    }

    fn write(&mut self, slot: u32, bin: Option<u32>, value: u32) {
        let base = self.value(120, self.sites.block_ptr, &[self.address]); // OpConvertUToPtr
        let mut offset = self.index + slot;
        if let Some(bin) = bin {
            offset = self.value(128, 1, &[offset, bin]); // OpIAdd, bin masked to 14 bits
        }
        let ptr = self.value(
            65,
            self.sites.block_ptr + 1,
            &[base, self.sites.zero, offset],
        );
        // Relaxed, device scope. Exchange the observed table word, add all counts.
        let opcode = if slot == 7 { 229 } else { 234 };
        self.value(opcode, 1, &[ptr, self.sites.one, self.sites.zero, value]);
    }
}

// These V4 views at set 1 binding 0 index in dwords, even for a vector.
// Merely increasing ArrayStride would scale every index by 2 or 4. Read
// consecutive words through the existing scalar view at the same binding.
struct Views {
    pair: u32,
    quad: u32,
    scalar: u32,
    count: usize,
}

impl Sites {
    fn views(&self) -> Option<Views> {
        match self.atomic {
            9346 => Some(Views {
                pair: 641,
                quad: 596,
                scalar: 670,
                count: 5,
            }),
            19694 => Some(Views {
                pair: 1190,
                quad: 1455,
                scalar: 1203,
                count: 11,
            }),
            _ => None,
        }
    }
}

pub(super) fn node_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::ray_light::wanted() || std::env::var_os("OLDWOLF_RAY_NODE").is_some_and(|s| s == "1"))
}

pub(super) fn node_repair(name: &str, original: &[u32], scalar: &[u32]) -> Option<Vec<u32>> {
    walk::direct(scalar, &sites(name, original)?)
}

pub(super) fn scalar_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::ray_light::wanted() || std::env::var_os("OLDWOLF_RAY_SCALAR").is_some_and(|s| s == "1"))
}

pub(super) fn scalarize(name: &str, words: &[u32]) -> Option<Vec<u32>> {
    let sites = sites(name, words)?;
    let views = sites.views()?;
    let mut w = Writer {
        out: words[..5].to_vec(),
        next: words[3],
        address: 0,
        index: 0,
        sites,
    };
    let mut rest = &words[5..];
    let (mut fixed, mut reads) = (0, 0);
    while !rest.is_empty() {
        let (op, tail) = rest.split_at_checked((rest[0] >> 16) as usize)?;
        rest = tail;
        match *op.first()? as u16 {
            // Keep the unused declarations legal. Both view variables are four
            // IDs after their runtime array in the fingerprinted modules.
            71 if op.len() == 4
                && op[2..] == [6, 4]
                && [views.pair, views.quad].contains(&(op[1] + 4)) =>
            {
                w.out.extend_from_slice(&op[..3]);
                w.out.push(if op[1] + 4 == views.pair { 8 } else { 16 });
                fixed += 1;
            }
            65 if op.len() == 7 && [views.pair, views.quad].contains(&op[3]) => {
                let (load, tail) = rest.split_at_checked(4)?;
                let width = if op[3] == views.pair { 2 } else { 4 };
                if load[0] != (4 << 16 | 61) || load[3] != op[2] || op[5] != w.sites.zero {
                    return None;
                }
                let mut values = Vec::new();
                let mut index = op[6];
                for lane in 0..width {
                    if lane != 0 {
                        index = w.value(128, 1, &[index, w.sites.one]);
                    }
                    let ptr = w.value(65, views.scalar + 1, &[views.scalar, op[4], op[5], index]);
                    values.push(w.value(61, 1, &[ptr]));
                }
                // Reuse the original vector result ID so every consumer stays intact.
                w.out.extend([((width + 3) << 16) | 80, load[1], load[2]]);
                w.out.extend(values);
                rest = tail;
                reads += 1;
            }
            _ => w.out.extend_from_slice(op),
        }
    }
    w.out[3] = w.next;
    (fixed == 2 && reads == views.count).then_some(w.out)
}

fn instrument(name: &str, words: &[u32], address: u64, fix: bool, trace: bool) -> Option<Vec<u32>> {
    let sites = sites(name, words)?;
    let repaired = if fix && sites.views().is_some() {
        Some(scalarize(name, words)?)
    } else {
        None
    };
    let words = repaired.as_deref().unwrap_or(words);
    let mut w = Writer {
        out: words[..5].to_vec(),
        next: words[3],
        address: 0,
        index: 0,
        sites,
    };
    let mut rest = &words[5..];
    let mut seen = 0;
    let mut walk = if trace {
        Some(walk::Trace::new(&w.sites)?)
    } else {
        None
    };
    while !rest.is_empty() {
        let (op, tail) = rest.split_at_checked((rest[0] >> 16) as usize)?;
        rest = tail;
        let code = *op.first()? as u16;
        if code == 54 && w.address == 0 {
            // before the first OpFunction
            w.address = w.value(43, 4, &[address as u32, (address >> 32) as u32]);
            w.index = w.next;
            for value in [0, 1, 2, 3, 4, 5, HEADER, HEADER + BINS] {
                w.value(43, 1, &[value as u32]);
            }
            if let Some(t) = &mut walk {
                t.constants(&mut w);
            }
        }
        w.out.extend_from_slice(op);
        if let Some(t) = &mut walk {
            t.after(&mut w, op)?;
        }
        match (code, op.get(2).copied()) {
            (167, Some(id)) if id == w.sites.triangle => {
                // triangle intersection before title acceptance
                let hit = w.conditional(id);
                w.write(0, None, w.sites.one);
                w.write(1, None, hit);
                seen |= 1;
            }
            (166, Some(id)) if id == w.sites.reject => {
                // hit == 0 || geom == 1023
                let miss = w.conditional(op[3]);
                let sentinel = w.conditional(op[4]);
                w.write(2, None, w.sites.one);
                w.write(3, None, miss);
                w.write(4, None, sentinel);
                seen |= 2;
            }
            (172, Some(id)) if id == w.sites.table_pass => {
                // 0xffc00000 > w0
                let bin = w.sites.reject + 1;
                w.write(6, Some(bin), w.sites.one);
                w.write(7, Some(bin), op[4]);
                seen |= 4;
            }
            (234, Some(id)) if id == w.sites.atomic => {
                w.write(5, None, w.sites.one);
                seen |= 8;
            }
            _ => {}
        }
    }
    w.out[3] = w.next;
    (seen == 15 && walk.is_none_or(|t| t.complete())).then_some(w.out)
}

pub(super) struct Stages {
    pub(super) pipeline: vk::Pipeline,
    _owner: OwnedPipeline,
    data: Buffer,
    pub(super) words: usize,
}

impl Stages {
    pub(super) fn new(
        owner: &crate::direct::Device,
        program: &NativeCompute,
        layout: vk::PipelineLayout,
        trace: bool,
    ) -> Result<Self> {
        let words = program.spirv_words(false).map_err(anyhow::Error::msg)?;
        let trace = trace && sites(&program.name, &words).is_some_and(|s| s.views().is_some());
        let len = WORDS + if trace { walk::WORDS } else { 0 };
        let data = Buffer::new(&owner.gpu, len as u64 * 4, Placement::Local)?;
        ensure!(
            data.address != 0 && data.address % 4 == 0,
            "stage buffer address"
        );
        let code = instrument(
            &program.name,
            &words,
            data.address,
            scalar_enabled() || node_enabled(),
            trace,
        )
        .context("unknown ray module")?;
        let code = if node_enabled()
            && sites(&program.name, &words).is_some_and(|s| s.views().is_some())
        {
            node_repair(&program.name, &words, &code).context("unknown node layout")?
        } else {
            code
        };
        let (pipeline, _) = bindless::create_compute_vk(
            &owner.gpu,
            layout,
            vk::PipelineCache::null(),
            code,
            bindless::compute_pipeline_flags(),
        )
        .map_err(|(_, e)| anyhow::Error::msg(e))?;
        Ok(Self {
            pipeline,
            _owner: OwnedPipeline::new(owner.gpu.clone(), pipeline),
            data,
            words: len,
        })
    }

    pub(super) unsafe fn clear(&self, d: &ash::Device, cmd: vk::CommandBuffer) {
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_TRANSFER)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(S::COMPUTE_SHADER)
            .dst_access_mask(A::SHADER_READ | A::SHADER_WRITE)];
        unsafe {
            d.cmd_fill_buffer(cmd, self.data.handle, 0, self.words as u64 * 4, 0);
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&barriers),
            );
        }
    }

    pub(super) unsafe fn copy(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        host: vk::Buffer,
        offset: u64,
    ) {
        let copy = vk::BufferCopy {
            src_offset: 0,
            dst_offset: offset,
            size: self.words as u64 * 4,
        };
        unsafe { d.cmd_copy_buffer(cmd, self.data.handle, host, &[copy]) }
    }
}

pub(super) fn log(
    label: &str,
    words: &[u32],
    table: Option<&[u32]>,
    counts: Option<&[u32]>,
    scenes: &[(u32, u64, &[u32])],
) {
    if words.len() > WORDS {
        walk::log(label, &words[WORDS..], scenes);
    }
    let (bins, values) = words[HEADER..WORDS].split_at(BINS);
    let mut samples = Vec::new();
    let (mut candidates, mut passed, mut outside, mut mismatches) = (0u64, 0u64, 0u64, 0);
    for (i, &n) in bins.iter().enumerate().filter(|(_, n)| **n != 0) {
        let value = values[i];
        candidates += u64::from(n);
        if value < 0xffc0_0000 {
            passed += u64::from(n);
        }
        if i >= super::BINS {
            outside += u64::from(n);
        }
        let copied = table.and_then(|t| t.get(i * super::ROW)).copied();
        if copied.is_some_and(|w| w != value) {
            mismatches += 1;
        }
        if samples.len() < 10 {
            samples.push((i, n, value, copied));
        }
    }
    let total = counts.map(|c| c.iter().map(|&n| u64::from(n)).sum::<u64>());
    eprintln!(
        "{label} stages triangles={} intersections={} gate={} miss={} geom1023={} candidates={candidates} bin0={} outside8192={outside} threshold_pass={passed} atomic={} counts_sum={total:?} table_differences={mismatches} samples_bin_n_shader_copied={samples:?}",
        words[0], words[1], words[2], words[3], words[4], bins[0], words[5]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_modules_are_left_alone() {
        assert!(scalarize(FOG, &[0; 5]).is_none());
        assert!(instrument(GI, &[], 0x10000, true, true).is_none());
        assert!(instrument("097a7974ba73be39", &[42], 0x10000, false, false).is_none());
    }

    // Optional local fixture test, CPU only. The validator reads from stdin.
    #[test]
    fn cached_ray_modules_validate_offline() {
        use std::{
            io::Write,
            process::{Command, Stdio},
        };
        let Some(root) = std::env::var_os("OLDWOLF_TEST_RAY_CACHE") else {
            return;
        };
        let mut checked = 0;
        for (dir, name, file) in [
            (
                "shader-v4x",
                FOG,
                "36f04a4ed0ad1d9bb4f7be53d3983bb4.v2-a11b5394.owc",
            ),
            (
                "shader-v4x",
                GI,
                "3592426e3e9142d826b0d01bd3d53f0a.v2-a11b5394.owc",
            ),
            (
                "shader-v4x",
                GI,
                "3592426e3e9142d826b0d01bd3d53f0a.ws.v2-a11b5394.owc",
            ),
            (
                "shader-v2x",
                FOG,
                "36f04a4ed0ad1d9bb4f7be53d3983bb4.v2-ee13a35b.owc",
            ),
            (
                "shader-v2x",
                GI,
                "3592426e3e9142d826b0d01bd3d53f0a.v2-ee13a35b.owc",
            ),
        ] {
            let path = std::path::Path::new(&root)
                .join(dir)
                .join("native")
                .join(file);
            let bytes = std::fs::read(path).unwrap();
            let start = bytes.windows(4).position(|v| v == [3, 2, 35, 7]).unwrap();
            let words: Vec<u32> = bytes[start..]
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let validate = |code: &[u32], skip_layout: bool| {
                let mut cmd = Command::new("spirv-val");
                cmd.args(["--target-env", "vulkan1.3"]);
                if skip_layout {
                    cmd.arg("--skip-block-layout");
                }
                let mut child = cmd
                    .arg("-")
                    .stdin(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap();
                let data: Vec<_> = code.iter().flat_map(|v| v.to_le_bytes()).collect();
                child.stdin.take().unwrap().write_all(&data).unwrap();
                let out = child.wait_with_output().unwrap();
                String::from_utf8_lossy(&out.stderr).into_owned()
            };
            let v4 = dir == "shader-v4x";
            let before = validate(&words, false);
            let fixed = if v4 {
                assert!(before.contains("Array stride 4"), "{file} {before}");
                let fixed = scalarize(name, &words).unwrap();
                assert_eq!(validate(&fixed, false), "", "{file}");
                assert!(scalarize(name, &fixed).is_none());
                fixed
            } else {
                assert_eq!(before, "");
                assert!(scalarize(name, &words).is_none());
                words.clone()
            };
            for fix in [false, true] {
                let trace = instrument(name, &words, 0x1_0001_0000, fix, false).unwrap();
                assert_eq!(validate(&trace, v4 && !fix), "", "{file} fix={fix}");
            }
            if v4 {
                let trace = instrument(name, &words, 0x1_0001_0000, true, true).unwrap();
                assert_eq!(validate(&trace, false), "", "{file} walk");
                for variant in [
                    &fixed,
                    &trace,
                    &instrument(name, &words, 0x1_0001_0000, true, false).unwrap(),
                ] {
                    let node = node_repair(name, &words, variant).expect("direct node sites");
                    assert_eq!(validate(&node, false), "", "{file} direct");
                    assert!(node_repair(name, &words, &node).is_none());
                    walk::check_rewrite(&node, &sites(name, &words).unwrap());
                }
            } else {
                assert!(node_repair(name, &words, &fixed).is_none());
            }
            // Original atomic and its input pointer must not be replaced.
            let atomic = sites(name, &words).unwrap().atomic;
            let instruction = |code: &[u32]| {
                code.windows(7)
                    .find(|w| w[0] == (7 << 16 | 234) && w[2] == atomic)
                    .unwrap()
                    .to_vec()
            };
            assert_eq!(instruction(&words), instruction(&fixed));
            checked += 1;
        }
        assert_eq!(checked, 5);
    }
}
