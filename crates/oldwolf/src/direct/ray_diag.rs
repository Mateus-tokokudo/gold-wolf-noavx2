//! One frame of the software ray producers, before the indirect-argument pass.
//! Copy both the shader-visible records and their backing bytes in command order.
//! CPU slots only select safe copy sources. Never follow arbitrary GPU pointers.

mod stages;
use super::{Device, bindless::NativeCompute, own_memory};

pub(super) fn repair(name: &str, words: &mut Vec<u32>) {
    if !matches!(name, FOG | GI) || !(stages::scalar_enabled() || stages::node_enabled()) {
        return;
    }
    match stages::scalarize(name, words) {
        Some(code) => {
            eprintln!(
                "oldwolf ray scalar | cs={name} words={} -> {}",
                words.len(),
                code.len()
            );
            *words = if stages::node_enabled() {
                if let Some(repaired) = stages::node_repair(name, words, &code) {
                    eprintln!(
                        "oldwolf ray node | cs={name} direct=true words={}",
                        repaired.len()
                    );
                    repaired
                } else {
                    eprintln!("oldwolf ray node | cs={name} direct=false layout mismatch");
                    code
                }
            } else {
                code
            };
        }
        None => eprintln!("oldwolf ray scalar | cs={name} no matching V4 layout, unchanged"),
    }
}
use crate::{
    live::{self, Id},
    memory::{Buffer, Placement},
    spirv::lower::PushWord,
};
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
use std::sync::{Arc, Mutex};
use victory_shader::native::RootType;

const FOG: &str = "36f04a4ed0ad1d9b";
const GI: &str = "3592426e3e9142d8";
const BINS: usize = 8192;
const ROW: usize = 116 / 4;
const SAMPLES: [usize; 6] = [0, 1, 1182, 1247, 1897, 1944];

#[derive(Default)]
struct Gate {
    number: i64,
    frame: u64,
}

impl Gate {
    fn accepts(&mut self, number: i64, frame: u64) -> bool {
        if number == 0 {
            return false;
        }
        if number != self.number {
            *self = Self { number, frame };
        }
        self.frame == frame
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Tlas,
    Scene,
    Counts,
    Table,
    Hits,
}

impl Kind {
    fn limit(self) -> u64 {
        match self {
            Self::Tlas => 64,
            Self::Scene => own_memory::SCENE_BYTES,
            Self::Counts => (4 * BINS) as u64,
            // Producers mask the bin index to 14 bits.
            Self::Table => 116 * (1 << 14),
            Self::Hits => 32 << 20,
        }
    }
}

fn slots(name: &str) -> Option<&'static [(Kind, u32)]> {
    use Kind::*;
    match name {
        FOG => Some(&[(Tlas, 1), (Tlas, 3), (Counts, 9), (Table, 13), (Hits, 10)]),
        GI => Some(&[(Tlas, 2), (Tlas, 4), (Tlas, 6), (Counts, 12), (Table, 13)]),
        _ => None,
    }
}

// Logical producer table and bin table. The native push block also holds
// other words. Use the program's actual push indices, not the table ordinal.
fn bases(layout: &[PushWord], push: &[u32]) -> Option<[u32; 2]> {
    let table = |slot| {
        let w = layout
            .iter()
            .find(|w| w.root == RootType::Table && w.slot == slot)?;
        push.get(w.index as usize).copied()
    };
    Some([table(1)?, table(0)?])
}

fn address(w: [u32; 4]) -> u64 {
    u64::from(w[0]) | (u64::from(w[1]) << 32)
}

fn region(base: u64, size: u64, words: [u32; 4], kind: Kind) -> Option<(u64, u64)> {
    let offset = address(words).checked_sub(base)?;
    let length = u64::from(words[2]).min(kind.limit()) & !3;
    (offset % 4 == 0 && length > 0 && length <= size.checked_sub(offset)?)
        .then_some((offset, length))
}

struct Probe {
    kind: Kind,
    slot: u32,
    delta: u32,
    expected: [u32; 4],
    title: Option<u64>,
    scene: Option<u64>,
    data: std::ops::Range<usize>,
    _source: Option<Arc<Buffer>>,
    described: bool,
    texel: bool,
}

pub(super) struct Capture {
    label: String,
    host: Buffer,
    probes: Vec<Probe>,
    gpu_records: vk::Buffer,
    records: Vec<vk::BufferCopy>,
    copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    before: std::ops::Range<usize>,
    stages: Option<stages::Stages>,
}

#[inline]
pub(super) unsafe fn begin(
    owner: &Device,
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    frame: u64,
    program: &NativeCompute,
    layout: vk::PipelineLayout,
    push: &[u32],
    allow_variant: bool,
) -> Option<Box<Capture>> {
    let number = live::int(Id::RayDiag);
    if number == 0 {
        return None;
    }
    let name = &program.name;
    let slots = slots(name)?;
    static GATE: Mutex<Gate> = Mutex::new(Gate {
        number: 0,
        frame: 0,
    });
    if !GATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .accepts(number, frame)
    {
        return None;
    }
    let label = format!("oldwolf ray diag | n={number} frame={frame} cs={name}");
    // Value 1 retains the original pipeline. Higher numbers also trace the
    // branch decisions when the precise shader revision is available.
    let stages = if number > 1 && allow_variant {
        stages::Stages::new(owner, program, layout, number >= 3)
            .map_err(|e| {
                eprintln!("{label} stages unavailable={e:#}");
            })
            .ok()
    } else {
        None
    };
    match unsafe {
        capture(
            owner,
            device,
            cmd,
            &label,
            slots,
            &program.push,
            push,
            stages,
        )
    } {
        Ok(capture) => Some(Box::new(capture)),
        Err(e) => {
            eprintln!("{label} unavailable={e:#}");
            None
        }
    }
}

#[cold]
unsafe fn capture(
    owner: &Device,
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    label: &str,
    slots: &[(Kind, u32)],
    layout: &[PushWord],
    push: &[u32],
    stages: Option<stages::Stages>,
) -> anyhow::Result<Capture> {
    use anyhow::Context;
    let [local, common] = bases(layout, push).context("ray table push words")?;
    let walk = stages.as_ref().is_some_and(|t| t.words > stages::WORDS);
    let mut probes = Vec::with_capacity(slots.len());
    let mut copies = Vec::new();
    let mut records = Vec::new();
    let mut end = slots.len() * 4;
    let views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
    let bindless = views.bindless.as_ref().context("native set")?;
    let gpu_records = bindless.ray_records().handle;
    for &(kind, delta) in slots {
        let base = if kind == Kind::Table { common } else { local };
        let slot = base.checked_add(delta).context("slot overflow")?;
        let expected = bindless
            .read_record_words(slot)
            .context("slot outside record array")?;
        records.push(vk::BufferCopy {
            src_offset: u64::from(slot) * 32,
            dst_offset: probes.len() as u64 * 16,
            size: 16,
        });
        let mut title = None;
        let mut scene = None;
        let (mut described, mut texel) = (false, false);
        let source = if kind == Kind::Tlas {
            title = views.ray_title(slot);
            own_memory::ray_scene(address(expected)).map(|(va, buffer)| {
                scene = Some(va);
                buffer
            })
        } else {
            bindless.ray_buffer(slot).map(|(buffer, bound, typed)| {
                (described, texel) = (bound, typed);
                buffer
            })
        };
        let start = end;
        if let Some(buf) = &source
            && !buf.is_dead()
            && let Some((src_offset, size)) = region(
                buf.address,
                buf.size,
                expected,
                if walk && kind == Kind::Tlas {
                    Kind::Scene
                } else {
                    kind
                },
            )
        {
            copies.push((
                buf.handle,
                vk::BufferCopy {
                    src_offset,
                    dst_offset: start as u64 * 4,
                    size,
                },
            ));
            end += size as usize / 4;
        }
        probes.push(Probe {
            kind,
            slot,
            delta,
            expected,
            title,
            scene,
            data: start..end,
            _source: source,
            described,
            texel,
        });
    }
    drop(views);
    let hits = probes
        .iter()
        .find(|p| p.kind == Kind::Hits && !p.data.is_empty());
    let before = end..end + hits.map_or(0, |p| p.data.len());
    let len = before.end + stages.as_ref().map_or(0, |t| t.words);
    let host = Buffer::new(&owner.gpu, len as u64 * 4, Placement::Mapped)?;
    host.coherent_address().context("mapped readback")?;
    if let Some(p) = hits {
        let &(source, mut copy) = copies
            .iter()
            .find(|(_, c)| c.dst_offset == p.data.start as u64 * 4)
            .context("hit-output copy")?;
        copy.dst_offset = before.start as u64 * 4;
        unsafe {
            barrier(
                device,
                cmd,
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::COPY,
                A::TRANSFER_READ,
            );
            device.cmd_copy_buffer(cmd, source, host.handle, &[copy]);
            barrier(
                device,
                cmd,
                S::COPY,
                A::TRANSFER_READ,
                S::COMPUTE_SHADER,
                A::SHADER_WRITE,
            );
        }
    }
    if let Some(trace) = &stages {
        unsafe {
            trace.clear(device, cmd);
        }
    }
    Ok(Capture {
        label: format!("{label} local={local} common={common}"),
        host,
        probes,
        gpu_records,
        records,
        copies,
        before,
        stages,
    })
}

unsafe fn barrier(device: &ash::Device, cmd: vk::CommandBuffer, src: S, from: A, dst: S, to: A) {
    let memory = [vk::MemoryBarrier2::default()
        .src_stage_mask(src)
        .src_access_mask(from)
        .dst_stage_mask(dst)
        .dst_access_mask(to)];
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&memory))
    };
}

impl Capture {
    pub(super) fn pipeline(&self) -> Option<vk::Pipeline> {
        self.stages.as_ref().map(|t| t.pipeline)
    }

    pub(super) unsafe fn after(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        // Sources are retained and copy regions were checked before the dispatch.
        unsafe {
            barrier(
                device,
                cmd,
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::COPY,
                A::TRANSFER_READ,
            );
            device.cmd_copy_buffer(cmd, self.gpu_records, self.host.handle, &self.records);
            for &(source, copy) in &self.copies {
                device.cmd_copy_buffer(cmd, source, self.host.handle, &[copy]);
            }
            if let Some(stages) = &self.stages {
                stages.copy(device, cmd, self.host.handle, self.before.end as u64 * 4);
            }
            barrier(
                device,
                cmd,
                S::COPY,
                A::TRANSFER_READ | A::TRANSFER_WRITE,
                S::ALL_COMMANDS | S::HOST,
                A::MEMORY_WRITE | A::HOST_READ,
            );
        }
    }
}

fn counts(words: &[u32]) -> (usize, Vec<(usize, u32)>) {
    let mut first = Vec::new();
    let mut n = 0;
    for (bin, &value) in words.iter().take(BINS).enumerate() {
        if value != 0 {
            n += 1;
            if first.len() < 10 {
                first.push((bin, value));
            }
        }
    }
    (n, first)
}

fn eligible(w: u32) -> bool {
    w < 0xffc0_0000 && (w & 0x3da00) == 0
}

fn populated(words: &[u32]) -> bool {
    words.len() >= 16
        && words[0] == 6
        && words[3] != 0
        && words[14] == 64
        && words[12] & 7 == 5
        && (words[12] & !7).checked_mul(8) == Some(words[10])
}

impl Capture {
    /// Called only after successful GPU completion, never on Drop or device loss.
    pub(super) fn log(&self) {
        let Some(ptr) = self.host.coherent_address() else {
            return;
        };
        let len = self.before.end + self.stages.as_ref().map_or(0, |t| t.words);
        let (mut table, mut counters) = (None, None);
        // SAFETY: the completed copies cover every word of the coherent span.
        let words = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u32>(), len) };
        let mut samples = SAMPLES.to_vec();
        let mut scenes = Vec::new();

        for (p, record) in self.probes.iter().zip(words.chunks_exact(4)) {
            let w = [record[0], record[1], record[2], record[3]];
            let tag = format!(
                "{} {:?} slot={} w0..3={w:08x?} bytes={} stride={} cpu_storage={} cpu_texel={}",
                self.label, p.kind, p.slot, w[2], w[3], p.described, p.texel
            );
            let data = &words[p.data.clone()];
            if w != p.expected {
                eprintln!(
                    "{tag} staging={:08x?} title={:#x?} unavailable=record_changed",
                    p.expected, p.title
                );
                continue;
            }
            if p.kind == Kind::Tlas {
                if p.scene.is_some() && data.len() >= 16 {
                    scenes.push((p.delta, address(w), data));
                }
                eprintln!(
                    "{tag} title={:#x?} own_va={:#x?} bound={} populated={} instances={:?} root={:#x?}",
                    p.title,
                    p.scene,
                    p.title.is_some() && p.title == p.scene,
                    populated(data),
                    data.get(3),
                    data.get(12)
                );
                continue;
            }
            if data.is_empty() {
                eprintln!("{tag} unavailable=no_readable_range");
                continue;
            }
            match p.kind {
                Kind::Counts => {
                    counters = Some(data);
                    let (nonzero, first) = counts(data);
                    eprintln!(
                        "{tag} scanned={} nonzero={nonzero} first={first:?}",
                        data.len()
                    );
                    samples.extend(first.iter().map(|&(i, _)| i));
                }
                Kind::Table => {
                    table = Some(data);
                    let rows = data.chunks_exact(ROW);
                    let valid = rows.clone().filter(|r| eligible(r[0])).count();
                    eprintln!(
                        "{tag} rows={} eligible={valid} partial={}",
                        rows.len(),
                        data.len() * 4 < w[2] as usize
                    );
                    samples.sort_unstable();
                    samples.dedup();
                    for &i in &samples {
                        if let Some(row) = data.get(i * ROW..i * ROW + 2) {
                            eprintln!(
                                "{} bin={i} w0={:#010x} w1={:#010x} shader={} eligible={}",
                                self.label,
                                row[0],
                                row[1],
                                row[0] >> 22,
                                eligible(row[0])
                            );
                        }
                    }
                }
                Kind::Hits => {
                    let nonzero = data.iter().filter(|&&x| x != 0).count();
                    let changed = data
                        .iter()
                        .zip(&words[self.before.clone()])
                        .filter(|(a, b)| a != b)
                        .count();
                    eprintln!(
                        "{tag} words={} nonzero={nonzero} changed_words={changed} partial={}",
                        data.len(),
                        data.len() * 4 < w[2] as usize
                    );
                }
                Kind::Tlas | Kind::Scene => unreachable!(),
            }
        }
        if self.stages.is_some() {
            stages::log(
                &self.label,
                &words[self.before.end..],
                table,
                counters,
                &scenes,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_frame_per_new_number_across_producers() {
        let mut gate = Gate::default();
        assert!(!gate.accepts(0, 7));
        assert!(gate.accepts(1, 8));
        assert!(gate.accepts(1, 8));
        assert!(!gate.accepts(1, 9));
        assert!(!gate.accepts(0, 9));
        assert!(!gate.accepts(1, 10));
        assert!(gate.accepts(2, 11));
        assert!(!gate.accepts(2, 12));
    }

    #[test]
    fn producer_tables_use_real_push_word_indices() {
        let table = |slot, index| PushWord {
            slot,
            index,
            root: RootType::Table,
            dword: 0,
            offset: 0,
        };
        let layout = [table(0, 4), table(1, 5)];
        let push = [30, 80, 0, 0, 900, 100];
        let [local, common] = bases(&layout, &push).unwrap();
        assert_eq!(bases(&layout, &push[..5]), None);
        let v4 = [table(1, 0), table(0, 1)];
        assert_eq!(bases(&v4, &[100, 900]), Some([local, common]));
        let indices = |name| {
            slots(name)
                .unwrap()
                .iter()
                .map(|&(kind, i)| (if kind == Kind::Table { common } else { local }) + i)
                .collect::<Vec<_>>()
        };
        assert_eq!(indices(FOG), [101, 103, 109, 913, 110]);
        assert_eq!(indices(GI), [102, 104, 106, 112, 913]);
        assert!(slots("097a7974ba73be39").is_none());
    }

    #[test]
    fn copy_bounds_use_64_bit_addresses_even_for_raw_views() {
        let base = 0x1_ffff_fff0;
        let raw = [0, 2, 65536, 0];
        assert_eq!(region(base, 32784, raw, Kind::Counts), Some((16, 32768)));
        assert_eq!(region(base, 32783, raw, Kind::Counts), None);
        assert_eq!(region(base, 32784, [0, 1, 4, 0], Kind::Counts), None);
        assert_eq!(region(base, 32784, [2, 2, 4, 0], Kind::Counts), None);
        assert_eq!(region(base, 32784, [0, 2, 0, 0], Kind::Counts), None);
    }

    #[test]
    fn count_bin_zero_and_last_and_keep_only_ten_examples() {
        let mut bins = vec![0; BINS + 1];
        bins[0] = 1105;
        bins[BINS] = 8;
        assert_eq!(counts(&bins), (1, vec![(0, 1105)]));
        bins[BINS - 1] = 7;
        bins[20..30].fill(4);
        let (n, samples) = counts(&bins);
        assert_eq!(n, 12);
        assert_eq!(samples.len(), 10);
        assert_eq!(samples[9], (28, 4));
    }

    #[test]
    fn filter_threshold_and_each_mask_bit() {
        assert!(eligible(0));
        assert!(eligible(0xff80_0000));
        assert!(!eligible(0xffc0_0000));
        for i in 0..22 {
            assert_eq!(eligible(1 << i), ![9, 11, 12, 14, 15, 16, 17].contains(&i));
        }
    }

    #[test]
    fn scene_must_have_a_nonempty_header_and_a_valid_root() {
        let mut header = [0; 16];
        header[0] = 6;
        header[10] = 256;
        header[12] = 37;
        header[14] = 64;
        assert!(!populated(&header));
        header[3] = 1;
        assert!(populated(&header));
        header[12] = 0xffff_fffd;
        assert!(!populated(&header));
        assert!(!populated(&[]));
    }
}
