//! Thin draw and mesh capture on the title's command-list threads, and single-pass
//! fused preparation + descriptor discovery on the `core2` recorder threads
//! (`CORE2_DEFER_DRAWS`).

use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use smallvec::SmallVec;

use crate::com::Ref;
use crate::title_look::native_draws::{self, check, Miss};

use super::{
    Arguments, GfxStage, NativeDraw, NativeGraphics, Range, Scissor, Viewport,
    black_diag_on, record_log_key, scissor_rect, should_skip_pipeline, tree_diag_on,
};
use super::super::super::{
    Command, Device, List, ListState,
    bindless::{self, RetainedHeaps, RootBuffers, RootCacheEpochs, resolve_push_with_spans},
    binding_validate as validation,
    descriptors::{self, Attachment, HeapMap, Look},
    held::{Held, Holds},
    indirect,
    mesh::{self, MeshLaunch},
    reach::Reach,
    root::{self, SnapBinding, SnapRoot},
    spans::Spans,
    title_memory,
};

const DEFERRED: usize = 0;
const EAGER: usize = 1;
const PASS_SNAPS: usize = 2;
const ROOT_SNAPS: usize = 3;
const REUSED_RECORDER: usize = 4;
const SKIPPED_RECORDER: usize = 5;

static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Why a draw is prepared on the title's thread after all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Eager {
    /// Deferring needs core 2 and the title's own heaps ([`enabled`]).
    Off,
    /// The pipeline is still being built: the rules for what is drawn until
    /// then are `NativeDraw::prepare_inner`'s.
    Pipeline,
    /// One of the program's first two: they log what they resolve.
    First,
    /// A diagnosis asks for the program.
    Diag,
}

/// The draws of `COUNTS[EAGER]`, by [`Eager`].
static WHY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Spare `ListDraws` arenas recycled from retired `RecordedList`s when `LIST_SPARES` is on.
const MOST_SPARES: usize = 256;
static SPARE_DRAWS: Mutex<Vec<ListDraws>> = Mutex::new(Vec::new());

pub(in crate::direct) fn enabled() -> bool {
    crate::live::on(crate::live::Id::Core2DeferDraws)
        && super::super::super::core2::enabled()
        && descriptors::lazy()
        && !validation::validate_bindings()
        && !validation::guard_gpu_writes()
}

pub(in crate::direct) fn report(frame: u64, frames: f64) {
    let [deferred, eager, passes, roots, reused, skipped] =
        COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    let [off, pipeline, first, diag] = WHY.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    let on = crate::live::on(crate::live::Id::Core2DeferDraws);
    if !on && deferred == 0.0 && eager == 0.0 {
        return;
    }
    eprintln!(
        "oldwolf core2 deferred draws per frame | frame={frame} on={} | deferred={deferred:.0} eager={eager:.0} pass_snaps={passes:.1} root_snaps={roots:.1} reused_on_recorder={reused:.0} skipped_on_recorder={skipped:.1} | eager by reason: off={off:.0} pipeline={pipeline:.1} first={first:.1} diag={diag:.1}",
        u8::from(on),
    );
}

#[derive(Clone, Copy)]
pub(in crate::direct) enum DeferredLaunch {
    None,
    Indirect(u32),
    MeshDirect(u32),
    MeshIndirect(u32),
}

pub(in crate::direct) struct PassSnap {
    colors: SmallVec<[Held<Arc<Attachment>>; 8]>,
    depth: Option<Held<Arc<Attachment>>>,
    raw_viewport: Viewport,
    vk_viewport: vk::Viewport,
    raw_scissor: Scissor,
    depth_bounds: [f32; 2],
    blend_factor: [f32; 4],
    stencil_ref: u32,
    heaps: [u64; 2],
    _retained_heaps: Option<RetainedHeaps>,
}

pub(in crate::direct) struct DeferredDraw {
    program: Held<Arc<NativeGraphics>>,
    pass_id: u32,
    root_id: u32,
    extent: vk::Extent2D,
    scissor: vk::Rect2D,
    topology: vk::PrimitiveTopology,
    has_depth: bool,
    vb_len: u8,
    vb_start: u32,
    index: Option<(u32, vk::IndexType)>,
    arguments: Arguments,
    launch: DeferredLaunch,
}

impl DeferredDraw {
    #[inline]
    pub(in crate::direct) fn pipeline_pending(&self) -> bool {
        self.program.current_pipeline().is_none() && !self.program.ready()
    }

    pub(in crate::direct) fn wait_pipeline_ready(&self, device: &Device, shutdown: &AtomicBool) {
        if !self.pipeline_pending() {
            return;
        }
        if !self.program.vk.queued.load(Ordering::Acquire)
            && !self.program.vk.demanded.load(Ordering::Acquire)
        {
            let _ = device.compute_compiler.request_graphics(&self.program);
        }
        let mut st = self.program.vk.stage.lock().unwrap_or_else(|e| e.into_inner());
        while matches!(*st, GfxStage::Unbuilt | GfxStage::BuildingFast)
            && !shutdown.load(Ordering::Acquire)
        {
            let (next, _) = self
                .program
                .vk
                .stage_cv
                .wait_timeout(st, std::time::Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    pub(in crate::direct) fn check_pipeline(&self) -> Result<()> {
        if self.program.current_pipeline().is_some() {
            return Ok(());
        }
        let stage = self.program.vk.stage.lock().unwrap_or_else(|e| e.into_inner());
        match &*stage {
            GfxStage::Failed(error) => Err(anyhow::Error::msg(error.clone())),
            _ => anyhow::bail!("graphics submission reached an uncompiled pipeline"),
        }
    }
}

#[derive(Default)]
pub(in crate::direct) struct ListDraws {
    preview: bool,
    pages: crate::direct::native_tables::Pages,
    // Last layout and immutable descriptor run. Consult only on a pipeline
    // change without a corresponding table bit, and verify the list binding.
    table_runs: [(usize, u64); 4],
    device: Option<Held<Ref<Device>>>,
    draws: Vec<DeferredDraw>,
    passes: Vec<PassSnap>,
    roots: Vec<(Option<Held<Ref<root::Signature>>>, u32, u8)>,
    root_entries: Vec<SnapBinding>,
    root_words: Vec<u32>,
    vertices: Vec<(u32, Range, u64)>,
    indices: Vec<Range>,
    indirects: Vec<indirect::Batch>,
    mesh_launches: Vec<MeshLaunch>,
    last_pass_epochs: (u32, u32),
    last_pass_id: u32,
    last_target_check: Option<(usize, u32, vk::Extent2D, vk::Rect2D, bool)>,
    last_root_epoch: u32,
    last_root_id: u32,
}

impl ListDraws {
    pub(in crate::direct) fn clear(&mut self) {
        self.device = None;
        self.draws.clear();
        self.pages.clear();
        self.table_runs = [(0, 0); 4];
        self.passes.clear();
        self.roots.clear();
        self.root_entries.clear();
        self.root_words.clear();
        self.vertices.clear();
        self.indices.clear();
        self.indirects.clear();
        self.mesh_launches.clear();
        self.last_pass_epochs = (0, 0);
        self.last_pass_id = 0;
        self.last_target_check = None;
        self.last_root_epoch = 0;
        self.last_root_id = 0;
    }

    pub(in crate::direct) fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    #[inline]
    pub(in crate::direct) fn draw(&self, index: u32) -> &DeferredDraw {
        &self.draws[index as usize]
    }

    #[inline]
    pub(in crate::direct) fn device<'a>(&'a self, fallback: &'a Device) -> &'a Device {
        self.device.as_deref().map_or(fallback, |d| &**d)
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_set_device(&mut self, device: &Ref<Device>) {
        self.device = Some(Held::own(device.clone()));
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_add_pass(
        &mut self,
        color: Arc<Attachment>,
        depth: Option<Arc<Attachment>>,
        extent: vk::Extent2D,
        heaps: [u64; 2],
    ) -> u32 {
        let id = self.passes.len() as u32;
        self.passes.push(PassSnap {
            colors: smallvec::smallvec![Held::own(color)],
            depth: depth.map(Held::own),
            raw_viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min: 0.0,
                max: 1.0,
            },
            vk_viewport: vk::Viewport {
                x: 0.0,
                y: extent.height as f32,
                width: extent.width as f32,
                height: -(extent.height as f32),
                min_depth: 0.0,
                max_depth: 1.0,
            },
            raw_scissor: Scissor {
                left: 0,
                top: 0,
                right: extent.width as i32,
                bottom: extent.height as i32,
            },
            depth_bounds: [0.0, 1.0],
            blend_factor: [1.0; 4],
            stencil_ref: 0,
            heaps,
            _retained_heaps: None,
        });
        id
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_add_root(
        &mut self,
        sig: &Ref<root::Signature>,
        constants: &[u32; 8],
        cbv_addr: u64,
        srv_addr: u64,
        vs_table: u64,
        ps_table: u64,
    ) -> u32 {
        let word_start = self.root_words.len() as u32;
        self.root_words.extend_from_slice(constants);
        let entry_start = self.root_entries.len() as u32;
        self.root_entries.extend_from_slice(&[
            SnapBinding::Constant { start: word_start, len: 8, written: 0xFF },
            SnapBinding::Address(cbv_addr),
            SnapBinding::Address(srv_addr),
            SnapBinding::Table(vs_table),
            SnapBinding::Table(ps_table),
        ]);
        let id = self.roots.len() as u32;
        self.roots.push((Some(Held::own(sig.clone())), entry_start, 5));
        id
    }

    /// The root arguments of a draw, as they are, behind eight constants.
    #[cfg(test)]
    pub(in crate::direct) fn test_add_entries(
        &mut self,
        sig: &Ref<root::Signature>,
        constants: &[u32; 8],
        entries: &[SnapBinding],
    ) -> u32 {
        let start = self.root_words.len() as u32;
        self.root_words.extend_from_slice(constants);
        let entry_start = self.root_entries.len() as u32;
        self.root_entries.push(SnapBinding::Constant { start, len: 8, written: 0xFF });
        self.root_entries.extend_from_slice(entries);
        let id = self.roots.len() as u32;
        self.roots.push((Some(Held::own(sig.clone())), entry_start, entries.len() as u8 + 1));
        id
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::direct) fn test_add_indexed_draw(
        &mut self,
        program: Arc<NativeGraphics>,
        pass_id: u32,
        root_id: u32,
        extent: vk::Extent2D,
        has_depth: bool,
        vbs: &[(u32, Arc<crate::memory::Buffer>, u64, u64, u64, u64)],
        ib: (Arc<crate::memory::Buffer>, u64, u64, u64),
        index_count: u32,
    ) -> u32 {
        let vb_start = self.vertices.len() as u32;
        for (slot, buf, addr, offset, size, stride) in vbs {
            self.vertices.push((
                *slot,
                Range {
                    address: *addr,
                    buffer: Held::own(buf.clone()),
                    offset: *offset,
                    size: *size,
                },
                *stride,
            ));
        }
        let idx_i = self.indices.len() as u32;
        self.indices.push(Range {
            address: ib.1,
            buffer: Held::own(ib.0),
            offset: ib.2,
            size: ib.3,
        });
        let id = self.draws.len() as u32;
        self.draws.push(DeferredDraw {
            program: Held::own(program),
            pass_id,
            root_id,
            extent,
            scissor: vk::Rect2D { offset: vk::Offset2D::default(), extent },
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            has_depth,
            vb_len: vbs.len() as u8,
            vb_start,
            index: Some((idx_i, vk::IndexType::UINT16)),
            arguments: Arguments::Indexed {
                count: index_count,
                instances: 1,
                start: 0,
                vertex: 0,
                instance: 0,
            },
            launch: DeferredLaunch::None,
        });
        id
    }

    #[cfg(test)]
    pub(in crate::direct) fn test_add_mesh_draw(
        &mut self,
        program: Arc<NativeGraphics>,
        pass_id: u32,
        root_id: u32,
        extent: vk::Extent2D,
        has_depth: bool,
        groups: u32,
    ) -> u32 {
        let id = self.draws.len() as u32;
        self.draws.push(DeferredDraw {
            program: Held::own(program),
            pass_id,
            root_id,
            extent,
            scissor: vk::Rect2D { offset: vk::Offset2D::default(), extent },
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            has_depth,
            vb_len: 0,
            vb_start: 0,
            index: None,
            arguments: Arguments::Linear { count: 0, instances: 0, start: 0, instance: 0 },
            launch: DeferredLaunch::MeshDirect(groups),
        });
        id
    }
}

pub(in crate::direct) fn give_spares(mut arena: ListDraws) {
    let cap = arena.draws.capacity();
    arena.clear();
    if cap == 0 || cap > 16_384 || !crate::live::on(crate::live::Id::ListSpares) {
        return;
    }
    let mut pool = SPARE_DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < MOST_SPARES {
        pool.push(arena);
    }
}

pub(in crate::direct) fn take_spares() -> ListDraws {
    if !crate::live::on(crate::live::Id::ListSpares) {
        return ListDraws::default();
    }
    SPARE_DRAWS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default()
}

/// `None`: the recorder prepares the draws of `program`. That holds for every
/// kind of mesh too. One whose meshlets come from a list that a record on the
/// card places has the CPU read the list's index (`mesh::copies::list_index`),
/// and the recorder may do that as well as the title's thread.
#[inline]
fn eager(program: &NativeGraphics) -> Option<Eager> {
    if !program.ready() {
        return Some(Eager::Pipeline);
    }
    if program.resolve_logged.load(Ordering::Relaxed) < 2 {
        return Some(Eager::First);
    }
    (black_diag_on()
        || tree_diag_on()
        || record_log_key(&program.name).is_some()
        || super::super::super::placed::swap::asks(&program.name))
    .then_some(Eager::Diag)
}

/// Whether `draws` of `program` are left to the recorder. Counts them if not.
#[inline]
fn left_to_recorder(program: &NativeGraphics, draws: u64) -> bool {
    let Some(why) = (if enabled() { eager(program) } else { Some(Eager::Off) }) else { return true };
    if crate::live::on(crate::live::Id::Core2DeferDraws) {
        COUNTS[EAGER].fetch_add(draws, Ordering::Relaxed);
        WHY[why as usize].fetch_add(draws, Ordering::Relaxed);
    }
    false
}

fn ensure_pass_snap(list: &List, state: &mut ListState) -> Result<u32> {
    let epochs = (state.graphics.pass_epoch, state.heaps_epoch);
    if !state.deferred.passes.is_empty() && state.deferred.last_pass_epochs == epochs {
        return Ok(state.deferred.last_pass_id);
    }
    let g = &state.graphics;
    let raw_vp @ Viewport { x, y, width, height, min, max } = g.viewport.context("no viewport")?;
    ensure!(
        width > 0.0
            && height > 0.0
            && [x, y, width, height].iter().all(|v| v.is_finite())
            && (0.0..=1.0).contains(&min)
            && (0.0..=1.0).contains(&max),
        "invalid viewport"
    );
    let vk_viewport = vk::Viewport {
        x,
        y: y + height,
        width,
        height: -height,
        min_depth: min,
        max_depth: max,
    };
    let raw_scissor = g.scissor.unwrap_or(Scissor {
        left: 0,
        top: 0,
        right: i32::MAX,
        bottom: i32::MAX,
    });
    let colors: SmallVec<[Held<Arc<Attachment>>; 8]> =
        g.targets.colors.iter().map(|view| state.holds.of(view)).collect();
    let depth = g.targets.depth.as_ref().map(|view| state.holds.of(view));
    let heaps = state.bound_heaps.each_ref().map(|h| h.as_ref().map_or(0, |h| h.start));
    let retained_heaps = if crate::gpu::memory_log_on() {
        Some(RetainedHeaps::new(&state.bound_heaps, &state.holds))
    } else {
        for h in state.bound_heaps.iter().flatten() {
            let _ = state.holds.of(h);
        }
        None
    };
    if state.deferred.device.is_none() {
        state.deferred.device = Some(state.holds.of(&list.device));
    }
    let id = state.deferred.passes.len() as u32;
    state.deferred.passes.push(PassSnap {
        colors,
        depth,
        raw_viewport: raw_vp,
        vk_viewport,
        raw_scissor,
        depth_bounds: g.depth_bounds.unwrap_or([0.0, 1.0]),
        blend_factor: g.blend_factor.unwrap_or([1.0; 4]),
        stencil_ref: g.stencil_ref,
        heaps,
        _retained_heaps: retained_heaps,
    });
    state.deferred.last_pass_epochs = epochs;
    state.deferred.last_pass_id = id;
    state.deferred.last_target_check = None;
    if !state.deferred.preview { COUNTS[PASS_SNAPS].fetch_add(1, Ordering::Relaxed); }
    Ok(id)
}

fn check_targets_for_program(
    list: &List,
    state: &mut ListState,
    program: &Arc<NativeGraphics>,
    pass_id: u32,
) -> Result<(vk::Extent2D, vk::Rect2D, bool)> {
    let program_ptr = Arc::as_ptr(program).addr();
    if let Some((last_prog, last_pass, extent, scissor, has_depth)) = state.deferred.last_target_check
        && last_prog == program_ptr
        && last_pass == pass_id
    {
        return Ok((extent, scissor, has_depth));
    }
    let pass = &state.deferred.passes[pass_id as usize];
    ensure!(
        pass.colors.len() == program.colors.len(),
        "{} targets bound for {}",
        pass.colors.len(),
        program.colors.len()
    );
    let mut extent = None;
    for (view, &format) in pass.colors.iter().zip(&program.colors) {
        ensure!(view.format == format, "target format {:?} for {format:?}", view.format);
        ensure!(extent.is_none_or(|e| e == view.extent), "targets of different sizes");
        extent = Some(view.extent);
    }
    let has_depth = if program.depth == vk::Format::UNDEFINED {
        false
    } else {
        let view = pass.depth.as_ref().context("no depth target")?;
        ensure!(view.format == program.depth, "depth format {:?} for {:?}", view.format, program.depth);
        static CLIP: OnceLock<bool> = OnceLock::new();
        let clip = *CLIP.get_or_init(|| std::env::var_os("OLDWOLF_CLIP_ATTACHMENT_EXTENT").is_none_or(|v| v != "0"));
        let depth_extent = view.extent;
        if let Some(color_extent) = extent.filter(|&size| size != depth_extent) {
            ensure!(clip, "depth size differs");
            extent = Some(vk::Extent2D {
                width: color_extent.width.min(depth_extent.width),
                height: color_extent.height.min(depth_extent.height),
            });
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                eprintln!(
                    "oldwolf clipped depth rendering area | n={n} shader={} color={color_extent:?} depth={depth_extent:?} render={extent:?}",
                    program.name
                );
            }
        } else {
            extent = Some(depth_extent);
        }
        true
    };
    let extent = extent.unwrap_or_else(|| {
        let limits = &list.device.gpu.properties.limits;
        let vp = &pass.raw_viewport;
        vk::Extent2D {
            width: ((vp.x + vp.width).ceil() as u32).clamp(1, limits.max_framebuffer_width),
            height: ((vp.y + vp.height).ceil() as u32).clamp(1, limits.max_framebuffer_height),
        }
    });
    let scissor = scissor_rect(pass.raw_scissor, extent);
    state.deferred.last_target_check = Some((program_ptr, pass_id, extent, scissor, has_depth));
    Ok((extent, scissor, has_depth))
}

fn ensure_root_snap(list: &List, state: &mut ListState) -> u32 {
    let root_epoch = state.roots[1].epoch();
    if !state.deferred.roots.is_empty() && state.deferred.last_root_epoch == root_epoch {
        return state.deferred.last_root_id;
    }
    let ListState {
        ref roots,
        ref holds,
        ref mut vb_cache,
        ref mut deferred,
        ..
    } = *state;
    let snap = roots[1].snapshot_into(
        holds,
        &mut deferred.root_entries,
        &mut deferred.root_words,
        |addr| vb_cache.retain_if_owned(&list.device, holds, addr),
    );
    let id = deferred.roots.len() as u32;
    deferred.roots.push(snap);
    deferred.last_root_epoch = root_epoch;
    deferred.last_root_id = id;
    if !deferred.preview { COUNTS[ROOT_SNAPS].fetch_add(1, Ordering::Relaxed); }
    id
}

fn precheck_program(program: &NativeGraphics) -> Result<bool> {
    if program.skip.should_skip(crate::copy_backing::frame_number()) {
        super::super::super::checkpoints::note_skip_or_miss("gfx_skip", &program.name, "skip_list");
        super::super::super::skip::note_skipped(false, &program.name);
        return Ok(false);
    }
    if should_skip_pipeline(program) {
        super::super::super::checkpoints::note_skip_or_miss("gfx_skip", &program.name, "explicit_skip");
        crate::status::skip(&crate::status::SKIPPED_DRAWS, "graphics_explicit_skip");
        return Ok(false);
    }
    if program.vk.recipe.is_quarantined()? {
        super::super::super::checkpoints::note_skip_or_miss("gfx_quarantined", &program.name, "quarantined");
        crate::status::skip(&crate::status::SKIPPED_DRAWS, "graphics_quarantined");
        return Ok(false);
    }
    if program.title_memory {
        crate::title_memory::prepare();
    }
    Ok(true)
}

/// Execute the changed parts under the list's only lock. All calls to the
/// engine (including resolving lazy slots) have already returned.
pub(in crate::direct) unsafe fn engine_draw(
    address: usize,
    work: native_draws::Work,
    changes: &native_draws::inputs::Changes,
) -> native_draws::Outcome {
    use crate::direct::{Resource, fold_barriers, pipeline::Pipeline, sync_ahead};
    use native_draws::{Kind, Work};
    let list = unsafe { &*(address as *const List) };
    let mut s = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let state = &mut *s;
    let mut errors = changes.problems;
    if state.closed || list.kind != 0 {
        errors.add(Miss::List);
    }
    let is_mesh = matches!(work, Work::Mesh(_)) || matches!(work,Work::Indirect(key) if key.kind==Kind::Mesh);
    if !enabled() || (is_mesh && !mesh::enabled()) {
        errors.add(Miss::Disabled);
    }
    let next = changes.pipeline.and_then(|handle| {
        let result = unsafe { Pipeline::from_raw(handle as _, &list.device) }.ok().flatten();
        if result.is_none() {
            errors.add(Miss::Pipeline);
        }
        result
    });
    // With another pipeline the engine sets its signature too: unknown here,
    // the draw would keep the last one's (minimap and pause menu, run 1822).
    if next.as_ref().is_some_and(|p| p.graphics_root.is_none()) {
        errors.add(Miss::Roots);
    }
    let selected = next.as_ref().or(state.pipeline.as_ref());
    let program = selected.and_then(|p| p.native_graphics()).cloned();
    if let Some(program) = &program {
        if is_mesh != (program.mesh.is_some() || program.mesh_replay.is_some()) {
            errors.add(Miss::Program);
        }
        if eager(program).is_some() {
            errors.add(Miss::Eager);
        }
    } else {
        errors.add(Miss::Program);
    }
    let targets = changes.targets.and_then(|t| {
        errors.take(
            super::super::Targets::look(&list.device, t.colors[..t.count].iter().copied(), t.depth)
                .map_err(|_| Miss::Targets),
        )
    });
    let sync = if changes.barriers == 0 {
        None
    } else {
        let groups = (changes.ctx + native_draws::GRAPHICS + 0xa0) as *const _;
        errors
            .take(unsafe { fold_barriers(changes.barriers, groups) }.ok_or(Miss::Barriers))
            .flatten()
    };
    let mut batch = None;
    let mut launch = None;
    if let Work::Indirect(key) = work {
        use crate::signature::IndirectKind;
        let kind = match key.kind {
            Kind::Mesh => IndirectKind::Mesh,
            Kind::Linear => IndirectKind::Draw,
            Kind::Indexed => IndirectKind::DrawIndexed,
        };
        // SAFETY: the resource the engine is about to pass to ExecuteIndirect
        // for this draw, so it is one of ours and held.
        let input = unsafe { Ref::<Resource>::borrow_raw(key.resource as _) }.map(|arguments| indirect::Batch {
            kind,
            stride: kind.bytes(),
            max: 1,
            arguments,
            offset: key.offset,
            count: None,
        });
        match input.filter(|input| input.check_layout(&list.device).is_ok()) {
            Some(input) if key.kind == Kind::Mesh => {
                launch = Some(MeshLaunch::Indirect { arguments: input.arguments, offset: input.offset });
            }
            Some(input) => batch = Some(input),
            None => errors.add(Miss::Arguments),
        }
    }

    let heap = state.bound_heaps[0].as_ref();
    for table in changes.tables.iter().filter(|t| t.dirty) {
        if table.ready == 0 {
            if heap.and_then(|h| h.draw_tables.as_ref()).is_none() {
                errors.add(Miss::TableRoom);
            }
        } else if !heap.is_some_and(|h| {
            table
                .ready
                .checked_sub(h.start)
                .is_some_and(|delta| delta % 32 == 0 && delta / 32 + table.count as u64 <= u64::from(h.desc.count))
        }) {
            errors.add(Miss::Tables);
        }
    }
    errors.finish()?;
    let program = program.ok_or(Miss::Program)?;
    let bound = std::cell::Cell::new([0u64; 4]);
    let run = |state: &mut ListState| -> std::result::Result<bool, Miss> {
        let mut addresses = [0u64; 4];
        let mut kept = 0u8;
        for (i, t) in changes.tables.iter().enumerate() {
            if !t.dirty {
                continue;
            }
            let (layout, previous) = state.deferred.table_runs[i];
            if changes.bits & (0x1011 << i) == 0
                && layout == t.layout
                && (t.ready == 0 || t.ready == previous)
                && state.roots[1].table_at(t.slot) == Some(previous)
            {
                addresses[i] = previous;
                kept |= 1 << i;
                continue;
            }
            addresses[i] = if t.ready != 0 {
                t.ready
            } else {
                let pool = state.bound_heaps[0]
                    .as_ref()
                    .and_then(|h| h.draw_tables.as_ref())
                    .ok_or(Miss::TableRoom)?;
                let to = state.deferred.pages.take(pool, t.count).ok_or(Miss::TableRoom)?;
                unsafe {
                    t.fill(changes.ctx, changes.nulls, to)?;
                }
                to
            };
        }
        if (changes.bits != 0 || changes.pipeline.is_some())
            && !state.roots[1].engine_bind(
                next.as_ref().and_then(|p| p.graphics_root.as_ref()),
                &changes.tables,
                addresses,
                changes.roots.as_ref(),
            )
        {
            return Err(Miss::Roots);
        }
        for (i, t) in changes.tables.iter().enumerate() {
            if t.dirty {
                // Ready runs are external. A later switch from ready to a
                // constructed table must never reuse the external contents.
                state.deferred.table_runs[i] = if t.ready == 0 { (t.layout, addresses[i]) } else { (0, 0) };
            }
        }
        bound.set(addresses);
        if let Some(p) = next {
            state.pipeline = Some(p);
        }
        state.graphics.apply_engine(changes.fixed.as_ref(), targets);
        let program = program.clone().fitting(&list.device, state.graphics.target_formats());
        let res = match work {
            Work::Mesh(groups) => try_capture_mesh(list, state, &program, &MeshLaunch::Direct { groups }),
            Work::Linear(count, instances, start) => try_capture_draw(
                list,
                state,
                &program,
                Arguments::Linear {
                    count,
                    instances,
                    start,
                    instance: 0,
                },
            ),
            Work::Indexed(count, instances, start, vertex) => try_capture_draw(
                list,
                state,
                &program,
                Arguments::Indexed {
                    count,
                    instances,
                    start,
                    vertex,
                    instance: 0,
                },
            ),
            Work::Indirect(_) => match launch {
                Some(ref mesh) => try_capture_mesh(list, state, &program, mesh),
                None => try_capture_indirect(list, state, &program, batch.ok_or(Miss::Arguments)?),
            },
        };
        let captured = res.ok_or(Miss::Eager)?.map_err(|_| Miss::Capture)?;
        native_draws::count_tables(&changes.tables, kept);
        Ok(captured)
    };
    if !native_draws::checking() {
        state.commands.reserve(2);
        let before = state.commands.len();
        run(state)?;
        if let Some(scope) = sync {
            // The list is locked. Publish the preceding barrier only after
            // capture succeeds so a fallback never doubles it.
            sync_ahead(&mut state.commands, before, scope);
        }
        // The list has this state now, not that of the engine's last flush.
        // In check mode the original follows and leaves its own notes.
        unsafe { changes.note(bound.get()) };
        return Ok(None);
    }
    let roots = state.roots[1].clone();
    let pipeline = state.pipeline.clone();
    let graphics = state.graphics.preview();
    let saved = std::mem::take(&mut state.deferred);
    let graphics = std::mem::replace(&mut state.graphics, graphics);
    state.deferred.preview = true;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> native_draws::Outcome {
        if !run(state)? || state.deferred.draws.len() != 1 {
            return Err(Miss::Capture.into());
        }
        let mut expected = comparison(list, &state.deferred, 0, &changes.tables);
        expected.barrier = match (state.commands.last(), sync) {
            (Some(Command::PipelineSync(prev)), Some(scope)) => Some(prev.fold_next(scope)),
            (Some(Command::PipelineSync(prev)), None) => Some(*prev),
            _ => sync,
        };
        Ok(Some(Box::new(expected)))
    }));
    state.deferred = saved;
    state.graphics = graphics;
    state.pipeline = pipeline;
    state.roots[1] = roots;
    result.unwrap_or(Err(Miss::Panic.into()))
}

fn comparison(
    list: &List,
    arena: &ListDraws,
    id: u32,
    layouts: &[native_draws::inputs::Table; 4],
) -> check::Record {
    let draw = arena.draw(id);
    let pass = &arena.passes[draw.pass_id as usize];
    let vp = &pass.raw_viewport;
    let vk = &pass.vk_viewport;
    let sc = &pass.raw_scissor;
    let rect = draw.scissor;
    let (sig, start, len) = &arena.roots[draw.root_id as usize];
    let mut record = check::Record {
        layouts: *layouts,
        list: std::ptr::from_ref(list).addr(),
        program: Arc::as_ptr(&draw.program).addr(),
        colors: pass.colors.iter().map(|c| Arc::as_ptr(c).addr()).collect(),
        depth: pass.depth.as_ref().map(|d| Arc::as_ptr(d).addr()),
        has_depth: draw.has_depth,
        viewport: [vp.x, vp.y, vp.width, vp.height, vp.min, vp.max].map(f32::to_bits),
        vk_viewport: [vk.x, vk.y, vk.width, vk.height, vk.min_depth, vk.max_depth].map(f32::to_bits),
        raw_scissor: [sc.left, sc.top, sc.right, sc.bottom],
        scissor: [
            rect.offset.x.into(),
            rect.offset.y.into(),
            rect.extent.width.into(),
            rect.extent.height.into(),
        ],
        extent: [draw.extent.width, draw.extent.height],
        depth_bounds: pass.depth_bounds.map(f32::to_bits),
        blend_factor: pass.blend_factor.map(f32::to_bits),
        stencil_ref: pass.stencil_ref,
        heaps: pass.heaps,
        topology: draw.topology.as_raw(),
        signature: sig.as_deref().map(|s| s.identity()),
        name: draw.program.name.to_string(),
        ..Default::default()
    };
    let entries = &arena.root_entries[*start as usize..][..usize::from(*len)];
    for (i, &entry) in entries.iter().enumerate() {
        record.root_kinds.push(match entry {
            SnapBinding::Empty => 0,
            SnapBinding::Table(base) => {
                if let Some(t) = layouts.iter().find(|t| t.layout != 0 && t.slot == i) {
                    record.tables.push((i, unsafe { t.contents(base) }));
                }
                1
            }
            SnapBinding::Address(addr) => {
                record.addresses.push((i, addr));
                2
            }
            SnapBinding::Constant { start, len, written } => {
                let words = &arena.root_words[start as usize..][..usize::from(len)];
                record.constants.push((i, written, words.to_vec()));
                3
            }
        });
    }
    let range = |r: &Range| {
        (
            Arc::as_ptr(&r.buffer).addr(),
            r.address as u64,
            r.offset as u64,
            r.size as u64,
        )
    };
    for (slot, r, stride) in &arena.vertices[draw.vb_start as usize..][..usize::from(draw.vb_len)] {
        record.vertices.push((*slot as u64, range(r), *stride));
    }
    record.index = draw
        .index
        .map(|(idx, kind)| (range(&arena.indices[idx as usize]), kind.as_raw()));
    match draw.arguments {
        Arguments::Linear {
            count,
            instances,
            start,
            instance,
        } => {
            record.count = count;
            record.instances = instances;
            record.first = start;
            record.instance = instance;
        }
        Arguments::Indexed {
            count,
            instances,
            start,
            vertex,
            instance,
        } => {
            record.indexed = true;
            record.count = count;
            record.instances = instances;
            record.first = start;
            record.base = vertex;
            record.instance = instance;
        }
    }
    record.launch = match draw.launch {
        DeferredLaunch::None => 0,
        DeferredLaunch::Indirect(idx) => {
            let batch = &arena.indirects[idx as usize];
            record.argument_buffer = batch
                .arguments
                .guest_address()
                .map_or_else(|| std::ptr::from_ref(&*batch.arguments).addr(), |at| at as usize);
            record.argument_offset = batch.offset as u64;
            record.max_draws = batch.max;
            record.counted = batch.count.is_some();
            1
        }
        DeferredLaunch::MeshDirect(groups) => {
            record.groups = groups;
            2
        }
        DeferredLaunch::MeshIndirect(idx) => {
            if let MeshLaunch::Indirect { arguments, offset } = &arena.mesh_launches[idx as usize] {
                record.argument_buffer = arguments
                    .guest_address()
                    .map_or_else(|| std::ptr::from_ref(&**arguments).addr(), |at| at as usize);
                record.argument_offset = *offset as u64;
                record.max_draws = 1;
            }
            3
        }
    };
    record
}

fn capture_common(
    list: &List,
    state: &mut ListState,
    program: Held<Arc<NativeGraphics>>,
    arguments: Arguments,
    is_mesh: bool,
    launch: DeferredLaunch,
) -> Result<bool> {
    if !state.deferred.preview && !precheck_program(&program)? {
        return Ok(false);
    }
    let pass_id = ensure_pass_snap(list, state)?;
    let (extent, scissor, has_depth) = check_targets_for_program(list, state, &program, pass_id)?;
    if scissor.extent.width == 0 || scissor.extent.height == 0 {
        return Ok(false);
    }
    let topology = if is_mesh {
        vk::PrimitiveTopology::TRIANGLE_LIST
    } else {
        match state.graphics.topology {
            4 => vk::PrimitiveTopology::TRIANGLE_LIST,
            5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
            17 if program.rect => vk::PrimitiveTopology::TRIANGLE_LIST,
            t => bail!("topology {t}"),
        }
    };
    let vb_start = state.deferred.vertices.len() as u32;
    for &slot in &program.slots {
        let b = state.graphics.vertices[slot as usize]
            .with_context(|| format!("vertex slot {slot} unbound"))?;
        let range = Range::new_cached(&list.device, &mut state.vb_cache, &state.holds, b.address, b.size)?;
        state.deferred.vertices.push((slot, range, u64::from(b.stride_or_format)));
    }
    let vb_len = program.slots.len() as u8;
    let index = if !is_mesh
        && let Arguments::Indexed { .. } = arguments
    {
        let b = state.graphics.index.context("no index buffer")?;
        let kind = match b.stride_or_format {
            42 => vk::IndexType::UINT32,
            57 => vk::IndexType::UINT16,
            f => bail!("index format {f}"),
        };
        let range = Range::new_cached(&list.device, &mut state.vb_cache, &state.holds, b.address, b.size)?;
        let idx = state.deferred.indices.len() as u32;
        state.deferred.indices.push(range);
        Some((idx, kind))
    } else {
        None
    };
    let root_id = ensure_root_snap(list, state);
    let draw_idx = state.deferred.draws.len() as u32;
    state.deferred.draws.push(DeferredDraw {
        program,
        pass_id,
        root_id,
        extent,
        scissor,
        topology,
        has_depth,
        vb_len,
        vb_start,
        index,
        arguments,
        launch,
    });
    if state.deferred.preview {
        return Ok(true);
    }
    if native_draws::checking() {
        check::observe(|layouts| {
            let mut original = comparison(list, &state.deferred, draw_idx, layouts);
            if let Some(Command::PipelineSync(scope)) = state.commands.last() {
                original.barrier = Some(*scope);
            }
            original
        });
    }
    state.native_draws += 1;
    state.commands.push(Command::DeferredDraw(draw_idx));
    COUNTS[DEFERRED].fetch_add(1, Ordering::Relaxed);
    Ok(true)
}

pub(in crate::direct) fn try_capture_draw(
    list: &List,
    state: &mut ListState,
    program: &Arc<NativeGraphics>,
    arguments: Arguments,
) -> Option<Result<bool>> {
    if !left_to_recorder(program, 1) {
        return None;
    }
    if program.mesh.is_some() || program.mesh_replay.is_some() {
        return Some(Err(anyhow::anyhow!("mesh pipeline requires a mesh dispatch")));
    }
    let arguments = match arguments {
        Arguments::Linear { count, instances, start, instance } => {
            let (count, instances) =
                super::super::super::indirect_guard::clamp_direct_draw(count, instances, &program.name);
            if count == 0 || instances == 0 {
                return Some(Ok(false));
            }
            Arguments::Linear { count, instances, start, instance }
        }
        Arguments::Indexed { count, instances, start, vertex, instance } => {
            let (count, instances) =
                super::super::super::indirect_guard::clamp_direct_draw(count, instances, &program.name);
            if count == 0 || instances == 0 {
                return Some(Ok(false));
            }
            Arguments::Indexed { count, instances, start, vertex, instance }
        }
    };
    let held = state.holds.of(program);
    Some(capture_common(list, state, held, arguments, false, DeferredLaunch::None))
}

pub(in crate::direct) fn try_capture_indirect(
    list: &List,
    state: &mut ListState,
    program: &Arc<NativeGraphics>,
    batch: indirect::Batch,
) -> Option<Result<bool>> {
    use crate::signature::IndirectKind;
    if !left_to_recorder(program, 1) {
        return None;
    }
    let res = (|| -> Result<bool> {
        ensure!(program.mesh.is_none() && program.mesh_replay.is_none(), "mesh pipeline requires mesh arguments");
        let arguments = match batch.kind {
            IndirectKind::Draw => Arguments::Linear { count: 0, instances: 0, start: 0, instance: 0 },
            IndirectKind::DrawIndexed => Arguments::Indexed { count: 0, instances: 0, start: 0, vertex: 0, instance: 0 },
            _ => bail!("non-draw indirect arguments"),
        };
        let ind_idx = state.deferred.indirects.len() as u32;
        state.deferred.indirects.push(batch);
        let held = state.holds.of(program);
        capture_common(list, state, held, arguments, false, DeferredLaunch::Indirect(ind_idx))
    })();
    Some(res)
}

pub(in crate::direct) fn try_capture_mesh(
    list: &List,
    state: &mut ListState,
    program: &Arc<NativeGraphics>,
    launch: &MeshLaunch,
) -> Option<Result<bool>> {
    if !left_to_recorder(program, 1) {
        return None;
    }
    let res = (|| -> Result<bool> {
        ensure!(program.mesh.is_some() || program.mesh_replay.is_some(), "non-mesh pipeline in mesh dispatch");
        let def_launch = match launch {
            MeshLaunch::Direct { groups } => {
                let groups = super::super::super::indirect_guard::clamp_direct_mesh_groups(*groups, &program.name);
                if groups == 0 {
                    return Ok(false);
                }
                DeferredLaunch::MeshDirect(groups)
            }
            other => {
                let idx = state.deferred.mesh_launches.len() as u32;
                state.deferred.mesh_launches.push(other.clone());
                DeferredLaunch::MeshIndirect(idx)
            }
        };
        let held = state.holds.of(program);
        capture_common(
            list,
            state,
            held,
            Arguments::Linear { count: 0, instances: 0, start: 0, instance: 0 },
            true,
            def_launch,
        )
    })();
    Some(res)
}

pub(in crate::direct) fn try_capture_mesh_batch(
    list: &List,
    state: &mut ListState,
    program: &Arc<NativeGraphics>,
    batch: &indirect::Batch,
) -> Option<Result<bool>> {
    if !left_to_recorder(program, u64::from(batch.max)) {
        return None;
    }
    let res = (|| -> Result<bool> {
        if !precheck_program(program)? {
            return Ok(true);
        }
        let pass_id = ensure_pass_snap(list, state)?;
        let (extent, scissor, has_depth) = check_targets_for_program(list, state, program, pass_id)?;
        if scissor.extent.width == 0 || scissor.extent.height == 0 {
            return Ok(true);
        }
        let vb_start = state.deferred.vertices.len() as u32;
        for &slot in &program.slots {
            let b = state.graphics.vertices[slot as usize]
                .with_context(|| format!("vertex slot {slot} unbound"))?;
            let range = Range::new_cached(&list.device, &mut state.vb_cache, &state.holds, b.address, b.size)?;
            state.deferred.vertices.push((slot, range, u64::from(b.stride_or_format)));
        }
        let vb_len = program.slots.len() as u8;
        let root_id = ensure_root_snap(list, state);
        let shared_batch = Arc::new(batch.clone());
        let n = batch.max as usize;
        state.deferred.draws.reserve(n);
        state.deferred.mesh_launches.reserve(n);
        state.commands.reserve(n);
        for index in 0..batch.max {
            let launch_idx = state.deferred.mesh_launches.len() as u32;
            state.deferred.mesh_launches.push(MeshLaunch::Batched {
                batch: shared_batch.clone(),
                index,
            });
            let draw_idx = state.deferred.draws.len() as u32;
            state.deferred.draws.push(DeferredDraw {
                program: state.holds.of(program),
                pass_id,
                root_id,
                extent,
                scissor,
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                has_depth,
                vb_len,
                vb_start,
                index: None,
                arguments: Arguments::Linear { count: 0, instances: 0, start: 0, instance: 0 },
                launch: DeferredLaunch::MeshIndirect(launch_idx),
            });
            state.commands.push(Command::DeferredDraw(draw_idx));
        }
        state.native_draws += u64::from(batch.max);
        COUNTS[DEFERRED].fetch_add(u64::from(batch.max), Ordering::Relaxed);
        Ok(true)
    })();
    Some(res)
}

// ---- Recorder-side pooled NativeDraw materialization & single-pass discovery ----

struct MemoEntry {
    list_ptr: usize,
    program_ptr: usize,
    root_id: u32,
    heaps: [u64; 2],
    pool_slot: usize,
    mesh_push: [u32; 32],
}

#[derive(Default)]
pub(in crate::direct) struct DrawPool {
    slots: Vec<Command>,
    mapped: Vec<Option<u32>>,
    active: usize,
    ranges: Vec<(u32, usize, u64)>,
    memo: Option<MemoEntry>,
}

/// Fused single-pass static descriptor sync sink invoked directly while
/// iterating a stage's `table_uses`, eliminating intermediate `reads` buffering
/// and sorting for non-image descriptors.
pub(in crate::direct) trait StaticSink {
    fn spans(&mut self) -> Option<&mut Spans>;
    /// Syncs `at` if needed and returns `true` when `at` should be retained in `draw.reads`.
    fn on_static_read(&mut self, at: u64) -> bool;
}

pub(in crate::direct) struct KeepAllStatics;

impl StaticSink for KeepAllStatics {
    #[inline]
    fn spans(&mut self) -> Option<&mut Spans> {
        None
    }

    #[inline]
    fn on_static_read(&mut self, _at: u64) -> bool {
        true
    }
}

impl DrawPool {
    pub(in crate::direct) fn begin(&mut self, command_len: usize) {
        if self.active != 0 {
            self.clear_active();
        }
        self.mapped.clear();
        self.mapped.resize(command_len, None);
        self.memo = None;
    }

    pub(in crate::direct) fn clear_active(&mut self) {
        for slot in &mut self.slots[..self.active] {
            let Command::NativeDraw(draw) = slot else { continue };
            draw.colors.clear();
            draw.depth = None;
            draw.indirect = None;
            draw.vertices.clear();
            draw.index = None;
            draw.push.clear();
            draw._root_buffers.clear();
            draw.reads.clear();
            draw.table_bindings.clear();
            draw.table_spans.clear();
            draw.dynamic_sync.clear();
            draw.copy_writes.clear();
            draw.mesh = None;
            draw.replay = None;
            draw.black_diag = None;
            draw.tree_diag = None;
        }
        self.active = 0;
        self.mapped.clear();
        self.memo = None;
    }

    #[inline]
    pub(in crate::direct) fn has_active(&self) -> bool {
        self.active != 0
    }

    #[inline]
    pub(in crate::direct) fn command_or<'a>(&'a self, index: usize, raw: &'a Command) -> &'a Command {
        match self.mapped.get(index).copied().flatten() {
            Some(slot) => &self.slots[slot as usize],
            None => raw,
        }
    }

    #[inline]
    pub(in crate::direct) fn native_draw(&self, pool_slot: usize) -> &NativeDraw {
        let Command::NativeDraw(draw) = &self.slots[pool_slot] else {
            unreachable!("draw_pool holds only Command::NativeDraw");
        };
        draw
    }

    /// Materializes one `DeferredDraw` into the reusable pool. Returns
    /// `Ok(Some((pool_slot, reused_memo)))` on success, `Ok(None)` when the draw
    /// should be skipped, or `Err` on unrecoverable submission/allocation errors.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::direct) fn prepare_one(
        &mut self,
        owner: &Device,
        list_key: usize,
        arena: &ListDraws,
        draw_idx: u32,
        command_index: usize,
        set: vk::DescriptorSet,
        layout: vk::PipelineLayout,
        heap_map: &impl HeapMap,
        hoisted_epochs: Option<RootCacheEpochs>,
        segment_holds: &Holds,
        sink: &mut impl StaticSink,
    ) -> Result<Option<(usize, bool)>> {
        let def = &arena.draws[draw_idx as usize];
        let pass = &arena.passes[def.pass_id as usize];
        let list_device = arena.device.as_ref().expect("captured list device");
        let program_ptr = Arc::as_ptr(&def.program).addr();

        let pool_slot = self.active;
        if pool_slot == self.slots.len() {
            self.slots.push(Command::NativeDraw(Box::new(blank_draw(
                unsafe { Held::lent(&*def.program) },
                unsafe { Held::lent(&**list_device) },
                set,
                layout,
            ))));
        }
        self.active += 1;

        let mesh_launch = match def.launch {
            DeferredLaunch::None | DeferredLaunch::Indirect(_) => None,
            DeferredLaunch::MeshDirect(groups) => Some(MeshLaunch::Direct { groups }),
            DeferredLaunch::MeshIndirect(i) => Some(arena.mesh_launches[i as usize].clone()),
        };

        // Check if an earlier draw in this segment already resolved the exact
        // same (list, program, root_id, heaps).
        let memo_hit = self.memo.as_ref().filter(|m| {
            m.list_ptr == list_key
                && m.program_ptr == program_ptr
                && m.root_id == def.root_id
                && m.heaps == pass.heaps
                && m.pool_slot < pool_slot
        });

        if let Some(memo) = memo_hit {
            let src_slot = memo.pool_slot;
            let memo_mesh_push = memo.mesh_push;
            let (left, right) = self.slots.split_at_mut(pool_slot);
            let Command::NativeDraw(src) = &left[src_slot] else { unreachable!() };
            let Command::NativeDraw(dst) = &mut right[0] else { unreachable!() };

            fill_fixed_fields(dst, def, pass, arena, list_device, set, layout);
            dst.push.clear();
            dst.push.extend_from_slice(&src.push);
            unsafe { dst._root_buffers.copy_from_lent(&src._root_buffers) };
            dst.reads.clear();
            dst.reads.extend_from_slice(&src.reads);
            dst.dynamic_sync.copy_from(&src.dynamic_sync);
            dst.copy_writes.copy_from(&src.copy_writes);
            match (&def.program.mesh, mesh_launch) {
                (Some(_), Some(launch)) => {
                    dst.mesh = src.mesh.as_ref().map(|m| m.with_launch(launch));
                    dst.replay = None;
                }
                (None, Some(launch)) => {
                    dst.mesh = None;
                    dst.replay = def
                        .program
                        .mesh_replay
                        .map(|replay| mesh::replay::Draw::new(replay, set, layout, memo_mesh_push, launch));
                }
                _ => {
                    dst.mesh = None;
                    dst.replay = None;
                }
            }
            if title_memory::root_ranges() && !dst.writable_roots_live() {
                self.active -= 1;
                crate::status::skip(&crate::status::SKIPPED_DRAWS, "graphics_root_unavailable");
                return Ok(None);
            }
            self.mapped[command_index] = Some(pool_slot as u32);
            COUNTS[REUSED_RECORDER].fetch_add(1, Ordering::Relaxed);
            return Ok(Some((pool_slot, true)));
        }

        let Command::NativeDraw(dst) = &mut self.slots[pool_slot] else { unreachable!() };
        #[cfg(test)]
        let _t_fill = crate::direct::core2::record::bench_split::enter(
            crate::direct::core2::record::bench_split::Part::FillAndAdmit,
        );
        fill_fixed_fields(dst, def, pass, arena, list_device, set, layout);

        let (ref sig_opt, entries_start, entries_len) = arena.roots[def.root_id as usize];
        let snap_root = SnapRoot {
            signature: sig_opt.as_deref().map(|r| &**r),
            bindings: &arena.root_entries[entries_start as usize..entries_start as usize + usize::from(entries_len)],
            words: &arena.root_words,
        };

        dst._root_buffers.clear();
        dst.reads.clear();
        dst.dynamic_sync.clear();
        dst.copy_writes.clear();
        dst.push.clear();
        dst.push.resize(def.program.push_dwords as usize, 0);
        let mut mesh_push = [0u32; 32];
        let lazy = crate::image::lazy_textures_on();
        let copy_on = crate::copy_backing::enabled();

        let resolved: Result<()> = (|| {
            for stage in &def.program.stages {
                dst._root_buffers
                    .admit_in_place_roots(owner, &snap_root, &def.program.name, &stage.push)?;
            }
            #[cfg(test)]
            drop(_t_fill);
            for (i, s) in def.program.stages.iter().enumerate() {
                let writes_before_stage = dst.copy_writes.mark();
                self.ranges.clear();
                #[cfg(test)]
                let _t_push = crate::direct::core2::record::bench_split::enter(
                    crate::direct::core2::record::bench_split::Part::ResolvePush,
                );
                resolve_push_with_spans(
                    owner,
                    heap_map,
                    &snap_root,
                    pass.heaps,
                    &def.program.name,
                    &s.push,
                    s.base,
                    if i == 0 && def.program.mesh_replay.is_some() {
                        &mut mesh_push
                    } else {
                        &mut dst.push
                    },
                    &mut self.ranges,
                    &mut dst._root_buffers,
                    segment_holds,
                    true,
                    sink.spans(),
                    hoisted_epochs,
                )
                .with_context(|| format!("graphics shader stage {i} ({})", def.program.name))?;
                #[cfg(test)]
                drop(_t_push);

                #[cfg(test)]
                let _t_tab = crate::direct::core2::record::bench_split::enter(
                    crate::direct::core2::record::bench_split::Part::TableUsesSync,
                );
                let mut slot_map: [Option<(usize, u64)>; 32] = [None; 32];
                for &(idx, root_slot, base) in &self.ranges {
                    let k = idx as usize;
                    if k < slot_map.len() && slot_map[k].is_none() {
                        slot_map[k] = Some((root_slot, base));
                    }
                }
                for &(index, offset) in &s.table_uses {
                    let found = if (index as usize) < slot_map.len() {
                        slot_map[index as usize]
                    } else {
                        self.ranges.iter().find(|r| r.0 == index).map(|&(_, rs, b)| (rs, b))
                    };
                    if let Some((root_slot, base)) = found {
                        let at = base + u64::from(offset) * 32;
                        if copy_on && bindless::table_may_write(&snap_root, root_slot, offset) {
                            dst.copy_writes.push(at);
                        }
                        if sink.on_static_read(at) {
                            dst.reads.push(at);
                        }
                    }
                }
                #[cfg(test)]
                drop(_t_tab);
                #[cfg(test)]
                let _t_dyn = crate::direct::core2::record::bench_split::enter(
                    crate::direct::core2::record::bench_split::Part::DynamicAndMesh,
                );
                let dynamic = def.program.dynamic.get(i) == Some(&true);
                if dynamic {
                    bindless::dynamic_reads(&snap_root, &s.push, &mut dst.dynamic_sync, &mut dst.copy_writes);
                    if !lazy {
                        for at in std::mem::take(&mut dst.dynamic_sync).iter() {
                            if sink.on_static_read(at) {
                                dst.reads.push(at);
                            }
                        }
                    }
                }
                let recipe = &def.program.vk.recipe;
                let stage = if i == 0 { Some(&recipe.vs) } else { recipe.ps.as_ref() };
                if stage
                    .and_then(|st| st.buffer_effects.get())
                    .is_some_and(|e| !e.may_write())
                {
                    dst.copy_writes.cut(writes_before_stage);
                }
            }

            #[cfg(test)]
            let _t_mesh = crate::direct::core2::record::bench_split::enter(
                crate::direct::core2::record::bench_split::Part::DynamicAndMesh,
            );
            let mut look = Look::Title(&owner.authored);
            let (mesh_draw, replay_launch) = match (def.program.mesh, mesh_launch) {
                (Some(meta), Some(launch)) => (
                    Some(mesh::resolve_mesh_draw(
                        meta,
                        owner,
                        &mut look,
                        &snap_root,
                        pass.heaps,
                        launch,
                        def.program.shows_order(),
                        &mut dst.dynamic_sync,
                    )?),
                    None,
                ),
                (None, launch) => (None, launch),
                _ => (None, None),
            };
            dst.mesh = mesh_draw;
            dst.replay = def
                .program
                .mesh_replay
                .zip(replay_launch)
                .map(|(replay, launch)| mesh::replay::Draw::new(replay, set, layout, mesh_push, launch));
            Ok(())
        })();

        if let Err(error) = resolved {
            self.active -= 1;
            if crate::copy_backing::is_submission_boundary(&error)
                || crate::copy_backing::allocation_error(&error)
                || crate::guest::is_device_lost(&error)
            {
                return Err(error);
            }
            COUNTS[SKIPPED_RECORDER].fetch_add(1, Ordering::Relaxed);
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                eprintln!("oldwolf deferred draw skipped on recorder | n={n} | {error:#}");
            }
            crate::status::skip(&crate::status::SKIPPED_DRAWS, "deferred_prepare_failed");
            return Ok(None);
        }

        if dst.reads.len() > 1 && dst.reads.windows(2).any(|w| w[0] >= w[1]) {
            dst.reads.sort_unstable();
            dst.reads.dedup();
        }
        dst.dynamic_sync.settle();
        dst.copy_writes.settle();

        if title_memory::root_ranges() && !dst.writable_roots_live() {
            self.active -= 1;
            crate::status::skip(&crate::status::SKIPPED_DRAWS, "graphics_root_unavailable");
            return Ok(None);
        }

        self.mapped[command_index] = Some(pool_slot as u32);
        self.memo = Some(MemoEntry {
            list_ptr: list_key,
            program_ptr,
            root_id: def.root_id,
            heaps: pass.heaps,
            pool_slot,
            mesh_push,
        });
        Ok(Some((pool_slot, false)))
    }
}

fn fill_fixed_fields(
    dst: &mut NativeDraw,
    def: &DeferredDraw,
    pass: &PassSnap,
    arena: &ListDraws,
    list_device: &Held<Ref<Device>>,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
) {
    dst.program = unsafe { Held::lent(&*def.program) };
    dst.device = unsafe { Held::lent(&**list_device) };
    dst.colors.clear();
    for c in &pass.colors {
        dst.colors.push(unsafe { Held::lent(&**c) });
    }
    dst.depth = if def.has_depth {
        pass.depth.as_ref().map(|d| unsafe { Held::lent(&**d) })
    } else {
        None
    };
    dst.extent = def.extent;
    dst.indirect = match def.launch {
        DeferredLaunch::Indirect(i) => Some(arena.indirects[i as usize].clone()),
        _ => None,
    };
    dst.viewport = pass.vk_viewport;
    dst.scissor = def.scissor;
    dst.topology = def.topology;
    dst.depth_bounds = pass.depth_bounds;
    dst.blend_factor = pass.blend_factor;
    dst.stencil_ref = pass.stencil_ref;
    dst.vertices.clear();
    let v_start = def.vb_start as usize;
    for (slot, r, stride) in &arena.vertices[v_start..v_start + usize::from(def.vb_len)] {
        dst.vertices.push((
            *slot,
            Range {
                address: r.address,
                buffer: unsafe { Held::lent(&*r.buffer) },
                offset: r.offset,
                size: r.size,
            },
            *stride,
        ));
    }
    dst.index = def.index.map(|(idx, kind)| {
        let r = &arena.indices[idx as usize];
        (
            Range {
                address: r.address,
                buffer: unsafe { Held::lent(&*r.buffer) },
                offset: r.offset,
                size: r.size,
            },
            kind,
        )
    });
    dst.arguments = def.arguments;
    dst.set = set;
    dst.layout = layout;
}

fn blank_draw(
    program: Held<Arc<NativeGraphics>>,
    device: Held<Ref<Device>>,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
) -> NativeDraw {
    NativeDraw {
        program,
        colors: SmallVec::new(),
        depth: None,
        extent: vk::Extent2D::default(),
        indirect: None,
        viewport: vk::Viewport::default(),
        scissor: vk::Rect2D::default(),
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        depth_bounds: [0.0, 1.0],
        blend_factor: [1.0; 4],
        stencil_ref: 0,
        vertices: SmallVec::new(),
        index: None,
        push: SmallVec::new(),
        _root_buffers: RootBuffers::default(),
        reads: SmallVec::new(),
        table_bindings: Vec::new(),
        table_spans: Vec::new(),
        dynamic_sync: Reach::default(),
        copy_writes: Reach::default(),
        arguments: Arguments::Linear { count: 0, instances: 0, start: 0, instance: 0 },
        mesh: None,
        replay: None,
        black_diag: None,
        tree_diag: None,
        set,
        layout,
        device,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]

    fn switch_defaults_off_and_is_live() {
        let def = crate::live::def(crate::live::Id::Core2DeferDraws);
        assert_eq!(def.name, "CORE2_DEFER_DRAWS");
        assert!(!def.startup_only);
        assert!(matches!(def.kind, crate::live::Kind::Bool { default_on: false }));
    }

    #[test]
    fn list_draws_clear_preserves_capacities_and_resets_state() {
        let mut arena = ListDraws::default();
        arena.root_words.extend_from_slice(&[1, 2, 3, 4]);
        arena.root_entries.push(SnapBinding::Address(0x1000));
        arena.last_pass_epochs = (7, 3);
        arena.last_root_epoch = 9;
        let word_cap = arena.root_words.capacity();
        let entry_cap = arena.root_entries.capacity();
        arena.clear();
        assert!(arena.is_empty());
        assert_eq!(arena.last_pass_epochs, (0, 0));
        assert_eq!(arena.last_root_epoch, 0);
        assert!(arena.root_words.capacity() >= word_cap);
        assert!(arena.root_entries.capacity() >= entry_cap);
    }
}
