//! Paired timestamps on sampled title lists, collected after normal fence completion.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC};

use super::{Host, HostList};

const PAIRS: u32 = 128;
const KINDS: usize = 6;

#[derive(Clone, Copy)]
pub(crate) enum Work {
    MeshCompute,
    MeshGraphics,
    TitleCompute,
    TitleIndirect,
    Clamp,
    Alias,
}

#[derive(Default)]
struct Totals {
    spans: [u64; KINDS],
    nanos: [u64; KINDS],
    lists: u64,
    capped: u64,
}

static TOTALS: Mutex<Totals> = Mutex::new(Totals { spans: [0; KINDS], nanos: [0; KINDS], lists: 0, capped: 0 });

struct Queries {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    frequency: u64,
}

impl Queries {
    fn new(host: &Host) -> Option<Self> {
        let mut heap = None;
        let mut readback = None;
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(PAIRS) * 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        // SAFETY: plain queries and creation of list-private timestamp storage.
        unsafe {
            let frequency = host.queue.GetTimestampFrequency().ok().filter(|&hz| hz != 0)?;
            host.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: PAIRS * 2, NodeMask: 0 },
                &mut heap,
            ).ok()?;
            host.device.CreateCommittedResource(
                &props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback,
            ).ok()?;
            Some(Self { heap: heap?, readback: readback?, frequency })
        }
    }
}

#[derive(Default)]
struct Recording {
    marks: Vec<Work>,
    capped: bool,
}

#[derive(Default)]
pub(super) struct Sample {
    queries: OnceLock<Option<Queries>>,
    recording: Mutex<Recording>,
    resolved: AtomicBool,
}

impl Sample {
    pub(super) fn pending(&self) -> bool {
        self.resolved.load(Relaxed)
    }

    pub(super) fn resolve(&self, list: &HostList) {
        let Some(Some(queries)) = self.queries.get() else { return };
        let state = self.recording.lock().unwrap_or_else(|e| e.into_inner());
        let count = state.marks.len() as u32 * 2;
        if count != 0 {
            // SAFETY: the sampled spans have ended and both query storage and
            // the readback resource live with this open list.
            unsafe {
                list.list.ResolveQueryData(&queries.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count, &queries.readback, 0);
            }
            self.resolved.store(true, Relaxed);
        }
    }

    pub(super) fn reset(&self) {
        if self.queries.get().is_some_and(Option::is_some) {
            let mut state = self.recording.lock().unwrap_or_else(|e| e.into_inner());
            state.marks.clear();
            state.capped = false;
            self.resolved.store(false, Relaxed);
        }
    }

    pub(super) fn read(&self) {
        if !self.pending() || !self.resolved.swap(false, Relaxed) {
            return;
        }
        let Some(Some(queries)) = self.queries.get() else { return };
        let state = self.recording.lock().unwrap_or_else(|e| e.into_inner());
        let mut mapped = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: state.marks.len() * 16 };
        let (mut nanos_by_work, mut spans) = ([0; KINDS], [0; KINDS]);
        // SAFETY: the caller has observed the submission's existing fence.
        // No list reset or GPU write can occur while this recording is read.
        unsafe {
            if queries.readback.Map(0, Some(&range), Some(&mut mapped)).is_err() {
                return;
            }
            if !mapped.is_null() {
                let stamps = std::slice::from_raw_parts(mapped.cast::<[u64; 2]>(), state.marks.len());
                for (&work, &[start, end]) in state.marks.iter().zip(stamps) {
                    let nanos = (u128::from(end.saturating_sub(start)) * 1_000_000_000 / u128::from(queries.frequency)) as u64;
                    nanos_by_work[work as usize] += nanos;
                    spans[work as usize] += 1;
                }
            }
            queries.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        if !mapped.is_null() {
            let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
            for kind in 0..KINDS {
                totals.nanos[kind] += nanos_by_work[kind];
                totals.spans[kind] += spans[kind];
            }
            totals.lists += 1;
            totals.capped += u64::from(state.capped);
        }
    }
}

pub(crate) struct Span<'a> {
    list: &'a HostList,
    heap: &'a ID3D12QueryHeap,
    end: u32,
}

impl Drop for Span<'_> {
    fn drop(&mut self) {
        // SAFETY: the list is still open and this span owns the end query.
        unsafe { self.list.list.EndQuery(self.heap, D3D12_QUERY_TYPE_TIMESTAMP, self.end) };
    }
}

impl Work {
    pub(crate) fn sample(self, list: &HostList) -> Option<Span<'_>> {
        if !crate::live_off!(crate::switch::LiveFlag::GpuWorkSample, "VICTORY_GPU_WORK_SAMPLE")
            || list.use_id().wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59 != 0
        {
            return None;
        }
        let queries = list.gpu_work.queries.get_or_init(|| Queries::new(super::host()?)).as_ref()?;
        let mut state = list.gpu_work.recording.lock().unwrap_or_else(|e| e.into_inner());
        let index = state.marks.len() as u32;
        if index == PAIRS {
            state.capped = true;
            return None;
        }
        state.marks.push(self);
        // SAFETY: the list is open and owns the query heap and this slot.
        unsafe { list.list.EndQuery(&queries.heap, D3D12_QUERY_TYPE_TIMESTAMP, index * 2) };
        Some(Span { list, heap: &queries.heap, end: index * 2 + 1 })
    }
}

pub(super) fn line() {
    let Totals { lists, capped, nanos, spans } = std::mem::take(&mut *TOTALS.lock().unwrap_or_else(|e| e.into_inner()));
    if lists == 0 {
        return;
    }
    let ms = nanos.map(|n| n as f64 / 1e6);
    tracing::info!(
        lists, capped,
        mesh_compute_ms = ms[0], mesh_graphics_ms = ms[1], title_compute_ms = ms[2],
        title_indirect_ms = ms[3], clamp_ms = ms[4], alias_ms = ms[5],
        mesh_compute_spans = spans[0], mesh_graphics_spans = spans[1], title_compute_spans = spans[2],
        title_indirect_spans = spans[3], clamp_spans = spans[4], alias_spans = spans[5],
        "GPU work sampled on completed lists"
    );
}
