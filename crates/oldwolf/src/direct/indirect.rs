//! The title's one-operation ExecuteIndirect signatures.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use ash::vk;

use crate::{com::Ref, memory::Buffer, record::Recording, signature::IndirectKind};

use super::{BufferView, Device, Resource};

#[derive(Clone)]
pub(super) struct Batch {
    pub(super) kind: IndirectKind,
    pub(super) stride: u32,
    pub(super) max: u32,
    pub(super) arguments: Ref<Resource>,
    pub(super) offset: u64,
    pub(super) count: Option<(Ref<Resource>, u64)>,
}

impl Batch {
    /// Where its arguments are, for `CORE2_REUSE_COUNT`.
    pub(super) fn note(&self, makeup: &mut super::core2::reuse::Makeup) {
        use super::core2::reuse::Of;
        makeup.add(Of::Program, (self.kind as u32, self.stride, self.max));
        makeup.memory(&self.arguments, self.offset);
        if let Some((count, offset)) = &self.count {
            makeup.memory(count, *offset);
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        u64::from(self.stride) * u64::from(self.max - 1) + u64::from(self.kind.bytes())
    }

    pub(super) fn check_layout(&self, device: &Device) -> Result<()> {
        let check = |resource: &Resource, offset: u64, len: u64| {
            std::ptr::eq(&*resource.device, device)
                && offset.is_multiple_of(4)
                && resource
                    .buffer_size()
                    .is_some_and(|size| offset.checked_add(len).is_some_and(|end| end <= size))
        };
        ensure!(self.max != 0, "empty indirect batch");
        ensure!(
            check(&self.arguments, self.offset, self.bytes()),
            "invalid {:?} indirect argument span",
            self.kind
        );
        if let Some((resource, offset)) = &self.count {
            ensure!(
                check(resource, *offset, 4),
                "invalid {:?} indirect count span",
                self.kind
            );
        }
        Ok(())
    }

    pub(super) fn resolve(&self) -> Result<Inputs> {
        Ok(Inputs {
            arguments: self.arguments.buffer_slice_for(self.offset, self.bytes(), "indirect arguments")?,
            count: self
                .count
                .as_ref()
                .map(|(resource, offset)| resource.buffer_slice_for(*offset, 4, "indirect count"))
                .transpose()?,
        })
    }
}

pub(super) struct Inputs {
    pub(super) arguments: BufferView,
    pub(super) count: Option<BufferView>,
}

impl Inputs {
    pub(super) fn reads(&self, recording: &mut Recording<'_>, guarded: bool) -> Result<()> {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let (stage, access) = if guarded {
            (S::COMPUTE_SHADER, A::SHADER_STORAGE_READ)
        } else {
            (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ)
        };
        recording.graphics_read(self.arguments.span(0, self.arguments.size)?, stage, access);
        if let Some(count) = &self.count {
            recording.graphics_read(count.span(0, 4)?, stage, access);
        }
        // SAFETY: the caller is recording the open native command buffer.
        unsafe { recording.flush_graphics_reads() };
        Ok(())
    }

    pub(super) fn count_address(&self) -> u64 {
        self.count
            .as_ref()
            .map_or(0, |view| view.backing.address + view.offset)
    }

    pub(super) fn raw_source(&self) -> Result<u64> {
        self.arguments
            .backing
            .address
            .checked_add(self.arguments.offset)
            .context("indirect device address overflow")
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Submission {
    pub(super) batch: u64,
    pub(super) lane: usize,
    pub(super) sequence: u64,
    pub(super) cut: &'static str,
}

/// The single argument/count snapshot for an ExecuteIndirect invocation.
/// Continuations can reuse it after a fence. A new invocation starts again
/// at the first recorded index, even when it repeats the same command list.
#[derive(Clone)]
pub(super) struct MeshSnapshot {
    pub(super) batch: Arc<Batch>,
    pub(super) staged: (Arc<Buffer>, u64),
    pub(super) last_index: Option<u32>,
    pub(super) source: ArgumentSource,
    pub(super) submission: Submission,
}

impl MeshSnapshot {
    pub(super) fn continues(&self, batch: &Arc<Batch>, first_index: u32) -> bool {
        Arc::ptr_eq(&self.batch, batch)
            && self.last_index.is_some_and(|last| last < first_index)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ArgumentSource {
    pub(super) address: u64,
    pub(super) guest: Option<u64>,
    pub(super) offset: u64,
    pub(super) copy: u64,
}

impl ArgumentSource {
    pub(super) fn new(buffer: &Buffer, offset: u64, guest: Option<u64>) -> Self {
        Self {
            address: buffer.address + offset,
            guest: guest.or_else(|| crate::copy_backing::cpu_address(buffer.copy_id).map(|base| base + offset)),
            offset,
            copy: buffer.copy_id,
        }
    }

    pub(super) fn at(self, bytes: u64) -> Self {
        Self {
            address: self.address + bytes,
            guest: self.guest.map(|guest| guest + bytes),
            offset: self.offset + bytes,
            copy: self.copy,
        }
    }
}
