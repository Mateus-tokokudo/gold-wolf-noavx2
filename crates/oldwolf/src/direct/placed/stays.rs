//! New bytes of a texture that are the ones it has (`COPY_AGAIN`).

use std::sync::atomic::Ordering;

use super::{Device, Texture, fingerprint_committed};

/// Loading writes 64 KiB at a time, so none of it lies between two of the places
/// [`Texture::spots`] looks at in one that is not larger.
const MOST: u64 = 15 * (64 << 10);

impl Texture {
    /// Something was put into the image it has now.
    pub(in crate::direct) fn has_picture(&self) -> bool {
        self.filled.load(Ordering::Acquire)
    }

    /// All of its bytes, for the check of [`Self::seems_the_same`]; 0 when they
    /// cannot be read.
    pub(in crate::direct) fn sum_of_all(&self) -> u64 {
        fingerprint_committed(self.address, self.source_bytes)
    }

    /// Whether the bytes it has now are taken for those of its last copy. Not
    /// for one the title may draw into piece by piece, as letters into their
    /// atlas, nor for one that is the same colour nearly everywhere.
    pub(in crate::direct) fn seems_the_same(&self) -> bool {
        self.source_bytes <= MOST && self.layout.desc.block > 1 && self.looks_the_same() && self.has_detail()
    }

    /// Whether half of the places looked at have more than one colour.
    fn has_detail(&self) -> bool {
        const SPOTS: u64 = 16;
        let last = self.source_bytes.saturating_sub(64);
        let detailed = (0..SPOTS).filter(|n| {
            let mut words = [0u8; 64];
            let at = last * n / (SPOTS - 1) / 64 * 64;
            let size = self.source_bytes.min(64) as usize;
            crate::copy_backing::read(self.address + at, &mut words[..size]).is_ok()
                && words[..size].chunks_exact(16).any(|block| *block != words[..16])
        });
        detailed.count() as u64 >= SPOTS / 2
    }

    /// The watches begin anew, as behind a copy, and the image stays as it is.
    /// False: it is to be copied.
    pub(in crate::direct) fn stays(&self, device: &Device) -> bool {
        if !self.by_watch.load(Ordering::Acquire) || self.again.load(Ordering::Acquire) || self.lost_its_watch() {
            return false;
        }
        let Some(watch) = self.core_source(device) else { return false };
        let Ok(publication) = crate::guest::watch_mapping_publication(self.address, self.source_bytes) else { return false };
        let revision = publication.load(Ordering::Acquire);
        // Not aside: what is written before the pages are read-only has to be seen
        // below, as there is no copy that comes later and has it.
        watch.detiled();
        if watch.abandoned() {
            return false;
        }
        if !self.looks_the_same() {
            self.again.store(true, Ordering::Release);
            return false;
        }
        *self.publication.lock().unwrap_or_else(|e| e.into_inner()) = Some((publication, revision));
        true
    }
}
