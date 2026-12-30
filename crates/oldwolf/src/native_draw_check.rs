//! Compare values before the list can be closed or handed to a recorder.
//! Store no borrowed handles across the call back into the title. Arena
//! offsets (pass/root IDs, vertex starts) only have meaning in their arena.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

macro_rules! fields {
    ($($name:ident: $ty:ty),+ $(,)?) => {
        #[derive(Default, Debug, PartialEq)]
        pub(crate) struct Record {
            pub(crate) layouts: [super::inputs::Table;4],
            $(pub(crate) $name: $ty),+
        }

        impl Record {
            fn compare(&self, old: &Self) {
                $(if self.$name != old.$name {
                    differences::$name.fetch_add(1, Relaxed);
                })+
                // What a difference looks like, for the first of each program.
                if self != old && samples_left(&old.name) {
                    let mut line = format!("oldwolf native draw differs | {} |", old.name);
                    $(if self.$name != old.$name {
                        let _ = write!(line, " {}: ours {:x?} title's {:x?};", stringify!($name), self.$name, old.$name);
                    })+
                    line.truncate(line.floor_char_boundary(900));
                    eprintln!("{line}");
                }
            }
        }

        #[allow(non_upper_case_globals)]
        mod differences {
            use super::*;
            $(pub(super) static $name: AtomicU64 = AtomicU64::new(0);)+

            pub(super) fn drain(out: &mut String) {
                $(let n = $name.swap(0, Relaxed);
                if n != 0 { let _ = write!(out, " {}={n}", stringify!($name)); })+
            }
        }
    };
}

/// One line for each program, 60 in a run.
fn samples_left(name: &str) -> bool {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let new = seen.len() < 60 && !seen.iter().any(|s| s == name);
    if new {
        seen.push(name.to_owned());
    }
    new
}

type BufferRange = (usize, u64, u64, u64);
fields! {
    name: String,
    list: usize, program: usize,
    barrier: Option<crate::direct::sync_scope::SyncScope>,
    colors: Vec<usize>, depth: Option<usize>, has_depth: bool,
    viewport: [u32; 6], vk_viewport: [u32; 6],
    raw_scissor: [i32; 4], scissor: [i64; 4], extent: [u32; 2],
    depth_bounds: [u32; 2], blend_factor: [u32; 4], stencil_ref: u32,
    heaps: [u64; 2], topology: i32,
    signature: Option<usize>, root_kinds: Vec<u8>, tables: Vec<(usize, Vec<[u32;3]>)>,
    addresses: Vec<(usize, u64)>, constants: Vec<(usize, u64, Vec<u32>)>,
    vertices: Vec<(u64, BufferRange, u64)>, index: Option<(BufferRange, i32)>,
    indexed: bool, count: u32, instances: u32, first: u32, base: i32, instance: u32,
    launch: u8, groups: u32,
    argument_buffer: usize, argument_offset: u64, max_draws: u32, counted: bool,
}

static COMPARED: AtomicU64 = AtomicU64::new(0);
static MISSING: AtomicU64 = AtomicU64::new(0);
static EXTRA: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

enum Pending {
    Empty,
    Waiting(Box<Record>),
    Seen,
}
thread_local! {
    static PENDING: Cell<Pending> = const { Cell::new(Pending::Empty) };
}

/// A nested call (even one that falls back) never consumes its parent's draw.
pub(super) fn with_original(expected: Option<Box<Record>>, original: impl FnOnce()) {
    PENDING.with(|slot| {
        let saved = slot.replace(expected.map_or(Pending::Empty, Pending::Waiting));
        original();
        if matches!(slot.replace(saved), Pending::Waiting(_)) {
            MISSING.fetch_add(1, Relaxed);
        }
    });
}

/// Called only from the old path, while the list lock still protects the draw.
pub(crate) fn observe(record: impl FnOnce(&[super::inputs::Table; 4]) -> Record) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        PENDING.with(|slot| match slot.replace(Pending::Seen) {
            Pending::Empty => slot.set(Pending::Empty),
            Pending::Waiting(expected) => {
                expected.compare(&record(&expected.layouts));
                COMPARED.fetch_add(1, Relaxed);
            }
            Pending::Seen => {
                EXTRA.fetch_add(1, Relaxed);
            }
        });
    }))
    .is_err()
    {
        FAILED.fetch_add(1, Relaxed);
    }
}

pub(super) fn report() -> String {
    let mut out = format!(
        "compared={} missing={} extra={} failed={} diff=[",
        COMPARED.swap(0, Relaxed),
        MISSING.swap(0, Relaxed),
        EXTRA.swap(0, Relaxed),
        FAILED.swap(0, Relaxed)
    );
    differences::drain(&mut out);
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nested_fallback_cannot_steal_the_comparison() {
        let expected = Record {
            groups: 7,
            ..Record::default()
        };
        let mut originals = 0;
        with_original(Some(Box::new(expected)), || {
            originals += 1;
            with_original(None, || observe(|_| Record::default()));
            observe(|_| Record {
                groups: 9,
                ..Record::default()
            });
        });
        assert_eq!(originals, 1);
        assert_eq!(
            report(),
            "compared=1 missing=0 extra=0 failed=0 diff=[ groups=1]"
        );
        with_original(Some(Box::default()), || {});
        assert!(report().contains("missing=1"));
    }
}
