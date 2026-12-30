//! Classic-compatible shader skip lists (`OLDWOLF_SKIP_FILE` / `VICTORY_SKIP_FILE`,
//! `OLDWOLF_SKIP_PIPELINES` / `VICTORY_SKIP_PIPELINES`).
//!
//! Uses 16-hex-char BLAKE3 shader prefixes (`u64`) and supports `#` comments,
//! `%0` (always skip), `%2`..`%15` (run 1 in N frames), and live `@ambient=` /
//! `@ambient_floor=` lines. Per-program [`SkipCache`] caches the resolved rule
//! against an atomic generation counter so hot-path draw/dispatch checks cost
//! one atomic load with no locks or allocations.

use std::{
    collections::HashMap,
    sync::{
        Once, OnceLock, RwLock,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
};

const POLICY_RUN: u8 = 0;
const POLICY_ALWAYS_SKIP: u8 = 1;

static SKIPS: RwLock<Option<HashMap<u64, u8>>> = RwLock::new(None);
static GENERATION: AtomicU32 = AtomicU32::new(0);
static SKIPPED_COMPUTE: AtomicU64 = AtomicU64::new(0);
static SKIPPED_GRAPHICS: AtomicU64 = AtomicU64::new(0);
/// Live menu groups: one bit per policy (`1` = always, `2..=15` = 1 in N).
/// A set bit turns that group off, so its shaders run again.
static OFF_MASK: AtomicU32 = AtomicU32::new(0);
static GROUP_COUNTS: [AtomicU32; 16] = [const { AtomicU32::new(0) }; 16];

/// Shaders per policy group in the current list (index = policy).
pub(crate) fn group_counts() -> [u32; 16] {
    std::array::from_fn(|i| GROUP_COUNTS[i].load(Ordering::Relaxed))
}

pub(crate) fn group_on(policy: u8) -> bool {
    OFF_MASK.load(Ordering::Relaxed) & (1u32 << (policy & 15)) == 0
}

/// `policy` 0 means every group.
pub(crate) fn set_group(policy: u8, on: bool) {
    let bits = if policy == 0 { 0xFFFE } else { 1u32 << (policy & 15) };
    if on {
        OFF_MASK.fetch_and(!bits, Ordering::Relaxed);
    } else {
        OFF_MASK.fetch_or(bits, Ordering::Relaxed);
    }
    let name = match policy {
        0 => "ALL".to_string(),
        POLICY_ALWAYS_SKIP => "ALWAYS".to_string(),
        n => format!("1_IN_{n}"),
    };
    println!(
        "oldwolf live switch | name=SKIP_GROUP_{name} value={} frame={}",
        u8::from(on),
        crate::live::frame()
    );
}

#[inline]
fn skip_live(policy: u8, frame: u64) -> bool {
    if policy != POLICY_RUN && OFF_MASK.load(Ordering::Relaxed) & (1u32 << (policy & 15)) != 0 {
        return false;
    }
    skip_for_policy(policy, frame)
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SKIP_LISTS").is_none_or(|v| v != "0"))
}

fn parse_hash_hex(hex: &str) -> Option<u64> {
    (hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
}

/// Extract 16-hex-char shader hashes from either a compute hash (`"39f0e9aeb156a61c"`)
/// or a graphics pipeline name (`"vs=25ebc92075b62822 ps=1cd9bc634417a981"`).
pub(crate) fn extract_program_hashes(name: &str) -> [Option<u64>; 2] {
    let mut out = [None, None];
    let mut count = 0usize;
    for part in name.split_whitespace() {
        let hex = part
            .strip_prefix("vs=")
            .or_else(|| part.strip_prefix("ps="))
            .or_else(|| part.strip_prefix("ms="))
            .or_else(|| part.strip_prefix("cs="))
            .unwrap_or(part);
        if let Some(h) = parse_hash_hex(hex) {
            if count < out.len() {
                out[count] = Some(h);
                count += 1;
            }
        }
    }
    out
}

/// Parse skip rules in Classic `rx580/skip/skip_*.txt` syntax.
/// Policy encoding: `1` = always skip (`%0`), `2..=15` = run 1 frame in N (`%N`).
pub(crate) fn parse_skip_hashes(text: &str) -> HashMap<u64, u8> {
    let mut all = HashMap::new();
    let mut policy = POLICY_ALWAYS_SKIP;
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') || line.starts_with('@') {
            continue;
        }
        if let Some(n) = line.strip_prefix('%') {
            policy = n
                .trim()
                .parse::<u8>()
                .ok()
                .filter(|n| (2..=15).contains(n))
                .unwrap_or(POLICY_ALWAYS_SKIP);
            continue;
        }
        for word in line.split(|c: char| !c.is_ascii_alphanumeric()) {
            if let Some(hash) = parse_hash_hex(word) {
                let entry = all.entry(hash).or_insert(policy);
                *entry = if *entry == POLICY_ALWAYS_SKIP || policy == POLICY_ALWAYS_SKIP {
                    POLICY_ALWAYS_SKIP
                } else {
                    (*entry).max(policy)
                };
            }
        }
    }
    all
}

fn ensure_initialized() -> u32 {
    if !enabled() {
        return 0;
    }
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let inline = std::env::var("OLDWOLF_SKIP_PIPELINES")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                std::env::var("VICTORY_SKIP_PIPELINES")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
            })
            .unwrap_or_default();
        let fixed = parse_skip_hashes(&inline);
        let file = std::env::var_os("OLDWOLF_SKIP_FILE")
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var_os("VICTORY_SKIP_FILE").filter(|v| !v.is_empty()));
        let apply = move |text: &str, source: &str| {
            let mut merged = fixed.clone();
            for (k, v) in parse_skip_hashes(text) {
                let entry = merged.entry(k).or_insert(v);
                *entry = if *entry == POLICY_ALWAYS_SKIP || v == POLICY_ALWAYS_SKIP {
                    POLICY_ALWAYS_SKIP
                } else {
                    (*entry).max(v)
                };
            }
            super::ambient::read_live(text);
            let mut counts = [0u32; 16];
            for &p in merged.values() {
                counts[usize::from(p & 15)] += 1;
            }
            for (slot, n) in GROUP_COUNTS.iter().zip(counts) {
                slot.store(n, Ordering::Relaxed);
            }
            let count = merged.len();
            *SKIPS.write().unwrap_or_else(|e| e.into_inner()) = Some(merged);
            let generation = GENERATION.fetch_add(1, Ordering::AcqRel) + 1;
            println!("oldwolf skip list | gen={generation} shaders={count} source={source}");
        };
        let Some(file) = file else {
            // Without any list a card spends an hour on ray tracing programs, or runs out of memory on them.
            if inline.trim().is_empty() {
                apply(include_str!("../../../../rx580/skip/default_rt_off.txt"), "built in, ray tracing off");
            } else {
                apply("", "env");
            }
            return;
        };
        let label = file.to_string_lossy().into_owned();
        let mut last = std::fs::read_to_string(&file).unwrap_or_default();
        apply(&last, &label);
        let _ = std::thread::Builder::new()
            .name("oldwolf-skips".into())
            .spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                let Ok(text) = std::fs::read_to_string(&file) else {
                    continue;
                };
                if text != last {
                    apply(&text, &label);
                    last = text;
                }
            });
    });
    GENERATION.load(Ordering::Acquire)
}

fn lookup_policy(hashes: [Option<u64>; 2]) -> u8 {
    let guard = SKIPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_ref() else {
        return POLICY_RUN;
    };
    let mut best = POLICY_RUN;
    for h in hashes.into_iter().flatten() {
        if let Some(&p) = map.get(&h) {
            if p == POLICY_ALWAYS_SKIP {
                return POLICY_ALWAYS_SKIP;
            }
            best = best.max(p);
        }
    }
    best
}

#[inline]
fn skip_for_policy(policy: u8, frame: u64) -> bool {
    match policy {
        POLICY_RUN => false,
        POLICY_ALWAYS_SKIP => true,
        every => !frame.is_multiple_of(u64::from(every)),
    }
}

/// Whether the list leaves the program `name` out in every frame.
pub(crate) fn always(name: &str) -> bool {
    ensure_initialized() != 0 && lookup_policy(extract_program_hashes(name)) == POLICY_ALWAYS_SKIP
}

/// Lock-free per-program skip cache.
pub(crate) struct SkipCache {
    hashes: [Option<u64>; 2],
    /// Low 32 bits = cached generation, next 8 bits = cached policy.
    packed: AtomicU64,
}

impl SkipCache {
    pub(crate) fn new(program_name: &str) -> Self {
        Self {
            hashes: extract_program_hashes(program_name),
            packed: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn should_skip(&self, frame: u64) -> bool {
        let generation = ensure_initialized();
        if generation == 0 {
            return false;
        }
        let cached = self.packed.load(Ordering::Relaxed);
        let policy = if (cached as u32) == generation {
            (cached >> 32) as u8
        } else {
            let p = lookup_policy(self.hashes);
            self.packed.store(u64::from(generation) | (u64::from(p) << 32), Ordering::Relaxed);
            p
        };
        skip_live(policy, frame)
    }
}

pub(crate) fn note_skipped(is_compute: bool, program_name: &str) {
    let counter = if is_compute {
        &SKIPPED_COMPUTE
    } else {
        &SKIPPED_GRAPHICS
    };
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || (n.is_power_of_two() && n >= 256) {
        let kind = if is_compute { "compute" } else { "graphics" };
        println!(
            "oldwolf skip list hit | kind={kind} program={program_name} total={n} compute_total={} graphics_total={}",
            SKIPPED_COMPUTE.load(Ordering::Relaxed),
            SKIPPED_GRAPHICS.load(Ordering::Relaxed),
        );
    }
}

pub(crate) fn totals() -> (u64, u64) {
    (
        SKIPPED_COMPUTE.load(Ordering::Relaxed),
        SKIPPED_GRAPHICS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_classic_skip_syntax_and_cadence() {
        let text = "\
# comment line
@ambient=1.0
%0
39f0e9aeb156a61c
f22a76fcb967ee59 # inline comment
%2
a3d1a26ad0c8c2cd
%4
39f0e9aeb156a61c
0123456789ABCDEF
";
        let map = parse_skip_hashes(text);
        // %0 wins over later %4 for the same hash.
        assert_eq!(map.get(&0x39f0e9aeb156a61c), Some(&POLICY_ALWAYS_SKIP));
        assert_eq!(map.get(&0xf22a76fcb967ee59), Some(&POLICY_ALWAYS_SKIP));
        assert_eq!(map.get(&0xa3d1a26ad0c8c2cd), Some(&2));
        assert_eq!(map.get(&0x0123456789abcdef), Some(&4));
        assert!(!skip_for_policy(POLICY_RUN, 3));
        assert!(skip_for_policy(POLICY_ALWAYS_SKIP, 0));
        assert!(!skip_for_policy(2, 0));
        assert!(skip_for_policy(2, 1));
        assert!(!skip_for_policy(2, 2));
        assert!(!skip_for_policy(4, 8));
        assert!(skip_for_policy(4, 9));
    }

    #[test]
    fn the_built_in_list_leaves_out_ray_resolves_and_keeps_what_a_frame_runs() {
        let list = parse_skip_hashes(include_str!("../../../../rx580/skip/default_rt_off.txt"));
        let always = |name: &str| list.get(&parse_hash_hex(name).unwrap()) == Some(&POLICY_ALWAYS_SKIP);
        // Sun shadow rays, and the first of the grey resolves.
        assert!(always("1250dc0656b3c091"));
        let grey: Vec<&str> = crate::ray_light::GREY_RESOLVES.lines().filter_map(|l| l.trim().get(..16)).collect();
        assert!(grey.len() > 300 && grey.into_iter().all(always));
        // Probes, cascades and skinning, seen in recorded frames.
        for name in ["190fbf0e", "39f0e9ae", "f133e35e", "20b78ee1", "a31407f7", "3592426e", "36f04a4e"] {
            let first = u64::from_str_radix(name, 16).unwrap();
            assert!(!list.keys().any(|k| k >> 32 == first), "{name}");
        }
    }

    #[test]
    fn skip_group_off_runs_the_shader() {
        assert!(skip_live(POLICY_ALWAYS_SKIP, 0));
        set_group(POLICY_ALWAYS_SKIP, false);
        assert!(!group_on(POLICY_ALWAYS_SKIP));
        assert!(!skip_live(POLICY_ALWAYS_SKIP, 0));
        assert!(skip_live(2, 1), "other groups keep skipping");
        set_group(0, false);
        assert!(!skip_live(2, 1));
        set_group(0, true);
        assert!(skip_live(POLICY_ALWAYS_SKIP, 0) && skip_live(2, 1));
    }

    #[test]
    fn extract_compute_and_graphics_hashes() {
        assert_eq!(
            extract_program_hashes("39f0e9aeb156a61c"),
            [Some(0x39f0e9aeb156a61c), None]
        );
        assert_eq!(
            extract_program_hashes("vs=25ebc92075b62822 ps=1cd9bc634417a981"),
            [Some(0x25ebc92075b62822), Some(0x1cd9bc634417a981)]
        );
        assert_eq!(
            extract_program_hashes("vs=b7a81f5b96f4ca93 ps=none"),
            [Some(0xb7a81f5b96f4ca93), None]
        );
    }
}
