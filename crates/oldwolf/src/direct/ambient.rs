//! Vulkan RT-off indirect lighting stand-in (`OLDWOLF_AMBIENT` / `VICTORY_AMBIENT`,
//! `OLDWOLF_AMBIENT_FLOOR` / `VICTORY_AMBIENT_FLOOR`).
//!
//! Mirrors Classic's output contract after `CS_CacheScreenSpaceRadiance`,
//! `CS_ScreenProbes_TemporalResolve*`, and `CS_AccumulateLocalLightInscatteringVolume`
//! so RT / screen-probe skip lists can run on RX 580 without dark interiors or
//! corrupted probe blocks.

use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result};
use ash::vk;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

use super::{Device, descriptors};

const KEEP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_keep.spv"));
const MEAN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_mean.spv"));
const PLACE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_place.spv"));
const REMEMBER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_remember.spv"));
const GATHER_FAST_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_gather_fast.spv"));
const RAISE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_raise.spv"));
const CLEAR_AIR_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_clear_air.spv"));
const CACHE_INTERIOR_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_cache_interior.spv"));
const CLAMP_GLOSS_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_clamp_gloss.spv"));

const NEAR_ROOM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_near_room.spv"));
const HOLD_SPARKS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_ambient_hold_sparks.spv"));
const CELLS: u64 = 64 * 36;
/// Directions in the world whose light is remembered (`AMBIENT_MEMORY`).
const SEEN: u64 = 16 * 16;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 2 * SEEN) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;
/// 160x90 (depth, share of indoor pixels) and one entry that says it is filled.
const INTERIOR_BYTES: u64 = (160 * 90 + 1) * 8;
const SET_RING: usize = 64;

/// Root table `(param_index, dword_offset)` matching the title's compute root layout.
const LIGHT: (usize, u32) = (1, 176);
const LIGHT_CB: (usize, u32) = (1, 184);
pub(super) const DEPTH: (usize, u32) = (0, 688);
pub(super) const DEPTH_LEGACY: (usize, u32) = (0, 464);
const RADIANCE: (usize, u32) = (1, 16);
const AIR: (usize, u32) = (1, 32);
/// What rough surfaces reflect, next to the diffuse light of the same program.
const ROUGH: (usize, u32) = (1, 160);
const ROUGH_CB: (usize, u32) = (1, 168);
/// The smoothed reflections of opaque surfaces and the depth that goes with them.
const REFLECTED: [(usize, u32); 2] = [(1, 128), (1, 144)];
const REFLECT_DEPTH: (usize, u32) = (0, 752);
/// The atlas with the light of the particles.
const SPARKS: (usize, u32) = (1, 104);

/// Depth is this over the distance ahead, if the camera does not say ([`near_plane`]).
pub(super) const NEAR_PLANE: f32 = 0.1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    Resolve { cb: bool },
    Radiance,
    Air,
    /// `CS_TemporalResolve2_Opaque*`: reflections of smooth opaque surfaces.
    Reflect,
    /// `ptfx_CS_lightAtlas_*Sprite`: the light of particles, about 13 times a frame.
    Sparks,
}

// Known 16-hex BLAKE3 prefixes from both the original shader archive containers
// and the stripped native slot-67 compute containers (which omit ASCII names).
const RESOLVE_HASHES: &[u64] = &[
    // Archive containers
    0x2fc5_d11e_ce80_c884, // CS_ScreenProbes_TemporalResolve_a911b49c
    0x34fb_51b8_a031_2e82, // CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c
    0x5053_352a_c437_0ca1, // CS_ScreenProbes_TemporalResolve_757be8ff
    0x2bed_88a0_3a2f_5558, // CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_757be8ff
    // Stripped slot-67 native containers (verified by exact table_uses signature)
    0xf4d0_a71a_9a61_ea3f,
    0x7dc3_d9d5_da33_c639,
    0xe1e8_909e_3746_16de,
    0x63d0_8f54_13fb_a677,
];

const RESOLVE_CB_HASHES: &[u64] = &[
    // Archive containers
    0xcf76_6305_7382_2d04, // CS_ScreenProbes_TemporalResolve_CB_a1c765aa
    0x3b4f_6eb5_edb7_9848, // CS_ScreenProbes_TemporalResolve_CB_ReflectiveCaustics_a1c765aa
    // Stripped slot-67 native containers (verified by exact table_uses signature)
    0xa103_098c_8458_9f85,
    0x5647_4ac0_a598_4e7e,
];

const RADIANCE_HASHES: &[u64] = &[
    0xe6d8_226a_6870_f577, // CS_CacheScreenSpaceRadiance_eed2fc35 (archive)
    0x6f72_62eb_df2b_5bb3, // CS_CacheScreenSpaceRadiance (stripped slot-67)
];

const AIR_HASHES: &[u64] = &[
    0xb7de_1a80_5fbb_ac3c, // CS_AccumulateLocalLightInscatteringVolume_7e2f5eef (archive)
    0xd5e7_b2ac_bbd7_94e7, // CS_AccumulateLocalLightInscatteringVolume (stripped slot-67)
];

const REFLECT_HASHES: &[u64] = &[
    0x7188_3e40_620a_567a, // CS_TemporalResolve2_Opaque_FrameStatistics_357e0818 (archive)
    0x9806_f617_855b_4a97, // the same, stripped (all 24 table uses equal)
];

const SPARKS_HASHES: &[u64] = &[
    0x2561_af95_77c4_7289, // ptfx_CS_lightAtlas_Sprite_7939318e
    0xcabb_8759_9722_e59a, // ptfx_CS_lightAtlas_NonLocalLights_Sprite_7939318e
];

fn hash_match_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_AMBIENT_HASH_MATCH").is_none_or(|v| v != "0"))
}

fn parse_hash_hex(hex: &str) -> Option<u64> {
    (hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
}

pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve_CB") {
        Some(Role::Resolve { cb: true })
    } else if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve { cb: false })
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if has(b"CS_TemporalResolve2_Opaque") {
        Some(Role::Reflect)
    } else {
        None
    }
}

pub(crate) fn role_by_hash(hash_hex: &str) -> Option<Role> {
    let h = parse_hash_hex(hash_hex)?;
    if RESOLVE_CB_HASHES.contains(&h) {
        Some(Role::Resolve { cb: true })
    } else if RESOLVE_HASHES.contains(&h) {
        Some(Role::Resolve { cb: false })
    } else if RADIANCE_HASHES.contains(&h) {
        Some(Role::Radiance)
    } else if AIR_HASHES.contains(&h) {
        Some(Role::Air)
    } else if REFLECT_HASHES.contains(&h) {
        Some(Role::Reflect)
    } else if SPARKS_HASHES.contains(&h) {
        Some(Role::Sparks)
    } else {
        None
    }
}

pub(crate) fn role_for(container: &[u8], hash_hex: &str) -> Option<Role> {
    role(container).or_else(|| hash_match_enabled().then(|| role_by_hash(hash_hex)).flatten())
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse_mode(raw: &str) -> Mode {
    let s = raw.trim();
    let num = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match s.strip_prefix("constant:") {
        Some(level) => num(level).map_or(Mode::Off, Mode::Constant),
        None => num(s).map_or(Mode::Off, Mode::Estimate),
    }
}

fn env_first(primary: &str, fallback: &str) -> Option<String> {
    std::env::var(primary)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| std::env::var(fallback).ok().filter(|v| !v.trim().is_empty()))
}

static LIVE_LEVEL: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());
static LIVE_FLOOR: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());
static LIVE_GLOSS: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());
static LIVE_AIR: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());
static HITS_REFLECT: AtomicU64 = AtomicU64::new(0);
static HITS_SPARKS: AtomicU64 = AtomicU64::new(0);
static HITS_RESOLVE: AtomicU64 = AtomicU64::new(0);
static HITS_RADIANCE: AtomicU64 = AtomicU64::new(0);
static HITS_AIR: AtomicU64 = AtomicU64::new(0);
static CAPTURE_MISS_LOGGED: AtomicU32 = AtomicU32::new(0);
static REJECT_LOGGED: AtomicU32 = AtomicU32::new(0);

pub(crate) fn hit_totals() -> (u64, u64, u64) {
    (
        HITS_RESOLVE.load(Ordering::Relaxed),
        HITS_RADIANCE.load(Ordering::Relaxed),
        HITS_AIR.load(Ordering::Relaxed),
    )
}

fn live_f32(slot: &AtomicU32) -> Option<f32> {
    let v = f32::from_bits(slot.load(Ordering::Relaxed));
    v.is_finite().then_some(v)
}

pub(crate) fn read_live(text: &str) {
    let parse_attr = |name: &str| {
        text.lines()
            .find_map(|l| l.trim().strip_prefix('@')?.strip_prefix(name)?.strip_prefix('='))?
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && (0.0..=8.0).contains(v))
    };
    LIVE_LEVEL.store(parse_attr("ambient").unwrap_or(f32::NAN).to_bits(), Ordering::Relaxed);
    LIVE_FLOOR.store(parse_attr("ambient_floor").unwrap_or(f32::NAN).to_bits(), Ordering::Relaxed);
    LIVE_GLOSS.store(parse_attr("gloss").unwrap_or(f32::NAN).to_bits(), Ordering::Relaxed);
    LIVE_AIR.store(parse_attr("air").unwrap_or(f32::NAN).to_bits(), Ordering::Relaxed);
}

fn mode() -> Mode {
    static BASE: OnceLock<Mode> = OnceLock::new();
    let base = *BASE.get_or_init(|| {
        let raw = env_first("OLDWOLF_AMBIENT", "VICTORY_AMBIENT").unwrap_or_default();
        parse_mode(&raw)
    });
    match (base, live_f32(&LIVE_LEVEL)) {
        (Mode::Estimate(_), Some(level)) if level > 0.0 => Mode::Estimate(level),
        (Mode::Estimate(_), Some(_)) => Mode::Off,
        _ => base,
    }
    .scaled(crate::live::int(crate::live::Id::LookAmbient) as f32 / 100.0)
}

impl Mode {
    /// The same light times `by` (the menu's row).
    fn scaled(self, by: f32) -> Self {
        match self {
            Mode::Off => Mode::Off,
            _ if by <= 0.0 => Mode::Off,
            Mode::Estimate(level) => Mode::Estimate(level * by),
            Mode::Constant(level) => Mode::Constant(level * by),
        }
    }
}

/// The light itself, or what takes its measure of the room: `@air` goes on when
/// `@ambient` is 0. `@gloss` does not: without our light the shine of the sky is
/// all the light a room has, and what we take away leaves it black.
fn wanted() -> bool {
    wanted_for(mode(), air_cap())
}

fn wanted_for(mode: Mode, air: f32) -> bool {
    mode != Mode::Off || air > 0.0
}

/// `OLDWOLF_GLOSS=1`, live `@gloss=0|1` in the skip file (off): indoor surfaces
/// reflect no more light than the room has. Without ray tracing every reflection
/// ray misses, and floors and glass in a shop show the bright sky.
fn gloss_on() -> bool {
    static BASE: OnceLock<bool> = OnceLock::new();
    let base = *BASE.get_or_init(|| std::env::var_os("OLDWOLF_GLOSS").is_some_and(|v| v == "1"));
    live_f32(&LIVE_GLOSS).map_or(base, |v| v > 0.0) && mode() != Mode::Off
}

fn floor_level() -> f32 {
    static BASE: OnceLock<f32> = OnceLock::new();
    let base = *BASE.get_or_init(|| {
        env_first("OLDWOLF_AMBIENT_FLOOR", "VICTORY_AMBIENT_FLOOR")
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.04)
    });
    live_f32(&LIVE_FLOOR).unwrap_or(base)
}

/// `OLDWOLF_AMBIENT_AIR=<cap>`, live `@air=<cap>` in the skip file (0 = off):
/// in a room, fog carries at most `cap` times the light that is seen there.
fn air_cap() -> f32 {
    static BASE: OnceLock<f32> = OnceLock::new();
    let base = *BASE.get_or_init(|| {
        env_first("OLDWOLF_AMBIENT_AIR", "VICTORY_AMBIENT_AIR")
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
    });
    live_f32(&LIVE_AIR).unwrap_or(base).max(0.0)
}

/// The most `raise` leaves of the title's own light, times ours (`level` of the
/// light seen in the room). 4 alone follows `LOOK_AMBIENT` down: at 5 the title's
/// light ends at a fifth of the room's, and a room that lives on it is black.
/// `own`: `LOOK_AMBIENT_OWN`, percent of the room's light whatever `level` is.
fn most_of_own(level: f32, own: i32) -> f32 {
    if own <= 0 || level <= 0.0 { 4.0 } else { (own as f32 / 100.0 / level).max(4.0) }
}

/// What particles get at most, times the light of the room and of the picture (0: not held).
fn sparks_caps() -> [f32; 2] {
    use crate::live::{Id, int};
    [Id::SparksRoom, Id::SparksOpen].map(|id| int(id).max(0) as f32 / 100.0)
}

/// What a command is to the light of particles, for [`sparks_go_on`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Next {
    /// Writes it ([`Role::Sparks`]).
    Sparks,
    /// Other compute work and barriers, which do not draw with it.
    Compute,
    Other,
}

impl Next {
    pub(super) fn of(command: &super::Command) -> Self {
        match command {
            super::Command::NativeDispatch(dispatch) if dispatch.lights_particles() => Self::Sparks,
            super::Command::NativeDispatch(_) | super::Command::PipelineSync(_) => Self::Compute,
            _ => Self::Other,
        }
    }
}

/// Whether the light of particles is not complete yet, by the commands behind
/// one that writes it. It is held once, after the last of them. How many there
/// were in the frame before does not say which that is: while driving the
/// number falls as often as it rises, and segments are recorded side by side.
pub(super) fn sparks_go_on(behind: impl IntoIterator<Item = Next>) -> bool {
    behind.into_iter().find(|next| *next != Next::Compute) == Some(Next::Sparks)
}

fn shade_params() -> [f32; 2] {
    static BASE: OnceLock<[f32; 2]> = OnceLock::new();
    *BASE.get_or_init(|| {
        let mut out = [1.0f32, 0.6f32];
        if let Some(raw) = env_first("OLDWOLF_AMBIENT_SHADE", "VICTORY_AMBIENT_SHADE") {
            for (dst, part) in out.iter_mut().zip(raw.split(',')) {
                if let Ok(v) = part.trim().parse::<f32>()
                    && v.is_finite()
                {
                    *dst = v;
                }
            }
        }
        out
    })
}

#[derive(Clone, Copy)]
pub(super) struct BindingHandles {
    pub(super) role: Role,
    pub(super) image: u64,
    pub(super) depth: Option<u64>,
    pub(super) depth_fallback: Option<u64>,
    /// Only with `gloss_on`, rough surfaces' reflections; for [`Role::Reflect`] the second target.
    pub(super) gloss: Option<u64>,
    /// The constants with the camera, the first of the resolve's second table.
    pub(super) camera: Option<u64>,
}

/// Bytes of those constants up to the camera's end.
const CAMERA_BYTES: usize = 0x34;
/// Where right, up and ahead lie in them: three rows for the world's x, y and
/// z, as both kinds of the resolve multiply them (7dc3d9d5, a103098c).
const CAMERA_AT: [[usize; 3]; 3] = [[0x10, 0x1C, 0x28], [0x14, 0x20, 0x2C], [0x18, 0x24, 0x30]];

/// The camera out of them as the title's resolve reads it: what a pixel's place
/// (-1 to 1, up positive) is multiplied with for the world's direction to it,
/// right, up and ahead. `None` if this is no camera.
pub(super) fn camera(bytes: &[u8]) -> Option<[[f32; 3]; 3]> {
    let at = |o: usize| Some(f32::from_le_bytes(bytes.get(o..o + 4)?.try_into().ok()?));
    let mut c = [[0.0; 3]; 3];
    for (row, places) in c.iter_mut().zip(CAMERA_AT) {
        for (v, o) in row.iter_mut().zip(places) {
            *v = at(o)?;
        }
    }
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let [right, up, ahead] = c;
    let [r, u, a] = [right, up, ahead].map(|v| dot(v, v).sqrt());
    let across = |x: f32, y: f32, d: f32| (d / (x * y)).abs() < 0.05;
    ((0.02..8.0).contains(&r)
        && (0.02..8.0).contains(&u)
        && (0.9..1.1).contains(&a)
        && across(r, u, dot(right, up))
        && across(r, a, dot(right, ahead))
        && across(u, a, dot(up, ahead)))
    .then_some(c)
}

/// What depth is over the distance ahead, out of the same constants: the title
/// has minus that at 0x08, 0.05 or 0.15 by the scene.
pub(super) fn near_plane(bytes: &[u8]) -> Option<f32> {
    let v = -f32::from_le_bytes(bytes.get(8..12)?.try_into().ok()?);
    (0.001..10.0).contains(&v).then_some(v)
}

impl BindingHandles {
    pub(super) fn capture(role: Role, root: &super::root::Bound) -> Option<Self> {
        if !wanted() {
            return None;
        }
        let handle_at = |(slot, dword_offset): (usize, u32)| -> Option<u64> {
            let base = root.table_at(slot)?;
            base.checked_add(u64::from(dword_offset) * 4)
        };
        let result = match role {
            Role::Resolve { cb } => handle_at(if cb { LIGHT_CB } else { LIGHT }).map(|image| Self {
                role,
                image,
                depth: handle_at(DEPTH),
                depth_fallback: handle_at(DEPTH_LEGACY),
                gloss: gloss_on().then(|| handle_at(if cb { ROUGH_CB } else { ROUGH })).flatten(),
                camera: root.table_at(1),
            }),
            Role::Reflect if !gloss_on() => return None,
            Role::Reflect => handle_at(REFLECTED[0]).map(|image| Self {
                role,
                image,
                depth: handle_at(REFLECT_DEPTH),
                depth_fallback: None,
                gloss: handle_at(REFLECTED[1]),
                camera: None,
            }),
            Role::Sparks if sparks_caps() == [0.0; 2] => return None,
            Role::Sparks => handle_at(SPARKS).map(|image| Self {
                role,
                image,
                depth: None,
                depth_fallback: None,
                gloss: None,
                camera: None,
            }),
            Role::Radiance => handle_at(RADIANCE).map(|image| Self {
                role,
                image,
                depth: None,
                depth_fallback: None,
                gloss: None,
                camera: None,
            }),
            Role::Air => (air_cap() > 0.0)
                .then(|| {
                    handle_at(AIR).map(|image| Self {
                        role,
                        image,
                        depth: None,
                        depth_fallback: None,
                        gloss: None,
                        camera: None,
                    })
                })
                .flatten(),
        };
        if result.is_none()
            && !matches!(role, Role::Air if air_cap() <= 0.0)
            && CAPTURE_MISS_LOGGED.fetch_add(1, Ordering::Relaxed) < 4
        {
            eprintln!(
                "oldwolf ambient capture miss | role={role:?} table0={:#x?} table1={:#x?}",
                root.table_at(0),
                root.table_at(1),
            );
        }
        result
    }

    pub(super) fn add_reads(&self, reads: &mut impl Extend<u64>) {
        reads.extend(
            std::iter::once(self.image)
                .chain(self.depth)
                .chain(self.depth_fallback)
                .chain(self.gloss),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    level: f32,
    constant_val: f32,
    strength: f32,
    radius: f32,
    near_plane: f32,
    tan_y: f32,
    width: u32,
    height: u32,
    follow: f32,
    most: f32,
    air: f32,
    flags: u32,
    jump: f32,
    fresh: f32,
    dt: f32,
    least: f32,
    cells_bda: u64,
    points_bda: u64,
    interior_bda: u64,
    camera: [[f32; 3]; 3],
    memory: f32,
}

const _: () = assert!(std::mem::size_of::<PushConstants>() == 128);

pub(super) struct AmbientState {
    pass: OnceLock<std::result::Result<AmbientPass, String>>,
    kept: AtomicBool,
    /// The map of indoor pixels has been made at least once.
    interior: AtomicBool,
    /// When that was, in ms since `epoch_start`.
    interior_ms: AtomicU64,
    initialized: AtomicBool,
    last_radiance_ms: AtomicU64,
    last_dt_bits: AtomicU32,
    /// The last camera there was, and how often none was found.
    camera: Mutex<Option<[[f32; 3]; 3]>>,
    no_camera: AtomicU64,
    /// The bits of the last near plane read.
    near: AtomicU32,
    epoch_start: Instant,
    logged: AtomicU32,
}

impl Default for AmbientState {
    fn default() -> Self {
        Self {
            pass: OnceLock::new(),
            kept: AtomicBool::new(false),
            interior: AtomicBool::new(false),
            interior_ms: AtomicU64::new(0),
            initialized: AtomicBool::new(false),
            last_radiance_ms: AtomicU64::new(0),
            last_dt_bits: AtomicU32::new(33.0f32.to_bits()),
            camera: Mutex::new(None),
            no_camera: AtomicU64::new(0),
            near: AtomicU32::new(NEAR_PLANE.to_bits()),
            epoch_start: Instant::now(),
            logged: AtomicU32::new(0),
        }
    }
}

struct AmbientPass {
    gpu: Arc<Gpu>,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    cursor: AtomicUsize,
    keep: vk::Pipeline,
    mean: vk::Pipeline,
    place: vk::Pipeline,
    remember: vk::Pipeline,
    gather_fast: vk::Pipeline,
    raise: vk::Pipeline,
    clear_air: vk::Pipeline,
    cache_interior: vk::Pipeline,
    clamp_gloss: vk::Pipeline,
    near_room: vk::Pipeline,
    hold_sparks: vk::Pipeline,
    cells: Buffer,
    points: Buffer,
    interior: Buffer,
    /// The mean light of the screen, copied out for the log: a frame or more old.
    light: Buffer,
}

impl Drop for AmbientPass {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            for p in [self.keep, self.mean, self.place, self.remember, self.gather_fast, self.raise, self.clear_air, self.cache_interior, self.clamp_gloss, self.near_room, self.hold_sparks] {
                d.destroy_pipeline(p, None);
            }
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

pub(super) fn compile_spv(device: &ash::Device, layout: vk::PipelineLayout, bytes: &[u8], entry: &std::ffi::CStr) -> Result<vk::Pipeline> {
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
    };
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let created = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
    unsafe { device.destroy_shader_module(module, None) };
    let pipelines = created.map_err(|(_, e)| e)?;
    Ok(pipelines[0])
}

impl AmbientPass {
    fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let d = &gpu.device;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<PushConstants>() as u32)];
        let set_layouts = [set_layout];
        let pipeline_layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )?
        };
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count((SET_RING * 2) as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count((SET_RING * 3) as u32),
        ];
        let pool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(SET_RING as u32)
                    .pool_sizes(&sizes),
                None,
            )?
        };
        let alloc_layouts = vec![set_layout; SET_RING];
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&alloc_layouts),
            )?
        };
        let cells = Buffer::new(gpu, CELL_BYTES, Placement::Local)
            .context("allocate ambient cells buffer")?;
        let light = Buffer::new(gpu, 16, Placement::Mapped).context("allocate ambient light buffer")?;
        let points = Buffer::new(gpu, POINT_BYTES, Placement::Local)
            .context("allocate ambient points buffer")?;
        let interior = Buffer::new(gpu, INTERIOR_BYTES, Placement::Local)
            .context("allocate ambient interior buffer")?;
        let keep = compile_spv(d, pipeline_layout, KEEP_SPV, c"keep")?;
        let mean = compile_spv(d, pipeline_layout, MEAN_SPV, c"mean")?;
        let place = compile_spv(d, pipeline_layout, PLACE_SPV, c"place")?;
        let remember = compile_spv(d, pipeline_layout, REMEMBER_SPV, c"remember")?;
        let gather_fast = compile_spv(d, pipeline_layout, GATHER_FAST_SPV, c"gather_fast")?;
        let raise = compile_spv(d, pipeline_layout, RAISE_SPV, c"raise")?;
        let clear_air = compile_spv(d, pipeline_layout, CLEAR_AIR_SPV, c"clear_air")?;
        let cache_interior = compile_spv(d, pipeline_layout, CACHE_INTERIOR_SPV, c"cache_interior")?;
        let clamp_gloss = compile_spv(d, pipeline_layout, CLAMP_GLOSS_SPV, c"clamp_gloss")?;
        let near_room = compile_spv(d, pipeline_layout, NEAR_ROOM_SPV, c"near_room")?;
        let hold_sparks = compile_spv(d, pipeline_layout, HOLD_SPARKS_SPV, c"hold_sparks")?;
        Ok(Self {
            gpu: gpu.clone(),
            set_layout,
            pipeline_layout,
            pool,
            sets,
            cursor: AtomicUsize::new(0),
            keep,
            mean,
            place,
            remember,
            gather_fast,
            raise,
            clear_air,
            cache_interior,
            clamp_gloss,
            near_room,
            hold_sparks,
            cells,
            light,
            points,
            interior,
        })
    }

    fn next_set(&self) -> vk::DescriptorSet {
        let i = self.cursor.fetch_add(1, Ordering::Relaxed) % self.sets.len();
        self.sets[i]
    }
}

pub(super) fn compute_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER | S::TRANSFER)
        .src_access_mask(crate::gpu::SHADER_WRITES | A::TRANSFER_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_READ | A::SHADER_STORAGE_WRITE)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

impl AmbientState {
    fn frame_ms(&self, role: Role) -> f32 {
        if role != Role::Radiance {
            return f32::from_bits(self.last_dt_bits.load(Ordering::Relaxed));
        }
        let now = self.epoch_start.elapsed().as_millis() as u64;
        let prev = self.last_radiance_ms.swap(now, Ordering::Relaxed);
        let dt = match now.saturating_sub(prev) {
            0 => 1.0,
            d if prev == 0 || d > 1000 => 33.0,
            d => d as f32,
        };
        self.last_dt_bits.store(dt.to_bits(), Ordering::Relaxed);
        dt
    }

    /// The camera of this resolve; the last one if its constants cannot be read.
    fn camera(&self, device: &Device, at: Option<u64>) -> Option<[[f32; 3]; 3]> {
        // Not `device.views`: with lazy tables only the title's own hold it.
        let slot = at.and_then(|at| descriptors::slot_at(device, at));
        let mut read = Vec::new();
        let (now, why) = match slot {
            Some(descriptors::Slot::Constant { address, size } | descriptors::Slot::Plain { address, size, .. })
                if size as usize >= CAMERA_BYTES =>
            {
                let bytes = super::net_diag::title_bytes(address, CAMERA_BYTES);
                if camera(&bytes).is_some() && let Some(near) = near_plane(&bytes) {
                    self.near.store(near.to_bits(), Ordering::Relaxed);
                }
                read.extend(bytes.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])));
                (camera(&bytes), if bytes.len() < CAMERA_BYTES { "not readable" } else { "not a camera" })
            }
            Some(descriptors::Slot::Constant { .. } | descriptors::Slot::Plain { .. }) => (None, "too short"),
            Some(_) => (None, "no constants there"),
            None => (None, "an empty place"),
        };
        if now.is_none() && self.no_camera.fetch_add(1, Ordering::Relaxed) == 0 {
            eprintln!("oldwolf ambient camera | none: {why}, table {at:x?} {read:?}");
        }
        let mut last = self.camera.lock().unwrap_or_else(|e| e.into_inner());
        *last = now.or(*last);
        *last
    }

    /// The card's address of the map of indoor pixels, if it is of a picture
    /// not long ago.
    pub(super) fn interior_map(&self) -> Option<u64> {
        if !self.interior.load(Ordering::Acquire) {
            return None;
        }
        let age = (self.epoch_start.elapsed().as_millis() as u64).saturating_sub(self.interior_ms.load(Ordering::Relaxed));
        let pass = self.pass.get()?.as_ref().ok()?;
        (age < 1500).then_some(pass.interior.address)
    }

    /// `sparks_follow`: see [`sparks_go_on`], for [`Role::Sparks`] alone.
    pub(super) unsafe fn record_after(
        &self,
        device: &Device,
        cmd: vk::CommandBuffer,
        bindings: BindingHandles,
        batch_images: Option<&descriptors::BatchImages>,
        sparks_follow: bool,
    ) {
        let mode = mode();
        if !wanted_for(mode, air_cap()) {
            return;
        }
        let (level, constant_val) = match mode {
            // The room is measured, and no light is added.
            Mode::Off => (0.0, 0.0),
            Mode::Estimate(v) => (v, 0.0),
            Mode::Constant(v) => (0.0, v),
        };
        if bindings.role == Role::Air && (constant_val > 0.0 || air_cap() == 0.0) {
            return;
        }
        if bindings.role == Role::Reflect && (constant_val > 0.0 || !self.interior.load(Ordering::Acquire)) {
            return;
        }
        if bindings.role == Role::Sparks
            && (sparks_follow || constant_val > 0.0 || !self.kept.load(Ordering::Acquire))
        {
            return;
        }
        let lookup_view = |at: u64| -> Option<Arc<descriptors::View>> {
            if let Some(map) = batch_images {
                return map.views.get(&at).cloned();
            }
            match descriptors::slot_at(device, at) {
                Some(descriptors::Slot::Image(v)) => Some(v),
                _ => None,
            }
        };
        let Some(image_view) = lookup_view(bindings.image) else {
            if REJECT_LOGGED.fetch_add(1, Ordering::Relaxed) < 6 {
                eprintln!(
                    "oldwolf ambient skip | role={:?} reason=no_image_view handle={:#x}",
                    bindings.role, bindings.image
                );
            }
            return;
        };
        let Some(owned_image) = image_view.installed_view() else {
            if REJECT_LOGGED.fetch_add(1, Ordering::Relaxed) < 6 {
                eprintln!(
                    "oldwolf ambient skip | role={:?} reason=uninstalled_image handle={:#x}",
                    bindings.role, bindings.image
                );
            }
            return;
        };
        let expected_fmt = match bindings.role {
            Role::Resolve { .. } | Role::Reflect | Role::Sparks => vk::Format::R32_UINT,
            Role::Radiance | Role::Air => vk::Format::B10G11R11_UFLOAT_PACK32,
        };
        if image_view.spec_format() != expected_fmt && owned_image.image.format != expected_fmt {
            if REJECT_LOGGED.fetch_add(1, Ordering::Relaxed) < 6 {
                eprintln!(
                    "oldwolf ambient skip | role={:?} reason=format_mismatch expected={expected_fmt:?} spec={:?} img={:?}",
                    bindings.role, image_view.spec_format(), owned_image.image.format
                );
            }
            return;
        }
        let extent = owned_image.image.extent;
        // Other images than the ones Classic has there: leave them alone.
        let light_like = |at: Option<u64>| {
            at.and_then(&lookup_view).and_then(|v| v.installed_view()).filter(|g| {
                g.image.format == vk::Format::R32_UINT
                    && (g.image.extent.width, g.image.extent.height) == (extent.width, extent.height)
            })
        };
        let gloss_owned = light_like(bindings.gloss);
        // Whatever is on: without the map our light would count out of doors too.
        let stencil_owned = matches!(bindings.role, Role::Resolve { .. })
            .then(|| bindings.depth_fallback.and_then(&lookup_view))
            .flatten()
            .filter(|v| v.range().aspect_mask.contains(vk::ImageAspectFlags::STENCIL))
            .and_then(|v| v.installed_view());
        let depth_owned = match bindings.role {
            Role::Resolve { .. } | Role::Reflect => {
                let candidate = bindings
                    .depth
                    .and_then(&lookup_view)
                    .and_then(|v| v.installed_view())
                    .filter(|d| d.image.extent.width >= extent.width && d.image.extent.height >= extent.height)
                    .or_else(|| {
                        bindings
                            .depth_fallback
                            .and_then(&lookup_view)
                            .and_then(|v| v.installed_view())
                            .filter(|d| d.image.extent.width >= extent.width && d.image.extent.height >= extent.height)
                    });
                let Some(depth) = candidate else {
                    if REJECT_LOGGED.fetch_add(1, Ordering::Relaxed) < 6 {
                        eprintln!(
                            "oldwolf ambient skip | role={:?} reason=no_depth extent={}x{} d0={:#x?} d1={:#x?}",
                            bindings.role, extent.width, extent.height, bindings.depth, bindings.depth_fallback
                        );
                    }
                    return;
                };
                Some(depth)
            }
            _ => None,
        };

        let pass = match self.pass.get_or_init(|| {
            AmbientPass::new(&device.gpu).map_err(|e| format!("{e:#}"))
        }) {
            Ok(p) => p,
            Err(err) => {
                if self.logged.swap(u32::MAX, Ordering::Relaxed) == 0 {
                    eprintln!("oldwolf ambient stand-in unavailable | {err}");
                }
                return;
            }
        };

        let d = &device.gpu.device;
        if !self.initialized.swap(true, Ordering::AcqRel) {
            unsafe {
                d.cmd_fill_buffer(cmd, pass.cells.handle, 0, CELL_BYTES, 0);
                d.cmd_fill_buffer(cmd, pass.points.handle, 0, POINT_BYTES, 0);
                d.cmd_fill_buffer(cmd, pass.interior.handle, 0, INTERIOR_BYTES, 0);
            }
        }

        let set = pass.next_set();
        let mut image_infos = Vec::with_capacity(2);
        let mut writes = Vec::with_capacity(2);
        let img_binding = match bindings.role {
            Role::Resolve { .. } | Role::Reflect | Role::Sparks => 1u32,
            Role::Radiance => 2u32,
            Role::Air => 3u32,
        };
        image_infos.push(
            vk::DescriptorImageInfo::default()
                .image_view(owned_image.handle)
                .image_layout(vk::ImageLayout::GENERAL),
        );
        if let Some(depth) = &depth_owned {
            image_infos.push(
                vk::DescriptorImageInfo::default()
                    .image_view(depth.handle)
                    .image_layout(vk::ImageLayout::GENERAL),
            );
        }
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(img_binding)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&image_infos[0..1]),
        );
        if depth_owned.is_some() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&image_infos[1..2]),
            );
        }
        let stencil_info = stencil_owned.as_ref().map(|s| {
            [vk::DescriptorImageInfo::default().image_view(s.handle).image_layout(vk::ImageLayout::GENERAL)]
        });
        if let Some(info) = &stencil_info {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(info),
            );
        }
        // The second image to hold back: same depth, a set of its own.
        let gloss_set = gloss_owned.as_ref().zip(depth_owned.as_ref()).map(|(g, depth)| {
            let set = pass.next_set();
            let target = [vk::DescriptorImageInfo::default().image_view(g.handle).image_layout(vk::ImageLayout::GENERAL)];
            let from = [vk::DescriptorImageInfo::default().image_view(depth.handle).image_layout(vk::ImageLayout::GENERAL)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&target),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&from),
            ];
            unsafe { d.update_descriptor_sets(&writes, &[]) };
            set
        });
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        let dt_ms = self.frame_ms(bindings.role);
        let follow = if bindings.role == Role::Radiance {
            1.0 - (-dt_ms / 250.0).exp()
        } else {
            0.04
        };
        let [strength, radius] = shade_params();
        let [in_room, in_open] = sparks_caps();
        let sparks = bindings.role == Role::Sparks;
        let least = floor_level();
        let has_estimate = self.kept.load(Ordering::Acquire);
        let smooth = if bindings.role == Role::Reflect { 16u32 } else { 0u32 };
        let share = crate::live::int(crate::live::Id::AmbientMemory) as f32 / 100.0;
        let view = (share > 0.0 && matches!(bindings.role, Role::Resolve { .. }))
            .then(|| self.camera(device, bindings.camera))
            .flatten();
        let outside = crate::live::int(crate::live::Id::LookAmbientOutside).clamp(0, 100) as u32;
        let by_room = if stencil_owned.is_some() && constant_val == 0.0 { 32u32 | outside << 8 } else { 0 };
        // `clear_air` leaves the fog alone out of doors, where that can be told.
        let room_known = if bindings.role == Role::Air && self.interior_map().is_some() { 64u32 } else { 0 };
        let apart = if crate::live::on(crate::live::Id::MemoryByRoom) { 128u32 } else { 0 };
        let flags = 2u32 | smooth | (if has_estimate { 8u32 } else { 0u32 }) | by_room | room_known | apart;
        let pc = PushConstants {
            level,
            constant_val,
            strength,
            radius,
            near_plane: f32::from_bits(self.near.load(Ordering::Relaxed)),
            tan_y: view.map_or(0.45, |[_, up, _]| up.iter().map(|v| v * v).sum::<f32>().sqrt()),
            width: extent.width,
            height: extent.height,
            follow,
            most: if sparks {
                in_open
            } else {
                most_of_own(level, crate::live::int(crate::live::Id::LookAmbientOwn) as i32)
            },
            air: if sparks { in_room } else { air_cap() },
            flags,
            jump: 3.0,
            fresh: 0.0,
            dt: dt_ms / 1000.0,
            least,
            cells_bda: pass.cells.address,
            points_bda: pass.points.address,
            interior_bda: pass.interior.address,
            camera: view.unwrap_or_default(),
            memory: if view.is_some() { share } else { 0.0 },
        };
        let pc_bytes = unsafe {
            std::slice::from_raw_parts(
                (&pc as *const PushConstants).cast::<u8>(),
                std::mem::size_of::<PushConstants>(),
            )
        };

        let hits = match bindings.role {
            Role::Resolve { .. } => HITS_RESOLVE.fetch_add(1, Ordering::Relaxed) + 1,
            Role::Radiance => HITS_RADIANCE.fetch_add(1, Ordering::Relaxed) + 1,
            Role::Air => HITS_AIR.fetch_add(1, Ordering::Relaxed) + 1,
            Role::Reflect => HITS_REFLECT.fetch_add(1, Ordering::Relaxed) + 1,
            Role::Sparks => HITS_SPARKS.fetch_add(1, Ordering::Relaxed) + 1,
        };
        if bindings.role == Role::Radiance
            && hits % 100 == 0
            && let Some(at) = pass.light.mapping()
        {
            // SAFETY: mapped, 16 bytes; a torn value only spoils a line of the log.
            let [r, g, b, age] = unsafe { at.as_ptr().cast::<[f32; 4]>().read_volatile() };
            eprintln!("oldwolf ambient light | hits={hits} mean=({r:.5},{g:.5},{b:.5}) age_s={age:.1} level={level}");
        }
        if hits == 1 || hits % 300 == 0 {
            println!(
                "oldwolf ambient stand-in | role={:?} hits={hits} size={}x{} level={level} constant={constant_val} floor={least} kept={has_estimate} gloss={} stencil={} second={} memory={} most={} camera={view:.3?} no_camera={}",
                bindings.role, extent.width, extent.height, gloss_on(), stencil_owned.is_some(), gloss_set.is_some(),
                pc.memory, pc.most, self.no_camera.load(Ordering::Relaxed)
            );
        }

        compute_barrier(d, cmd);
        unsafe {
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pass.pipeline_layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, pass.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, pc_bytes);
            match bindings.role {
                Role::Radiance => {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.keep);
                    d.cmd_dispatch(cmd, 8, 9, 1);
                    compute_barrier(d, cmd);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.mean);
                    d.cmd_dispatch(cmd, 1, 1, 1);
                    let after = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
                    let mean = [vk::BufferCopy::default().src_offset(CELLS * 16).size(16)];
                    d.cmd_copy_buffer(cmd, pass.cells.handle, pass.light.handle, &mean);
                    self.kept.store(true, Ordering::Release);
                }
                Role::Resolve { .. } => {
                    if constant_val == 0.0 && has_estimate {
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.place);
                        d.cmd_dispatch(cmd, 8, 9, 1);
                        compute_barrier(d, cmd);
                        if pc.memory > 0.0 {
                            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.remember);
                            d.cmd_dispatch(cmd, (SEEN / 64) as u32, 1, 1);
                            compute_barrier(d, cmd);
                        }
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.gather_fast);
                        d.cmd_dispatch(cmd, 20, 12, 1);
                        compute_barrier(d, cmd);
                    }
                    // The indoor map first: `raise` asks it where the light belongs.
                    let by_room = stencil_owned.is_some() && constant_val == 0.0;
                    if by_room {
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.cache_interior);
                        d.cmd_dispatch(cmd, 20, 12, 1);
                        self.interior_ms.store(self.epoch_start.elapsed().as_millis() as u64, Ordering::Relaxed);
                        self.interior.store(true, Ordering::Release);
                        compute_barrier(d, cmd);
                        if in_room > 0.0 || air_cap() > 0.0 || pc.memory > 0.0 {
                            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.near_room);
                            d.cmd_dispatch(cmd, 1, 1, 1);
                            compute_barrier(d, cmd);
                        }
                    }
                    if mode != Mode::Off {
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.raise);
                        d.cmd_dispatch(cmd, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
                    }
                    if by_room {
                        if let Some(set) = gloss_set {
                            compute_barrier(d, cmd);
                            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pass.pipeline_layout, 0, &[set], &[]);
                            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.clamp_gloss);
                            d.cmd_dispatch(cmd, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
                        }
                    }
                }
                Role::Reflect => {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.clamp_gloss);
                    d.cmd_dispatch(cmd, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
                    if let Some(set) = gloss_set {
                        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pass.pipeline_layout, 0, &[set], &[]);
                        d.cmd_dispatch(cmd, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
                    }
                }
                Role::Sparks => {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.hold_sparks);
                    d.cmd_dispatch(cmd, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
                }
                Role::Air => {
                    if has_estimate {
                        let depth_slices = u32::from(image_view.resource.desc.depth_or_array_size).max(1);
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.clear_air);
                        d.cmd_dispatch(
                            cmd,
                            extent.width.div_ceil(8),
                            extent.height.div_ceil(8),
                            depth_slices.div_ceil(2),
                        );
                    }
                }
            }
        }
        compute_barrier(d, cmd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ambient_modes_and_roles() {
        assert_eq!(parse_mode(""), Mode::Off);
        assert_eq!(parse_mode("0"), Mode::Off);
        assert_eq!(parse_mode("off"), Mode::Off);
        assert_eq!(parse_mode("1"), Mode::Estimate(1.0));
        assert_eq!(parse_mode("0.75"), Mode::Estimate(0.75));
        assert_eq!(parse_mode("constant:0.2"), Mode::Constant(0.2));
        assert_eq!(parse_mode("constant:nan"), Mode::Off);
        assert!(!wanted_for(Mode::Off, 0.0));
        assert!(wanted_for(Mode::Estimate(1.0), 0.0) && wanted_for(Mode::Off, 0.5));

        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c.."), Some(Role::Resolve { cb: false }));
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_CB_a911b49c.."), Some(Role::Resolve { cb: true }));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"CS_TemporalResolve2_Opaque_FrameStatistics_357e0818"), Some(Role::Reflect));
        assert_eq!(role_by_hash("9806f617855b4a97"), Some(Role::Reflect));
        assert_eq!(role(b"CS_OtherShader"), None);
    }

    /// Frames as they were recorded (1857, 1858, 1860): the light of dust is held
    /// once in each, however many programs the frame before had.
    #[test]
    fn dust_is_held_once_in_every_frame() {
        use Next::{Compute, Other, Sparks};
        let held = |frame: &[Next]| -> Vec<usize> {
            (0..frame.len())
                .filter(|&at| frame[at] == Sparks && !sparks_go_on(frame[at + 1..].iter().copied()))
                .collect()
        };
        let frame = |sparks: usize| -> Vec<Next> {
            let mut all = vec![Compute];
            all.resize(1 + sparks, Sparks);
            all.extend([Compute, Other]);
            all
        };
        // As many as before, fewer, more, and one alone.
        for sparks in [44, 44, 40, 137, 1] {
            assert_eq!(held(&frame(sparks)), [sparks], "after the last of {sparks}");
        }
        // The light of a trail between them, and nothing behind the last.
        let mut parted = vec![Sparks; 38];
        parted.extend([Compute, Compute]);
        parted.extend([Sparks; 10]);
        assert_eq!(held(&parted), [49]);
        // Drawn with in between: held before that and after the rest.
        assert_eq!(held(&[Sparks, Sparks, Compute, Other, Sparks, Compute]), [1, 4]);
        assert!(held(&[Compute, Other]).is_empty());
    }

    #[test]
    fn ambient_camera_is_read_and_others_are_not() {
        let mut bytes = [0u8; CAMERA_BYTES];
        assert_eq!(camera(&bytes), None);
        // Turned about the world's height, 90 degrees wide.
        let c = [[0.6, -0.8, 0.0], [0.0, 0.0, 0.5625], [0.8, 0.6, 0.0]];
        for (row, places) in c.iter().zip(CAMERA_AT) {
            for (v, o) in row.iter().zip(places) {
                bytes[o..o + 4].copy_from_slice(&f32::to_le_bytes(*v));
            }
        }
        assert_eq!(camera(&bytes), Some(c));
        assert_eq!(camera(&bytes[..0x30]), None, "too short");
        bytes[0x18..0x1C].copy_from_slice(&3f32.to_le_bytes());
        assert_eq!(camera(&bytes), None, "ahead is not of length 1");
    }

    #[test]
    fn ambient_pipelines_build_on_vulkan_gpu() -> Result<()> {
        let gpu = Gpu::open()?;
        let _pass = AmbientPass::new(&gpu)?;
        Ok(())
    }

    /// 128 texels of light through the pass of `role`, in a room that has 2, by a
    /// window in the lower half of the picture (or out of doors if `inside` is 0).
    /// For the resolve, `caps` are our level and `most`, and a wall stands 3 ahead.
    fn through(gpu: &Arc<Gpu>, role: Role, inside: f32, caps: [f32; 2], flags: u32, light: &[u32; 128]) -> Result<Vec<u32>> {
        use crate::image::Image;
        let d = &gpu.device;
        let pass = AmbientPass::new(gpu)?;
        let fog = role == Role::Air;
        let raised = matches!(role, Role::Resolve { .. });
        let (dxgi, kind, seen_as, format, binding, extent) = if fog {
            let size = vk::Extent3D { width: 8, height: 8, depth: 2 };
            (26, vk::ImageType::TYPE_3D, vk::ImageViewType::TYPE_3D, vk::Format::B10G11R11_UFLOAT_PACK32, 3, size)
        } else {
            let size = vk::Extent3D { width: 16, height: 8, depth: 1 };
            (42, vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D, vk::Format::R32_UINT, 1, size)
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let image = Image::new(gpu, dxgi, kind, extent, 1, 1, 4)?;
        let data = Buffer::new(gpu, 1024, Placement::Mapped)?;
        let words = unsafe { std::slice::from_raw_parts_mut(data.mapping().unwrap().as_ptr().cast::<u32>(), 256) };
        words[..128].copy_from_slice(light);
        let map: Vec<f32> = (0..160 * 90)
            .flat_map(|i| match i % 5 {
                0 if i >= 160 * 45 => [100.0, 0.0],
                0 => [100.0, inside],
                _ => [3.0, inside],
            })
            .collect();
        let points: Vec<f32> = (0..160 * 90 * 3).flat_map(|_| [0.0, 0.0, 0.0, 2.0]).collect();
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let push = PushConstants {
            level: if raised { caps[0] } else { 1.0 },
            constant_val: 0.0, strength: 0.0, radius: 0.0, near_plane: 0.1, tan_y: 0.5,
            width: 16, height: 8, follow: 0.0, most: caps[1], air: caps[0], flags, jump: 0.0, fresh: 0.0,
            dt: 0.033, least: 0.0, cells_bda: pass.cells.address, points_bda: pass.points.address,
            interior_bda: pass.interior.address, camera: Default::default(), memory: 0.0,
        };
        // R32_FLOAT, as `after_a_turn` has it.
        let flat = vk::Extent3D { width: 16, height: 8, depth: 1 };
        let wall = Image::new(gpu, 41, vk::ImageType::TYPE_2D, flat, 1, 1, 4)?;
        let part = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(extent)];
        let general = vk::ImageLayout::GENERAL;
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let any = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let full = [vk::MemoryBarrier2::default()
            .src_stage_mask(all)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(all | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(any | vk::AccessFlags2::HOST_READ)];
        unsafe {
            let view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .view_type(seen_as)
                    .format(format)
                    .subresource_range(range),
                None,
            )?;
            let set = pass.next_set();
            let info = [vk::DescriptorImageInfo::default().image_view(view).image_layout(general)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&info)];
            d.update_descriptor_sets(&write, &[]);
            let depth = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(wall.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R32_SFLOAT)
                    .subresource_range(range),
                None,
            )?;
            let info = [vk::DescriptorImageInfo::default().image_view(depth).image_layout(general)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&info)];
            d.update_descriptor_sets(&write, &[]);
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            for (to, v) in [(&pass.interior, bytes(&map)), (&pass.points, bytes(&points))] {
                d.cmd_fill_buffer(cmd, to.handle, 0, vk::WHOLE_SIZE, 0);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
                for (i, chunk) in v.chunks(65536).enumerate() {
                    d.cmd_update_buffer(cmd, to.handle, (i * 65536) as u64, chunk);
                }
            }
            // The picture's mean light is 3.
            d.cmd_update_buffer(cmd, pass.cells.handle, CELLS * 16, &bytes(&[3.0, 3.0, 3.0, 1.0]));
            let made = [image.image, wall.image].map(|image| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(all)
                    .dst_stage_mask(all)
                    .dst_access_mask(any)
                    .new_layout(general)
                    .image(image)
                    .subresource_range(range)
            });
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&made).memory_barriers(&full));
            let ahead = vk::ClearColorValue { float32: [0.1 / 3.0; 4] };
            d.cmd_clear_color_image(cmd, wall.image, general, &ahead, &[range]);
            d.cmd_copy_buffer_to_image(cmd, data.handle, image.image, general, &part);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pass.pipeline_layout, 0, &[set], &[]);
            let raw = std::slice::from_raw_parts((&push as *const PushConstants).cast::<u8>(), 128);
            d.cmd_push_constants(cmd, pass.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, raw);
            // Twice held: the second time changes nothing.
            let hold = if fog { pass.clear_air } else if raised { pass.raise } else { pass.hold_sparks };
            for pipeline in [pass.near_room, hold, hold] {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_dispatch(cmd, if pipeline == hold && !fog { 2 } else { 1 }, 1, 1);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            }
            d.cmd_copy_image_to_buffer(cmd, image.image, general, data.handle, &part);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
            d.wait_for_fences(&[fence], true, 5_000_000_000)?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_image_view(view, None);
            d.destroy_image_view(depth, None);
        }
        Ok(words[..128].to_vec())
    }

    /// What the middle of the picture gets of the light there: first 10 is seen
    /// ahead for two frames, then 0.02 with the camera turned around. `rooms`:
    /// how far the camera is in a room then and now.
    fn after_a_turn(gpu: &Arc<Gpu>, rooms: [f32; 2], flags: u32) -> Result<f32> {
        use crate::image::Image;
        let d = &gpu.device;
        let pass = AmbientPass::new(gpu)?;
        let size = vk::Extent3D { width: 16, height: 9, depth: 1 };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        // R32_FLOAT, a wall 3 ahead.
        let image = Image::new(gpu, 41, vk::ImageType::TYPE_2D, size, 1, 1, 4)?;
        let wall = vk::ClearColorValue { float32: [0.1 / 3.0; 4] };
        let data = Buffer::new(gpu, 64, Placement::Mapped)?;
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let general = vk::ImageLayout::GENERAL;
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let any = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let full = [vk::MemoryBarrier2::default()
            .src_stage_mask(all)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(all | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(any | vk::AccessFlags2::HOST_READ)];
        let full = vk::DependencyInfo::default().memory_barriers(&full);
        unsafe {
            let view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R32_SFLOAT)
                    .subresource_range(range),
                None,
            )?;
            let set = pass.next_set();
            let info = [vk::DescriptorImageInfo::default().image_view(view).image_layout(general)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&info)];
            d.update_descriptor_sets(&write, &[]);
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let made = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(all)
                .dst_stage_mask(all)
                .dst_access_mask(any)
                .new_layout(general)
                .image(image.image)
                .subresource_range(range)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&made));
            d.cmd_clear_color_image(cmd, image.image, general, &wall, &[range]);
            for buffer in [&pass.cells, &pass.points, &pass.interior] {
                d.cmd_fill_buffer(cmd, buffer.handle, 0, vk::WHOLE_SIZE, 0);
            }
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pass.pipeline_layout, 0, &[set], &[]);
            for (light, room, ahead) in [(10.0, rooms[0], 1.0), (10.0, rooms[0], 1.0), (0.02, rooms[1], -1.0)] {
                let push = PushConstants {
                    level: 1.0, constant_val: 0.0, strength: 0.0, radius: 0.0, near_plane: 0.1, tan_y: 0.45,
                    width: 16, height: 9, follow: 0.0, most: 4.0, air: 0.0, flags, jump: 0.0, fresh: 0.0,
                    dt: 0.033, least: 0.0, cells_bda: pass.cells.address, points_bda: pass.points.address,
                    interior_bda: pass.interior.address,
                    camera: [[0.8 * ahead, 0.0, 0.0], [0.0, 0.45, 0.0], [0.0, 0.0, ahead]], memory: 1.0,
                };
                d.cmd_pipeline_barrier2(cmd, &full);
                d.cmd_update_buffer(cmd, pass.cells.handle, 0, &bytes(&[light; CELLS as usize * 4]));
                d.cmd_update_buffer(cmd, pass.interior.handle, INTERIOR_BYTES - 8, &bytes(&[room, 0.0]));
                let raw = std::slice::from_raw_parts((&push as *const PushConstants).cast::<u8>(), 128);
                d.cmd_push_constants(cmd, pass.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, raw);
                for (pipeline, x, y) in [(pass.place, 8, 9), (pass.remember, SEEN as u32 / 64, 1), (pass.gather_fast, 20, 12)] {
                    d.cmd_pipeline_barrier2(cmd, &full);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_dispatch(cmd, x, y, 1);
                }
            }
            d.cmd_pipeline_barrier2(cmd, &full);
            let middle = [vk::BufferCopy::default().src_offset((45 * 160 + 80) * 3 * 16).size(16)];
            d.cmd_copy_buffer(cmd, pass.points.handle, data.handle, &middle);
            d.cmd_pipeline_barrier2(cmd, &full);
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
            d.wait_for_fences(&[fence], true, 5_000_000_000)?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_image_view(view, None);
            Ok(data.mapping().unwrap().as_ptr().cast::<f32>().add(3).read())
        }
    }

    #[test]
    fn light_of_the_street_does_not_count_in_a_room() -> Result<()> {
        let gpu = Gpu::open()?;
        let [old, new] = [2 | 8, 2 | 8 | 128];
        // Nothing changes for who stays where he is, in a room or out of doors.
        for room in [0.0, 1.0] {
            let [was, now] = [old, new].map(|flags| after_a_turn(&gpu, [room, room], flags));
            let [was, now] = [was?, now?];
            assert!(was > 0.1 && was.to_bits() == now.to_bits(), "room {room}: {was} {now}");
        }
        for rooms in [[0.0, 1.0], [1.0, 0.0]] {
            let was = after_a_turn(&gpu, rooms, old)?;
            let now = after_a_turn(&gpu, rooms, new)?;
            assert!(was > 0.1 && (now / 0.02 - 1.0).abs() < 0.01, "{rooms:?}: {was} {now}");
        }
        Ok(())
    }

    /// Dust with the light of the open sky (40) and some with little (0.5).
    fn held(gpu: &Arc<Gpu>, inside: f32, caps: [f32; 2]) -> Result<[f32; 3]> {
        let e5 = |v: f32| {
            let e = v.log2().floor() as i32 + 16;
            let m = (v * 2f32.powi(24 - e) + 0.5) as u32;
            m | m << 9 | m << 18 | (e as u32) << 27
        };
        let out = |w: u32| (w & 511) as f32 * 2f32.powi((w >> 27) as i32 - 24);
        let mut light: [u32; 128] = std::array::from_fn(|i| [e5(40.0), e5(0.5), 0][i % 3]);
        // By a tail light: only red.
        light[126] = e5(40.0) & !(0x3ffff << 9);
        let words = through(gpu, Role::Sparks, inside, caps, 2, &light)?;
        assert!(words.iter().skip(2).step_by(3).all(|w| *w == 0), "nothing where no dust is");
        Ok([out(words[0]), out(words[1]), out(words[126])])
    }

    #[test]
    fn a_lower_light_of_ours_takes_none_of_the_titles() {
        // Off: four times ours, whatever that is.
        assert_eq!([1.0, 0.6, 0.05].map(|level| most_of_own(level, 0)), [4.0; 3]);
        // What is left of the title's light, in shares of the room's.
        let left = |level: f32, own: i32| level * most_of_own(level, own);
        let near = |a: f32, b: f32| (a / b - 1.0).abs() < 1e-5;
        assert!(near(left(0.05, 0), 0.2) && near(left(0.05, 100), 1.0));
        assert!(near(left(0.05, 400), left(1.0, 0)));
        assert!(near(left(0.6, 100), 2.4), "never less than without it");
        assert_eq!(most_of_own(0.0, 100), 4.0);
    }

    /// The title's own light of 2 in a room that has 2 (3 in the whole picture):
    /// a level of 0.05 alone leaves a fifth, `LOOK_AMBIENT_OWN` gives it back.
    #[test]
    fn the_titles_light_in_a_room_stays_with_a_low_level() -> Result<()> {
        let gpu = Gpu::open()?;
        let two = 256u32 | 256 << 9 | 256 << 18 | 17 << 27;
        let out = |w: u32| (w & 511) as f32 * 2f32.powi((w >> 27) as i32 - 24);
        assert_eq!(out(two), 2.0);
        let light: [u32; 128] = std::array::from_fn(|i| [two, 0][i % 2]);
        let near = |a: f32, b: f32| (a / b - 1.0).abs() < 0.02;
        let role = Role::Resolve { cb: false };
        let at = |level: f32, own: i32| through(&gpu, role, 1.0, [level, most_of_own(level, own)], 2 | 8, &light);
        // Ours: 0.8 of the 2 of the room and 0.2 of the 3 of the picture, times the level.
        let low = at(0.05, 0)?;
        assert!(near(out(low[0]), 0.44) && near(out(low[1]), 0.11), "{} {}", out(low[0]), out(low[1]));
        let kept = at(0.05, 100)?;
        assert!(near(out(kept[0]), 2.0) && near(out(kept[1]), 0.11), "{} {}", out(kept[0]), out(kept[1]));
        let full = at(1.0, 0)?;
        assert!(near(out(full[0]), 2.2) && near(out(full[1]), 2.2), "{} {}", out(full[0]), out(full[1]));
        Ok(())
    }

    /// Far smoke takes its fog from this volume alone: out of doors it stays the title's.
    #[test]
    fn fog_is_held_back_in_a_room_only() -> Result<()> {
        let gpu = Gpu::open()?;
        let red = |w: u32| (1.0 + (w & 63) as f32 / 64.0) * 2f32.powi((w >> 6 & 31) as i32 - 15);
        // Grey of 40, and of 0.5 in every other texel.
        let light: [u32; 128] = std::array::from_fn(|i| {
            let (e, m) = [(20u32, 1u32), (14, 0)][i % 2];
            let [r, b] = [e << 6 | m << 4, e << 5 | m << 3];
            r | r << 11 | b << 22
        });
        let near = |a: f32, b: f32| (a / b - 1.0).abs() < 0.05;
        // Half of what is seen there: 3 in the picture up close, 2 at the wall.
        let room = through(&gpu, Role::Air, 1.0, [0.5, 0.0], 2 | 64, &light)?;
        assert!(near(red(room[0]), 1.5) && near(red(room[64]), 1.25), "{} {}", red(room[0]), red(room[64]));
        assert!(near(red(room[1]), 0.5), "little light stays");
        assert!(near(red(room[32]), 1.5) && room[96] == light[96], "by the window, and past it");
        let open = through(&gpu, Role::Air, 0.0, [0.5, 0.0], 2 | 64, &light)?;
        assert_eq!(open, light, "out of doors");
        let unknown = through(&gpu, Role::Air, 0.0, [0.5, 0.0], 2, &light)?;
        assert_eq!(unknown[..96], room[..96], "nobody knows whether it is a room");
        assert!(near(red(unknown[96]), 1.25), "nor where the window is: {}", red(unknown[96]));
        Ok(())
    }

    #[test]
    fn dust_in_a_room_has_no_more_than_the_rooms_light() -> Result<()> {
        let gpu = Gpu::open()?;
        let near = |a: f32, b: f32| (a / b - 1.0).abs() < 0.02;
        let [sky, dim, red] = held(&gpu, 1.0, [1.5, 12.0])?;
        assert!(near(sky, 3.0) && near(dim, 0.5) && near(red, 3.0), "in a room of 2: {sky} {dim} {red}");
        let [sky, dim, red] = held(&gpu, 0.0, [1.5, 12.0])?;
        assert!(near(sky, 36.0) && near(dim, 0.5) && near(red, 36.0), "out of doors, the picture has 3: {sky} {dim} {red}");
        let [sky, _, red] = held(&gpu, 1.0, [0.0, 0.0])?;
        assert!(near(sky, 40.0) && near(red, 40.0), "both off: {sky} {red}");
        Ok(())
    }

    #[test]
    fn hash_matching_identifies_live_and_archive_ambient_roles() {
        assert_eq!(role_for(b"no-ascii-name", "f4d0a71a9a61ea3f"), Some(Role::Resolve { cb: false }));
        assert_eq!(role_for(b"no-ascii-name", "7dc3d9d5da33c639"), Some(Role::Resolve { cb: false }));
        assert_eq!(role_for(b"no-ascii-name", "e1e8909e374616de"), Some(Role::Resolve { cb: false }));
        assert_eq!(role_for(b"no-ascii-name", "63d08f5413fba677"), Some(Role::Resolve { cb: false }));
        assert_eq!(role_for(b"no-ascii-name", "a103098c84589f85"), Some(Role::Resolve { cb: true }));
        assert_eq!(role_for(b"no-ascii-name", "56474ac0a5984e7e"), Some(Role::Resolve { cb: true }));
        assert_eq!(role_for(b"no-ascii-name", "6f7262ebdf2b5bb3"), Some(Role::Radiance));
        assert_eq!(role_for(b"no-ascii-name", "d5e7b2acbbd794e7"), Some(Role::Air));
        assert_eq!(role_for(b"no-ascii-name", "2fc5d11ece80c884"), Some(Role::Resolve { cb: false }));
        assert_eq!(role_for(b"no-ascii-name", "cf76630573822d04"), Some(Role::Resolve { cb: true }));
        assert_eq!(role_for(b"no-ascii-name", "e6d8226a6870f577"), Some(Role::Radiance));
        assert_eq!(role_for(b"no-ascii-name", "b7de1a805fbbac3c"), Some(Role::Air));
        assert_eq!(role_for(b"no-ascii-name", "2561af9577c47289"), Some(Role::Sparks));
        assert_eq!(role_for(b"no-ascii-name", "cabb87599722e59a"), Some(Role::Sparks));
        assert_eq!(role_for(b"no-ascii-name", "deadbeefdeadbeef"), None);
    }
}
