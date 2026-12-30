//! Trees for real rays (`OLDWOLF_RAY_LIGHT=1`, or `OLDWOLF_OWN_TREES=1` for the
//! trees alone), in buffers of ours on the card, and their copies at the right
//! place in the title's command lists.
//!
//! The title's library builds them with card programs that read and write title
//! memory by address, which our card cannot do. We make the trees ourselves
//! ([`crate::title`]). Nothing of them goes into title memory: a scene's
//! descriptor names our buffer for it, and the instances in there name the
//! trees of the models by device address.
//!
//! The bytes need not be there yet when the title records its list. [`begin`]
//! puts the copy into the list, and a thread of ours hands the bytes in later
//! ([`Maker::fill`]); the recorder waits for them.

use std::{
    collections::{BTreeMap, HashSet},
    ffi::c_void,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Result, ensure};

use super::{Command, List, bindless::NativeCompute};
use crate::{
    com::Ref,
    gpu::Gpu,
    memory::{Buffer, Placement},
};

pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::ray_light::wanted() || std::env::var_os("OLDWOLF_OWN_TREES").is_some_and(|v| v == "1"))
}

/// `OLDWOLF_OWN_TREES_KEYS=<file>`: lines `<16 or 32 hex key>` of the programs
/// whose rays go through these trees. They leave the list of those that always
/// miss (`OLDWOLF_BVH_MISS_KEYS`) and are not left out for their raw addresses.
/// Those of [`crate::ray_light`] need no file.
pub(crate) fn real_rays(hash: &str) -> bool {
    static KEYS: OnceLock<HashSet<String>> = OnceLock::new();
    if !wanted() {
        return false;
    }
    if crate::ray_light::wanted() && crate::ray_light::options(hash).is_some() {
        return true;
    }
    let keys = KEYS.get_or_init(|| {
        let text = std::env::var_os("OLDWOLF_OWN_TREES_KEYS").and_then(|path| std::fs::read_to_string(path).ok());
        let keys = parse_keys(&text.unwrap_or_default());
        eprintln!("oldwolf own trees | programs with real rays listed={}", keys.len());
        keys
    });
    hash.get(..16).is_some_and(|key| keys.contains(key))
}

fn parse_keys(text: &str) -> HashSet<String> {
    text.lines()
        .filter_map(|line| line.split('#').next()?.split_whitespace().next()?.get(..16))
        .filter(|key| key.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
        .collect()
}

/// A tree or a scene on the card, at a multiple of 256 below 2^40: an instance
/// holds bits 8 to 39 of where its tree is.
#[derive(Clone)]
pub(crate) struct Held {
    buffer: Arc<Buffer>,
    offset: u64,
    /// Its copy is in a command buffer.
    copied: Arc<AtomicBool>,
}

impl Held {
    pub(crate) fn new(gpu: &Arc<Gpu>, bytes: u64) -> Result<Self> {
        let buffer = Buffer::new(gpu, bytes + 256, Placement::Local)?;
        let offset = buffer.address.next_multiple_of(256) - buffer.address;
        ensure!((buffer.address + bytes + 256) >> 40 == 0, "the card has it at {:#x}, past what an instance can name", buffer.address);
        Ok(Self { buffer: Arc::new(buffer), offset, copied: Arc::default() })
    }

    pub(crate) fn address(&self) -> u64 {
        self.buffer.address + self.offset
    }

    pub(crate) fn copied(&self) -> bool {
        self.copied.load(Ordering::Acquire)
    }
}

/// Read-only lookup for diagnostics. A reserved scene may still be empty.
pub(super) fn ray_scene(device_address: u64) -> Option<(u64, Arc<Buffer>)> {
    let scenes = SCENES.lock().unwrap_or_else(|e| e.into_inner());
    scenes.iter().find_map(|(&va, (held, _))| {
        (held.address() == device_address).then(|| (va, held.buffer.clone()))
    })
}

/// Room for a scene. A record names the buffer from the first time on, so it is
/// never exchanged for a larger one.
pub(crate) const SCENE_BYTES: u64 = 4 << 20;

/// The title has five. More than this many places are not followed.
const SCENES_MOST: usize = 24;

/// The scenes by where the title has them, and whether anything was made there
/// or is on its way in a list.
static SCENES: Mutex<BTreeMap<u64, (Held, bool)>> = Mutex::new(BTreeMap::new());

fn scene_at(gpu: &Arc<Gpu>, address: u64) -> Result<Held> {
    let mut scenes = SCENES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((held, _)) = scenes.get(&address) {
        return Ok(held.clone());
    }
    ensure!(scenes.len() < SCENES_MOST, "scenes at too many places");
    let held = Held::new(gpu, SCENE_BYTES)?;
    eprintln!("oldwolf own trees | scene at {address:#x} is at {:#x} on the card", held.address());
    scenes.insert(address, (held.clone(), false));
    Ok(held)
}

/// The device address and the size of the scene the title has at `address`, for
/// the record of a descriptor. The record may be written before the first build
/// and never again, so there is room for the scene from here on; the build comes
/// before the first ray, as the title has it.
pub(super) fn scene_of(gpu: &Arc<Gpu>, address: u64) -> Option<(u64, u32)> {
    scene_at(gpu, address).ok().map(|held| (held.address(), SCENE_BYTES as u32))
}

/// What was to come to the scene at `address` will not: whatever is there names
/// trees that may be gone, so it is empty before the next ray ([`empty_scenes`]).
pub(crate) fn not_made(address: u64) {
    if let Some((_, made)) = SCENES.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&address) {
        *made = false;
    }
}

/// For the list in front of a program with real rays: makes the scenes empty that
/// a record names and nobody has made. New memory holds whatever was there
/// before, and a ray would follow the addresses in it.
pub(super) fn empty_scenes(gpu: &Arc<Gpu>) -> Result<Option<Command>> {
    let mut scenes = SCENES.lock().unwrap_or_else(|e| e.into_inner());
    let mut new: Vec<_> = scenes.values_mut().filter(|(_, made)| !made).collect();
    if new.is_empty() {
        return Ok(None);
    }
    let own = Arc::new(Own::default());
    let bytes = crate::title::empty_scene();
    let all = new.iter().map(|(held, _)| (held.clone(), bytes.clone())).collect();
    Maker { gpu: gpu.clone(), own: own.clone() }.fill(all)?;
    new.iter_mut().for_each(|(_, made)| *made = true);
    eprintln!("oldwolf own trees | scenes made empty before a ray={}", new.len());
    Ok(Some(Command::Own(own)))
}

/// The scenes nobody has made yet, which are the caller's to fill, but for the
/// one at `address`, which it makes now.
pub(crate) fn nobody_made(address: u64) -> Vec<Held> {
    let mut scenes = SCENES.lock().unwrap_or_else(|e| e.into_inner());
    let new = scenes.iter_mut().filter_map(|(&at, (held, made))| {
        (!std::mem::replace(made, true) && at != address).then(|| held.clone())
    });
    new.collect()
}

/// `CS_DummyResolve_14a87528`: what the title runs for hits without a material
/// of their own. It writes all a small resolve writes, grey.
const GREY: &str = "38b8a084895dbeae";
static GREY_PROGRAM: Mutex<Weak<NativeCompute>> = Mutex::new(Weak::new());

pub(super) fn note_program(program: &Arc<NativeCompute>) {
    if program.name == GREY {
        *GREY_PROGRAM.lock().unwrap_or_else(|e| e.into_inner()) = Arc::downgrade(program);
    }
}

/// A resolve leaves out a hit whose material row was not written in the frame
/// that the view's constants are of: the title's frame count, word 2 of the row
/// against +0x710 of those. With `OLDWOLF_GREY_ANY_FRAME=1` the grey one takes a
/// row of any frame, for when the card sees one of the two late.
pub(super) fn any_frame(name: &str, words: &mut [u32]) {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = || crate::ray_light::wanted() || std::env::var_os("OLDWOLF_GREY_ANY_FRAME").is_some_and(|v| v == "1");
    if name == GREY && *ON.get_or_init(on) {
        eprintln!("oldwolf own trees | grey resolve for rows of any frame: {}", compare_nothing(words, 0x710 / 4));
    }
}

/// Makes the one `!=` with a constant read from `index` compare that constant
/// with itself.
fn compare_nothing(words: &mut [u32], index: u32) -> bool {
    let [mut indices, mut places, mut values] = [const { Vec::new() }; 3];
    let mut found = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let Some(op) = words.get(at..at + (words[at] >> 16) as usize) else { return false };
        match (op.first().map(|&w| w as u16), op) {
            (None, _) => return false,
            // OpConstant, OpAccessChain, OpLoad, OpINotEqual.
            (Some(43), &[_, _, id, value]) if value == index => indices.push(id),
            (Some(65), &[_, _, id, .., last]) if indices.contains(&last) => places.push(id),
            (Some(61), &[_, _, id, from, ..]) if places.contains(&from) => values.push(id),
            (Some(171), &[_, _, _, a, b]) if values.contains(&a) != values.contains(&b) => found.push(at),
            _ => {}
        }
        at += op.len();
    }
    let [at] = found[..] else { return false };
    words[at + 4] = words[at + 3];
    true
}

/// The program that runs in place of `name`, which is on the list of those left
/// out (`GREY_RESOLVES`, with `OLDWOLF_GREY_RESOLVES_FILE=<file>` of keys): of
/// the same root signature, and asked with the same arguments. The older name of
/// the file, without `_FILE`, is also the switch's own, so a start that gives
/// the file by it cannot have the switch on. `OLDWOLF_RAY_LIGHT` needs neither.
pub(super) fn grey_for(name: &str) -> Option<Arc<NativeCompute>> {
    static KEYS: OnceLock<HashSet<String>> = OnceLock::new();
    if !crate::ray_light::wanted() && !crate::live::on(crate::live::Id::GreyResolves) {
        return None;
    }
    let keys = KEYS.get_or_init(|| {
        let path = std::env::var_os("OLDWOLF_GREY_RESOLVES_FILE").or_else(|| std::env::var_os("OLDWOLF_GREY_RESOLVES"));
        let text = if crate::ray_light::wanted() {
            Some(crate::ray_light::GREY_RESOLVES.to_owned())
        } else {
            path.and_then(|path| std::fs::read_to_string(path).ok())
        };
        let keys = parse_keys(&text.unwrap_or_default());
        eprintln!("oldwolf own trees | grey resolves listed={}", keys.len());
        keys
    });
    if !keys.contains(name) {
        return None;
    }
    GREY_PROGRAM.lock().unwrap_or_else(|e| e.into_inner()).upgrade().filter(|program| program.ready())
}

pub(super) struct Piece {
    pub(super) to: Held,
    pub(super) from: u64,
    pub(super) bytes: u64,
}

impl Piece {
    pub(super) fn target(&self) -> (&Arc<Buffer>, u64) {
        (&self.to.buffer, self.to.offset)
    }

    pub(super) fn is_copied(&self) {
        self.to.copied.store(true, Ordering::Release);
    }
}

pub(super) struct Filled {
    pub(super) buffer: Arc<Buffer>,
    pub(super) pieces: Vec<Piece>,
}

/// The place in the list.
#[derive(Default)]
pub(super) struct Own(OnceLock<Option<Filled>>);

impl Own {
    /// The bytes, once they are made; `None` when there is nothing to copy.
    pub(super) fn wait(&self) -> Option<&Filled> {
        self.0.wait().as_ref()
    }
}

/// Whoever holds it owes the list its bytes. Dropped, it copies nothing.
pub(crate) struct Maker {
    pub(crate) gpu: Arc<Gpu>,
    own: Arc<Own>,
}

/// Puts a copy to come into a command list of the title.
///
/// # Safety
/// `list` is null or a COM object the title gave.
pub(crate) unsafe fn begin(list: *mut c_void) -> Option<Maker> {
    // SAFETY: the caller's promise; anything but a list of ours is refused.
    let list = unsafe { Ref::<List>::borrow_raw(list.cast()) }?;
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed {
        return None;
    }
    let own = Arc::new(Own::default());
    state.commands.push(Command::Own(own.clone()));
    Some(Maker { gpu: list.device.gpu.clone(), own })
}

impl Maker {
    /// The buffer of the scene the title builds at `address`, which is on its way
    /// from here on; else [`not_made`] has to hear of it.
    pub(crate) fn scene(&self, address: u64) -> Result<Held> {
        let held = scene_at(&self.gpu, address)?;
        if let Some((_, made)) = SCENES.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&address) {
            *made = true;
        }
        Ok(held)
    }

    pub(crate) fn fill(self, all: Vec<(Held, Vec<u8>)>) -> Result<()> {
        let size: usize = all.iter().map(|(_, bytes)| bytes.len().next_multiple_of(256)).sum();
        if size == 0 {
            return Ok(());
        }
        let mut buffer = Buffer::new(&self.gpu, size as u64, Placement::Mapped)?;
        // SAFETY: it is new, and nobody else has it.
        let words = unsafe { buffer.host_words() };
        let mut pieces = Vec::with_capacity(all.len());
        let mut at = 0;
        for (to, bytes) in all {
            for (to, from) in words[at / 4..].iter_mut().zip(bytes.as_chunks::<4>().0) {
                *to = u32::from_ne_bytes(*from);
            }
            pieces.push(Piece { to, from: at as u64, bytes: bytes.len() as u64 });
            at += bytes.len().next_multiple_of(256);
        }
        let _ = self.own.0.set(Some(Filled { buffer: Arc::new(buffer), pieces }));
        Ok(())
    }
}

impl Drop for Maker {
    fn drop(&mut self) {
        let _ = self.own.0.set(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recorder never waits for bytes that nobody will make.
    #[test]
    fn own_memory_of_nobody_is_nothing() {
        let own = Arc::new(Own::default());
        let there = own.clone();
        let waits = std::thread::spawn(move || there.wait().is_none());
        let _ = own.0.set(None);
        assert!(waits.join().unwrap());
        // SAFETY: null is allowed.
        assert!(unsafe { begin(std::ptr::null_mut()) }.is_none());
        assert!(nobody_made(0).is_empty());
        not_made(0x1000);
        assert!(nobody_made(0).is_empty(), "a scene that is not there is not made");
    }

    #[test]
    fn own_memory_reads_its_list() {
        let keys = parse_keys("3592426E3e9142d826b0d01bd3d53f0a # first\n# 36f04a4ed0ad1d9b\nshort\n05b6dbb5035d6a06\n");
        assert_eq!(keys.len(), 2);
        assert!(keys.contains("3592426e3e9142d8") && keys.contains("05b6dbb5035d6a06"));
    }

    #[test]
    fn the_frame_is_compared_with_itself() {
        let op = |code: u32, rest: &[u32]| [&[(rest.len() as u32 + 1) << 16 | code], rest].concat();
        let module = |constant: u32, compares: usize| {
            let mut words = vec![0; 5];
            words.extend(op(43, &[1, 10, constant]));
            words.extend(op(65, &[2, 11, 3, 4, 10]));
            words.extend(op(61, &[1, 12, 11]));
            words.extend(op(61, &[1, 13, 3]));
            (0..compares).for_each(|_| words.extend(op(171, &[5, 14, 13, 12])));
            words
        };
        let mut words = module(452, 1);
        assert!(compare_nothing(&mut words, 452));
        assert_eq!(words[words.len() - 2..], [13, 13]);
        // Another constant, or no single place: all stays as it is.
        for (constant, compares) in [(453, 1), (452, 0), (452, 2)] {
            let mut words = module(constant, compares);
            assert!(!compare_nothing(&mut words, 452));
            assert_eq!(words, module(constant, compares));
        }
    }
}
