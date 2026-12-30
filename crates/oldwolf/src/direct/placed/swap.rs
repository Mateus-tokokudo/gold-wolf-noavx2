//! Pictures of ours in place of textures of the title (`TEX_SWAP`).
//!
//! `OLDWOLF_SWAP_DIR` has `swaps.txt`: a line `ps <16 hex>` names a pixel
//! shader whose textures are written to `found/`, a line `<key> <file>` puts
//! the picture in that file in place of the texture with that key, a line
//! `want <key>` writes the whole texture to `found/`, and a line `all yes`
//! writes a small copy of every picture that is loaded. The key is
//! the hash of the level that is 16 blocks long, so it does not depend on
//! where the texture lies or how many levels are there. A new number reads the
//! list again and has the textures of those shaders copied again.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::atomic::{AtomicI64, AtomicU32},
};

use super::*;

const MAGIC: &[u8; 4] = b"GWT1";
/// Blocks along the longer side of the level the key is made of.
const KEY_BLOCKS: u32 = 16;
/// Draws looked at for each number.
const DRAWS: u32 = 24;

/// Levels from the largest, blocks row after row.
#[derive(Debug, PartialEq, Eq)]
struct Picture {
    element: u32,
    block: u32,
    format: u32,
    /// Width and height in blocks, and the bytes.
    levels: Vec<(u32, u32, Vec<u8>)>,
}

impl Picture {
    fn parse(raw: &[u8]) -> Option<Self> {
        let word = |at: usize| Some(u32::from_le_bytes(raw.get(at..at + 4)?.try_into().ok()?));
        if raw.get(..4)? != MAGIC {
            return None;
        }
        let (element, block, format, count) = (word(4)?, word(8)?, word(12)?, word(16)?);
        let mut at = 20;
        let mut levels = Vec::new();
        for _ in 0..count.min(16) {
            let (width, height) = (word(at)?, word(at + 4)?);
            let bytes = (width as usize).checked_mul(height as usize)?.checked_mul(element as usize)?;
            levels.push((width, height, raw.get(at + 8..(at + 8).checked_add(bytes)?)?.to_vec()));
            at += 8 + bytes;
        }
        Some(Self { element, block, format, levels })
    }

    fn write(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        for word in [self.element, self.block, self.format, self.levels.len() as u32] {
            out.extend(word.to_le_bytes());
        }
        for (width, height, bytes) in &self.levels {
            out.extend(width.to_le_bytes());
            out.extend(height.to_le_bytes());
            out.extend(bytes);
        }
        out
    }

    fn level(&self, width: u32, height: u32) -> Option<&[u8]> {
        self.levels.iter().find(|level| (level.0, level.1) == (width, height)).map(|level| &level.2[..])
    }
}

fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

#[derive(Default)]
struct List {
    number: i64,
    dir: PathBuf,
    programs: Vec<String>,
    wants: Vec<u64>,
    all: bool,
    pictures: HashMap<u64, Arc<Picture>>,
}

impl List {
    fn read(dir: &Path, number: i64) -> Self {
        let mut list = Self { number, dir: dir.to_owned(), ..Self::default() };
        let text = std::fs::read_to_string(dir.join("swaps.txt")).unwrap_or_default();
        for line in text.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
            let Some((what, value)) = line.split_once(' ') else { continue };
            let value = value.trim();
            if what == "ps" {
                list.programs.push(value.to_ascii_lowercase());
            } else if what == "want" {
                list.wants.extend(u64::from_str_radix(value, 16));
            } else if what == "all" {
                list.all = true;
            } else if let Ok(key) = u64::from_str_radix(what, 16) {
                match std::fs::read(dir.join(value)).ok().and_then(|raw| Picture::parse(&raw)) {
                    Some(picture) => drop(list.pictures.insert(key, Arc::new(picture))),
                    None => eprintln!("oldwolf swap | {value} cannot be read"),
                }
            }
        }
        eprintln!("oldwolf swap | number={number} programs={} pictures={}", list.programs.len(), list.pictures.len());
        list
    }
}

/// The list for the number that is set now.
fn list() -> Option<Arc<List>> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    static LIST: RwLock<Option<Arc<List>>> = RwLock::new(None);
    let number = crate::live::int(crate::live::Id::TexSwap);
    if number == 0 {
        return None;
    }
    let dir = DIR.get_or_init(|| std::env::var_os("OLDWOLF_SWAP_DIR").map(PathBuf::from)).as_ref()?;
    let is = |list: &Option<Arc<List>>| list.clone().filter(|list| list.number == number);
    if let Some(list) = is(&LIST.read().unwrap_or_else(|e| e.into_inner())) {
        return Some(list);
    }
    let mut kept = LIST.write().unwrap_or_else(|e| e.into_inner());
    if is(&kept).is_none() {
        *kept = Some(Arc::new(List::read(dir, number)));
    }
    kept.clone()
}

/// Whether the textures of a draw with this program are asked for.
pub(in crate::direct) fn asks(program: &str) -> bool {
    static NUMBER: AtomicI64 = AtomicI64::new(0);
    static LEFT: AtomicU32 = AtomicU32::new(0);
    let number = crate::live::int(crate::live::Id::TexSwap);
    if number == 0 || (NUMBER.load(Ordering::Relaxed) == number && LEFT.load(Ordering::Relaxed) == 0) {
        return false;
    }
    let Some(list) = list() else { return false };
    if NUMBER.swap(number, Ordering::Relaxed) != number {
        LEFT.store(if list.programs.is_empty() { 0 } else { DRAWS }, Ordering::Relaxed);
    }
    let ps = program.split("ps=").nth(1).and_then(|ps| ps.get(..16));
    ps.is_some_and(|ps| list.programs.iter().any(|program| program == ps))
        && LEFT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(1)).is_ok()
}

/// A look at every texture the title has a descriptor of, once for a number.
pub(in crate::direct) struct Walk {
    list: Arc<List>,
    seen: HashSet<*const Texture>,
    small: Vec<u8>,
    began: Instant,
}

impl Walk {
    pub(in crate::direct) fn due() -> Option<Self> {
        static LAST: AtomicI64 = AtomicI64::new(0);
        let list = list().filter(|list| list.all || !list.wants.is_empty() || !list.pictures.is_empty())?;
        (LAST.swap(list.number, Ordering::Relaxed) != list.number)
            .then(|| Self { list, seen: HashSet::new(), small: Vec::new(), began: Instant::now() })
    }

    pub(in crate::direct) fn look(&mut self, texture: &Arc<Texture>) {
        if !self.seen.insert(Arc::as_ptr(texture)) || !texture.may_be_swapped() {
            return;
        }
        let Ok(small) = texture.plain_levels(Some(KEY_BLOCKS)) else { return };
        let Some(key) = small.levels.first().map(|level| hash(&level.2)) else { return };
        if self.list.pictures.contains_key(&key) {
            texture.again.store(true, Ordering::Release);
        }
        if self.list.wants.contains(&key) {
            texture.write_found(&self.list, key);
        }
        if self.list.all {
            self.small.extend(key.to_le_bytes());
            for word in [texture.desc.width as u32, texture.desc.height] {
                self.small.extend(word.to_le_bytes());
            }
            self.small.extend(small.write());
        }
    }

    pub(in crate::direct) fn done(self) {
        if self.list.all
            && let Err(error) = std::fs::write(self.list.dir.join("all.bin"), &self.small)
        {
            eprintln!("oldwolf swap | {error}");
        }
        eprintln!("oldwolf swap | looked at {} textures in {} ms", self.seen.len(), self.began.elapsed().as_millis());
    }
}

impl Texture {
    /// Pictures in BC1, BC3 or BC7 from 128 pixels on.
    fn may_be_swapped(&self) -> bool {
        matches!(self.desc.format, 70..=72 | 76..=78 | 97..=99) && self.desc.width.max(u64::from(self.desc.height)) >= 128
    }

    /// The levels as the title has them, without tiles; what is not there is
    /// left out.
    fn plain_levels(&self, only: Option<u32>) -> Result<Picture> {
        ensure!(self.desc.dimension == 3 && self.desc.depth_or_array_size == 1, "not a plain texture");
        let extent = vk::Extent2D { width: u32::try_from(self.desc.width)?, height: self.desc.height };
        let element = self.layout.desc.element_bytes;
        let mut levels = Vec::new();
        let (mips, offsets, _) = self.footprint_of(extent, 1, 1, false, 0, self.first..self.last, u32::MAX)?;
        for mip in mips.iter().filter(|mip| only.is_none_or(|blocks| mip.width.max(mip.height) == blocks)) {
            let mut tiled = vec![0; (mip.source.end - mip.source.start) as usize];
            if crate::copy_backing::read(self.address + mip.source.start, &mut tiled).is_err() {
                continue;
            }
            let mut plain = Vec::with_capacity((mip.width * mip.height * element) as usize);
            for at in spots(mip, &offsets) {
                let at = (u64::from(at) - mip.source.start) as usize;
                plain.extend(tiled.get(at..at + element as usize).context("block outside its level")?);
            }
            levels.push((mip.width, mip.height, plain));
        }
        Ok(Picture { element, block: self.layout.desc.block, format: self.desc.format, levels })
    }

    fn swap_key(&self) -> Option<u64> {
        let picture = self.plain_levels(Some(KEY_BLOCKS)).ok()?;
        Some(hash(&picture.levels.first()?.2))
    }

    /// Has the texture copied again, and writes it to `found/` once.
    pub(in crate::direct) fn found_for_swap(&self) {
        static DONE: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
        let (Some(list), Some(key)) = (list(), self.swap_key()) else { return };
        if list.pictures.contains_key(&key) {
            self.again.store(true, Ordering::Release);
        }
        if DONE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(key) {
            self.write_found(&list, key);
        }
    }

    fn write_found(&self, list: &List, key: u64) {
        let Ok(picture) = self.plain_levels(None) else { return };
        let sizes: Vec<_> = picture.levels.iter().map(|level| (level.0, level.1)).collect();
        eprintln!("oldwolf swap | found key={key:016x} format={} {}x{} at={:#x} levels={sizes:?}",
            self.desc.format, self.desc.width, self.desc.height, self.address);
        let dir = list.dir.join("found");
        let _ = std::fs::create_dir_all(&dir);
        let name = format!("{key:016x}_{}_{}x{}.gwt", self.desc.format, self.desc.width, self.desc.height);
        if let Err(error) = std::fs::write(dir.join(name), picture.write()) {
            eprintln!("oldwolf swap | {error}");
        }
    }

    /// `prepared` with our picture as its source, if there is one for it.
    pub(super) fn swapped(&self, device: &Device, prepared: PreparedSource) -> Result<PreparedSource> {
        let Some(list) = list().filter(|list| !list.pictures.is_empty() && self.may_be_swapped()) else {
            return Ok(prepared);
        };
        let Some((key, picture)) = self.swap_key().and_then(|key| Some((key, list.pictures.get(&key)?))) else {
            return Ok(prepared);
        };
        let element = self.layout.desc.element_bytes as usize;
        let mut filled = Vec::new();
        for mip in &prepared.mips {
            let level = (picture.element as usize == element && mip.slices == 1)
                .then(|| picture.level(mip.width, mip.height)).flatten();
            let Some(level) = level else {
                eprintln!("oldwolf swap | key={key:016x} has no level {}x{}", mip.width, mip.height);
                return Ok(prepared);
            };
            filled.push(level);
        }
        let size = prepared.source_len.next_multiple_of(4);
        let own = Arc::new(Buffer::new(&device.gpu, size, Placement::Mapped)?);
        let ptr = own.mapping().context("swapped texture is not mapped")?;
        // SAFETY: the buffer is new, mapped and of this size.
        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<u8>(), size as usize) };
        bytes.fill(0);
        for (mip, level) in prepared.mips.iter().zip(filled) {
            put(bytes, spots(mip, &prepared.offsets), level, element)?;
        }
        eprintln!("oldwolf swap | key={key:016x} shown, {} levels", prepared.mips.len());
        Ok(PreparedSource { source: own, source_offset: 0, source_len: size, ..prepared })
    }
}

/// Where each block of a level lies, row after row.
fn spots<'a>(mip: &'a Mip, offsets: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
    let (columns, rows) = offsets[mip.first_offset..].split_at(mip.width as usize);
    rows[..mip.height as usize].iter().flat_map(move |row| columns.iter().map(move |column| row.wrapping_add(*column)))
}

fn put(bytes: &mut [u8], spots: impl Iterator<Item = u32>, level: &[u8], element: usize) -> Result<()> {
    for (at, block) in spots.zip(level.chunks_exact(element)) {
        let at = at as usize;
        bytes.get_mut(at..at + element).context("block outside the source")?.copy_from_slice(block);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mip(width: u32, height: u32) -> Mip {
        Mip {
            width, height, slices: 1, first_offset: 1, linear: 0, region: vk::BufferImageCopy::default(), level: 0,
            source: 0..u64::from(width * height * 8),
        }
    }

    #[test]
    fn a_picture_survives_its_file() {
        let picture = Picture { element: 8, block: 4, format: 71, levels: vec![(2, 1, (0..16).collect()), (1, 1, vec![7; 8])] };
        let raw = picture.write();
        assert_eq!(Picture::parse(&raw), Some(picture));
        assert_eq!(Picture::parse(&raw[..raw.len() - 1]), None, "cut off");
        assert_eq!(Picture::parse(b"DDS "), None);
    }

    #[test]
    fn the_list_is_read_line_by_line() {
        let dir = std::env::temp_dir().join(format!("oldwolf-swap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let picture = Picture { element: 8, block: 4, format: 71, levels: vec![(1, 1, vec![7; 8])] };
        std::fs::write(dir.join("a.gwt"), picture.write()).unwrap();
        std::fs::write(dir.join("swaps.txt"), "# ours\nps 94D281151CA58B4F\nwant 00ff\nall yes\n1a a.gwt\n1b gone.gwt\n").unwrap();
        let list = List::read(&dir, 3);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((list.number, &list.programs[..], &list.wants[..], list.all), (3, &["94d281151ca58b4f".to_owned()][..], &[255][..], true));
        assert_eq!(list.pictures.keys().collect::<Vec<_>>(), [&0x1a], "one that cannot be read is left out");
    }

    #[test]
    fn blocks_go_where_the_table_says() {
        // The first word belongs to another level; the second column lies in front.
        let offsets = [99, 0, 8u32.wrapping_neg(), 8, 24];
        let spots: Vec<_> = spots(&mip(2, 2), &offsets).collect();
        assert_eq!(spots, [8, 0, 24, 16]);
        let level: Vec<u8> = (0..32).collect();
        let mut bytes = [0; 32];
        put(&mut bytes, spots.iter().copied(), &level, 8).unwrap();
        let back: Vec<u8> = spots.iter().flat_map(|&at| bytes[at as usize..at as usize + 8].to_vec()).collect();
        assert_eq!(back, level);
        assert!(put(&mut bytes[..24], spots.iter().copied(), &level, 8).is_err());
    }
}
