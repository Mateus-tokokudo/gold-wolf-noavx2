//! Learn only from fence-completed world draws. Creation only consults the
//! previous session's set, never the much larger PSO recipe catalog.
use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
};

use crate::gpu::Gpu;

type Key = [u8; 32];
const MAX_KEYS: usize = 2048;
const MOST_KEYS: usize = 1 << 15;

/// Keys the list takes. Full, it learns nothing more: what is drawn for the
/// first time after that is neither warmed in the next run nor built by
/// `OLDWOLF_GFX_PRECOMPILE_WORLD=1`. `OLDWOLF_WORLD_PSO_KEYS=<n>` moves the end.
fn max_keys() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let asked = std::env::var("OLDWOLF_WORLD_PSO_KEYS").ok().and_then(|keys| keys.parse().ok());
        asked.map_or(MAX_KEYS, |keys: usize| keys.clamp(MAX_KEYS, MOST_KEYS))
    })
}
const WORLD_DRAWS: usize = 300;
const RECORD: usize = 64;

fn namespace(uuid: &[u8; 16], driver: u32, stamp: u64, eds: bool) -> blake3::Hash {
    let mut h = blake3::Hasher::new();
    h.update(b"oldwolf-world-v1");
    h.update(uuid);
    h.update(&driver.to_le_bytes());
    h.update(&stamp.to_le_bytes());
    h.update(&[eds as u8]);
    h.finalize()
}

fn record(scope: &Key, key: &Key) -> [u8; RECORD] {
    let mut bytes = [0; RECORD];
    bytes[..32].copy_from_slice(key);
    bytes[32..].copy_from_slice(blake3::keyed_hash(scope, key).as_bytes());
    bytes
}

pub(in crate::direct) struct World {
    startup: HashSet<Key>,
    accepting: AtomicBool,
    state: Mutex<State>,
}

struct State {
    scope: Key,
    file: Option<File>,
    seen: HashSet<Key>,
    frame: Option<u64>,
    draws: usize,
    mesh: bool,
    pending: HashSet<Key>,
}

impl World {
    pub(in crate::direct) fn open(gpu: &Gpu) -> Option<Arc<Self>> {
        if std::env::var_os("OLDWOLF_WORLD_PSO").is_some_and(|v| v == "0") {
            return None;
        }
        let props = &gpu.properties;
        let scope = namespace(
            &props.pipeline_cache_uuid,
            props.driver_version,
            crate::direct::bindless::build_stamp(),
            super::native::eds_enabled(gpu),
        );
        let result = crate::direct::pipeline::shader_cache_directory().and_then(|dir| {
            let dir = dir.join("native");
            fs::create_dir_all(&dir)?;
            let path = dir.join(format!("world-{}.keys", scope.to_hex()));
            let world = Self::load(&path, *scope.as_bytes())?;
            eprintln!(
                "oldwolf world PSO | verified={} path={}",
                world.startup.len(),
                path.display()
            );
            Ok(Arc::new(world))
        });
        result
            .inspect_err(|e| eprintln!("oldwolf world PSO disabled | {e:#}"))
            .ok()
    }

    /// The list that runs with another driver made (its scope is in its name),
    /// for `OLDWOLF_GFX_PRECOMPILE_WORLD_FROM`: what the world draws is the
    /// same with every driver.
    pub(in crate::direct) fn of_another_driver(path: &Path) -> io::Result<Arc<Self>> {
        let scope = path.file_stem().and_then(|name| name.to_str()?.strip_prefix("world-"));
        let scope = scope.and_then(|scope| blake3::Hash::from_hex(scope).ok()).filter(|_| path.is_file());
        let scope = scope.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no world-<scope>.keys"))?;
        Self::load(path, *scope.as_bytes()).map(Arc::new)
    }

    fn load(path: &Path, scope: Key) -> io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        if file.metadata()?.len() > (MOST_KEYS * RECORD) as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world key list exceeds limit",
            ));
        }
        let bytes = fs::read(path)?;
        let mut seen = HashSet::new();
        for chunk in bytes.chunks_exact(RECORD) {
            let key = Key::try_from(&chunk[..32]).unwrap();
            if chunk != record(&scope, &key) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "world key checksum mismatch",
                ));
            }
            seen.insert(key);
        }
        // Never extend a torn record or trust its partial key.
        let writable = bytes.len().is_multiple_of(RECORD) && bytes.len() == seen.len() * RECORD;
        let accepting = writable && seen.len() < max_keys();
        Ok(Self {
            startup: seen.clone(),
            accepting: AtomicBool::new(accepting),
            state: Mutex::new(State {
                scope,
                file: writable.then_some(file),
                seen,
                frame: None,
                draws: 0,
                mesh: false,
                pending: HashSet::new(),
            }),
        })
    }

    pub(in crate::direct) fn contains(&self, key: &Key) -> bool {
        self.startup.contains(key)
    }

    pub(in crate::direct) fn is_accepting(&self) -> bool {
        self.accepting.load(Relaxed)
    }
}

pub(in crate::direct) struct Pass {
    world: Arc<World>,
    frame: u64,
    mesh: bool,
    draws: usize,
    keys: Vec<Key>,
}

impl Pass {
    pub(in crate::direct) fn new(world: &Arc<World>, frame: u64) -> Self {
        Self {
            world: world.clone(),
            frame,
            mesh: false,
            draws: 0,
            keys: Vec::new(),
        }
    }

    pub(in crate::direct) fn emitted(&mut self, key: Key, mesh: bool) {
        self.mesh |= mesh;
        self.draws += 1;
        if super::super::native::fast_draw_record() && self.world.contains(&key) {
            return;
        }
        self.keys.push(key);
    }

    pub(in crate::direct) fn complete(&self) {
        if super::super::native::fast_draw_record() && !self.world.is_accepting() {
            return;
        }
        let mut state = self.world.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.file.is_none() || state.seen.len() >= max_keys() {
            self.world.accepting.store(false, Relaxed);
            return;
        }
        if state.frame != Some(self.frame) {
            state.frame = Some(self.frame);
            state.mesh = false;
            state.draws = 0;
            state.pending.clear();
        }
        state.draws += self.draws;
        state.mesh |= self.mesh;
        state.pending.extend(self.keys.iter().copied());
        // A menu frame with a few mesh draws must never seed the list.
        if !state.mesh || state.draws < WORLD_DRAWS {
            return;
        }
        let State {
            scope,
            seen,
            pending,
            file,
            ..
        } = &mut *state;
        let mut out = Vec::new();
        for key in pending.drain() {
            if seen.len() < max_keys() && seen.insert(key) {
                out.extend_from_slice(&record(scope, &key));
            }
        }
        if !out.is_empty()
            && let Some(writer) = file
            && let Err(e) = writer.write_all(&out)
        {
            eprintln!("oldwolf world PSO recording stopped | {e}");
            *file = None;
        }
        if file.is_none() || seen.len() >= max_keys() {
            self.world.accepting.store(false, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_retired_world_draws_seed_the_next_launch() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("world.keys");
        let world = Arc::new(World::load(&path, [0; 32])?);
        let mut menu = Pass::new(&world, 1);
        for _ in 0..16 {
            menu.emitted([1; 32], true);
        }
        menu.complete();
        let mut non_mesh = Pass::new(&world, 2);
        for _ in 0..400 {
            non_mesh.emitted([2; 32], false);
        }
        non_mesh.complete();
        let mut aborted = Pass::new(&world, 3);
        for _ in 0..500 {
            aborted.emitted([3; 32], true);
        }
        drop(aborted);
        assert_eq!(fs::metadata(&path)?.len(), 0);

        let mut first = Pass::new(&world, 4);
        for _ in 0..299 {
            first.emitted([4; 32], false);
        }
        first.complete();
        assert_eq!(fs::metadata(&path)?.len(), 0);
        let mut second = Pass::new(&world, 4);
        second.emitted([5; 32], true);
        second.complete();
        let mut third = Pass::new(&world, 4);
        third.emitted([5; 32], false);
        third.emitted([6; 32], false);
        third.complete();
        assert!(!world.contains(&[4; 32]));
        drop(world);
        let next = World::load(&path, [0; 32])?;
        assert_eq!(next.startup, HashSet::from([[4; 32], [5; 32], [6; 32]]));
        assert_eq!(fs::metadata(&path)?.len(), (3 * RECORD) as u64);
        Ok(())
    }

    #[test]
    fn a_list_is_read_by_the_scope_in_its_name() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let (scope, key) = (blake3::hash(b"the other driver"), [7; 32]);
        let path = dir.path().join(format!("world-{}.keys", scope.to_hex()));
        assert!(World::of_another_driver(&path).is_err() && !path.exists(), "none is made");
        fs::write(&path, record(scope.as_bytes(), &key))?;
        let world = World::of_another_driver(&path)?;
        assert!(world.contains(&key) && !world.contains(&[8; 32]));
        let renamed = dir.path().join(format!("world-{}.keys", blake3::hash(b"a third").to_hex()));
        fs::copy(&path, &renamed)?;
        assert!(World::of_another_driver(&renamed).is_err(), "not the list of that scope");
        Ok(())
    }

    #[test]
    fn incompatible_corrupt_and_torn_entries_never_warm() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("world.keys");
        let scope = *namespace(&[1; 16], 2, 3, true).as_bytes();
        let good = record(&scope, &[9; 32]);
        fs::write(&path, good)?;
        for other in [
            namespace(&[0; 16], 2, 3, true),
            namespace(&[1; 16], 3, 3, true),
            namespace(&[1; 16], 2, 4, true),
            namespace(&[1; 16], 2, 3, false),
        ] {
            assert!(World::load(&path, *other.as_bytes()).is_err());
        }
        fs::write(&path, &good[..63])?;
        let torn = World::load(&path, scope)?;
        assert!(torn.startup.is_empty());
        assert!(torn.state.lock().unwrap().file.is_none());
        let mut corrupt = good;
        corrupt[18] ^= 1;
        fs::write(&path, corrupt)?;
        assert!(World::load(&path, scope).is_err());
        fs::write(&path, vec![0; MAX_KEYS * RECORD + 1])?;
        assert!(World::load(&path, scope).is_err());
        Ok(())
    }
}
