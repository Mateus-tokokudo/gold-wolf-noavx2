use std::{
    collections::HashSet,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::PathBuf,
    sync::{Mutex, OnceLock},
};

struct Capture {
    dir: PathBuf,
    keys: HashSet<blake3::Hash>,
    bytes: usize,
    omitted: usize,
}

const MAX_BYTES: usize = 1024 * 1024 * 1024;
const MAX_ENTRIES: usize = 80_000;

pub(in crate::direct::pipeline) unsafe fn compute(
    root: crate::com::This, identity: [u8; 16], shader: &[u8], packet: &[u8], why: &str,
) {
    if enabled() {
        unsafe { super::root::with_payload(root, |signature| {
            record("compute-recipe", identity, &[shader, signature, packet, why.as_bytes()]);
        }) };
    }
}

pub(super) fn enabled() -> bool {
    capture().is_some()
}

fn capture() -> Option<&'static Mutex<Capture>> {
    static CAPTURE: OnceLock<Option<Mutex<Capture>>> = OnceLock::new();
    CAPTURE.get_or_init(|| {
        if std::env::var_os("OLDWOLF_CAPTURE_NATIVE_MISSES").is_some_and(|v| v == "0") {
            return None;
        }
        let dir = std::env::var_os("OLDWOLF_NATIVE_MISS_DIR").filter(|v| !v.is_empty())
            .map(PathBuf::from).or_else(|| Some(PathBuf::from(std::env::var_os("OLDWOLF_DUMP_PROGRAMS")?).join("native-misses")))?;
        if let Err(error) = fs::create_dir_all(&dir) {
            eprintln!("oldwolf native miss capture | {} | {error}", dir.display());
            return None;
        }
        Some(Mutex::new(Capture { dir, keys: HashSet::new(), bytes: 0, omitted: 0 }))
    }).as_ref()
}

pub(super) fn record(kind: &str, identity: [u8; 16], data: &[&[u8]]) {
    let Some(capture) = capture() else {
        return;
    };

    let mut hash = blake3::Hasher::new();
    hash.update(kind.as_bytes());
    hash.update(&identity);
    let mut header = Vec::with_capacity(24 + 4 * data.len());
    header.extend_from_slice(b"OWM1");
    header.extend_from_slice(&identity);
    header.extend_from_slice(&(data.len() as u32).to_le_bytes());
    for bytes in data {
        let len = (bytes.len() as u32).to_le_bytes();
        header.extend_from_slice(&len);
        hash.update(&len);
        hash.update(bytes);
    }
    let key = hash.finalize();
    let size = header.len() + data.iter().map(|bytes| bytes.len()).sum::<usize>();
    let mut capture = capture.lock().unwrap_or_else(|error| error.into_inner());
    if capture.keys.contains(&key) {
        return;
    }
    if capture.keys.len() >= MAX_ENTRIES || capture.bytes + size > MAX_BYTES {
        capture.omitted += 1;
        if capture.omitted.is_power_of_two() {
            eprintln!("oldwolf native miss capture limit | bytes={} entries={} omitted={}",
                capture.bytes, capture.keys.len(), capture.omitted);
        }
        return;
    }
    let path = capture.dir.join(format!("{kind}-{:032x}-{key}.owmiss", u128::from_be_bytes(identity)));
    let result = (|| -> io::Result<()> {
        let mut file = OpenOptions::new().write(true).create_new(true).open(&path)?;
        let written = file.write_all(&header).and_then(|()| {
            for bytes in data {
                file.write_all(bytes)?;
            }
            Ok(())
        });
        if written.is_err() {
            drop(file);
            let _ = fs::remove_file(&path);
        }
        written
    })();
    if let Err(error) = result && error.kind() != io::ErrorKind::AlreadyExists {
        eprintln!("oldwolf native miss capture | {} | {error}", path.display());
        return;
    }
    capture.keys.insert(key);
    capture.bytes += size;
    if capture.keys.len().is_power_of_two() {
        eprintln!("oldwolf native miss capture | entries={} bytes={} path={}",
            capture.keys.len(), capture.bytes, path.display());
    }
}
