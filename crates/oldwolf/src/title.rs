mod mips;
mod own_trees;
mod tree_make;
mod trees;
pub(crate) mod watchdog;
pub(crate) mod window_wait;

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex},
};

use anyhow::{Context, Result, ensure};
use victory_hle::{HleResolver, HostPolicy, modules::files, runtime};
use victory_loader::{BindReport, LoadedImage, UnimplementedPolicy, WithTitleDlls};

use crate::guest;
pub(crate) use own_trees::empty_scene;

pub(crate) fn run(input: &Path, execute: bool) -> Result<()> {
    let exe = std::fs::canonicalize(input).with_context(|| format!("find {}", input.display()))?;
    // Not verbatim (`\\?\D:\...`): the title asks for `G:\.\data\...`, and a
    // verbatim host path keeps the `.`, so every such open fails (the 46
    // base texture packs never registered; +0x3e42541 then misses a key).
    let exe = match exe.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(plain) if plain.as_bytes().get(1) == Some(&b':') => PathBuf::from(plain),
        _ => exe,
    };
    let title_dir = exe.parent().context("title executable has no parent")?;
    // `OLDWOLF_SERIES_S=1`: the title is told it runs on a Series S, with that
    // console's memory. Without it, a Series X.
    if std::env::var_os("OLDWOLF_SERIES_S").is_some_and(|v| v == "1") {
        victory_core::console::set(victory_core::console::Console::SeriesS);
    }
    eprintln!("oldwolf console | {}", victory_core::console::current().name());
    let binary = std::env::current_exe()?;
    let state = binary
        .parent()
        .context("Oldwolf binary has no parent")?
        .join("oldwolf-title");
    let images = state.join("images");
    std::fs::create_dir_all(&images)?;
    let host = HostPolicy::default();
    let resolver = window_wait::Resolver(guest::install(host.clone())?);

    // The title is built for Zen 2 (AVX2/FMA/BMI). On a pre-Haswell CPU
    // the ivy_bridge translator rewrites those instructions at load time
    // (see victory_loader::ivy_bridge); without it, AVX2 is required.
    ensure!(
        !execute
            || std::is_x86_feature_detected!("avx2")
            || victory_loader::ivy_bridge::enabled(),
        "title execution requires AVX2 (or the Ivy Bridge translator: unset GOLDWOLF_IVY_BRIDGE=0)"
    );
    if execute && !std::is_x86_feature_detected!("avx2") {
        println!("ivy-bridge     host lacks AVX2; static binary translation enabled");
    }
    if execute {
        crate::loading::start();
    }
    let original = std::fs::read(&exe).with_context(|| format!("read {}", exe.display()))?;
    let mut prepared = victory_loader::prepare(&original).context("prepare title image")?;
    let owns_display_pool = prepare_display_pool(&mut prepared)?;
    place_traps(&mut prepared)?;
    let image = victory_loader::load(&prepared, &images).context("map title image")?;
    let hash = prepared.original_hash.to_hex();
    println!("oldwolf mapped title | base={:#x} | hash={hash}", image.base());
    drop(prepared);
    drop(original);
    runtime::set_main_image(image.base());
    window_wait::track_title_poll(&image, hash.as_str());
    crate::memory_trace::install(image.base(), hash.as_str());
    runtime::set_image_path(image.base(), &exe);

    let wanted = |name: &str| title_dll(&host, name);
    let dlls = victory_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)
        .context("map title DLLs")?;
    for (name, dll) in &dlls {
        runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // VICTORY_SKIP_MOVIES=1 (the launcher's default for the legacy layer):
    // non-looping movies end on their first tick.
    let with_dlls = victory_hle::modules::bink::SkipMovies::from_env(&with_dlls, &dlls);
    let bindings = trees::Resolver(&with_dlls);
    for (name, dll) in &dlls {
        show_bindings(
            name,
            dll.bind_imports(&bindings, UnimplementedPolicy::Trap)?,
        );
    }
    show_bindings(
        "title",
        image.bind_imports(&bindings, UnimplementedPolicy::Trap)?,
    );
    drop(with_dlls);
    if !execute {
        println!("oldwolf bind complete | title entry and TLS callbacks were not invoked");
        return Ok(());
    }

    // The title uses G: for the package and T: for temporary files. Keep saves,
    // cache and logs local to this Oldwolf binary during bring-up.
    let temp = state.join("temp");
    std::fs::create_dir_all(&temp)?;
    files::mount_at('G', title_dir);
    files::mount_at('T', &temp);
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let mut title = runtime::Title::from_manifest(&manifest);
    title.storage = state.join("data").join(format!("{:08X}", title.id));
    std::fs::create_dir_all(&title.storage)?;
    runtime::set_title(title);
    runtime::use_console_timers();
    // A save on its way to disk gets there before the game ends.
    victory_loader::set_before_thread_shutdown(victory_hle::modules::xgamesave::settle);
    victory_loader::report_crashes();
    victory_loader::log_crashes_to(state.join("crashes.log"));
    let late = LateDlls {
        host,
        title_dir: title_dir.to_owned(),
        images,
        mapped: Mutex::new(dlls.clone()),
        attach: AttachLock::default(),
    };
    runtime::set_title_dll_loader(Box::new(move |name| {
        late.load(name).map_err(|e| format!("{e:#}"))
    }));
    println!("oldwolf entering title | storage={}", state.display());
    if std::env::var_os("VICTORY_RANGE_LOCK").is_none_or(|v| v != "0") {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and no title thread runs yet.
        unsafe { victory_loader::range_allocator::apply(image.base(), size) };
    }
    // SAFETY: title code has not started yet and the loader owns this image.
    unsafe {
        let size = image.info().size_of_image as usize;
        if std::env::var_os("OLDWOLF_RX580_OUTPUT").is_some_and(|v| v == "1") {
            if owns_display_pool {
                victory_loader::resolution::apply_single_plane_asked(image.base(), size);
            } else {
                eprintln!("oldwolf RX 580 output profile unavailable | unknown display pool build");
            }
        }
        victory_loader::stream_pool::apply_asked(image.base(), size);
        mips::install_asked(hash.as_str(), image.base());
        victory_loader::write_sites::apply_asked("title", image.base(), size);
        crate::title_look::install(image.base(), image.info().size_of_image, image.info().timestamp);
        crate::title_fast::install(image.base(), image.info().size_of_image, image.info().timestamp);
    }
    crate::direct::shader_archive::start(title_dir.join("shaders.rpf"));
    peek_lod_lights(image.base());
    peek_ttpf(image.base());
    button_prompts(&image, victory_game::identify(&hash));
    frame_rate(&image);
    if victory_game::identify(&hash).is_some() {
        // Mouse camera, map and menu cursor. SAFETY: the image is mapped and bound, no title thread runs yet.
        unsafe { victory_hle::mousehook::install(image.base()) };
        println!("oldwolf mouse | native={}", victory_hle::modules::gameinput::native_mouse_enabled());
    }
    crate::trainer::start(title_dir, image.base(), u64::from(image.info().size_of_image), image.info().timestamp);
    // Rewrite CPU instructions the host lacks (AVX2/FMA/BMI1/2/LZCNT/...)
    // in the title and every loaded title DLL. Last, after every hook and
    // byte-pattern patch above has found the original code, and before any
    // title thread runs. No-op on a CPU with all the features.
    // SAFETY: mapped and bound images, no title thread started yet.
    unsafe {
        let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
        victory_loader::ivy_bridge::install_image(&exe_name, &image)?;
        for (name, dll) in &dlls {
            victory_loader::ivy_bridge::install_image(name, dll)?;
        }
    }
    // SAFETY: title imports are bound, DLLs are mapped in dependency order,
    // and this branch is reachable only through the lead's explicit command.
    let image = Arc::new(image);
    let _watchdog = watchdog::Worker::start(image.clone(), victory_game::identify(&hash));
    let thread = unsafe { image.spawn_main(dlls)? };
    let code = thread
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("oldwolf title exited | code={code}");
    Ok(())
}

/// The title's 30 fps (`VICTORY_FRAME_INTERVAL_MS`, off without it): its
/// rate setting reads become the asked rate (`VICTORY_TITLE_FPS` overrides,
/// `off` keeps 30), so its frame time, own limiter and simulation step follow;
/// our clock ticks at the interval (`frame`).
fn frame_rate(image: &LoadedImage) {
    use victory_loader::frame_rate::{Patched, SITES, apply, asked_interval_ms, title_rate};
    let Some(ms) = asked_interval_ms() else { return };
    let Some(rate) = title_rate(ms, std::env::var("VICTORY_TITLE_FPS").ok().as_deref()) else {
        println!("oldwolf frame rate | clock {ms} ms, title keeps its 30");
        return;
    };
    // SAFETY: the image stays mapped and no title thread runs yet.
    let done = unsafe { apply(image.base(), image.info().size_of_image as usize, rate, &SITES) };
    let patched = done.iter().filter(|d| **d == Patched::Done).count();
    println!("oldwolf frame rate | clock {ms} ms, title rate {rate} ({patched}/{} sites)", SITES.len());
}

/// Keyboard key caps in the title's button prompts (`VICTORY_CONTROLS`
/// `auto|keyboard|pad`, `VICTORY_PROMPTS=keys|gamepad` overrides): the icon
/// movie is redrawn once on the loading thread, so the frame pays nothing.
fn button_prompts(image: &LoadedImage, build: Option<&victory_game::KnownBuild>) {
    use victory_hle::modules::gameinput::{self, Controls};
    let force = std::env::var("VICTORY_PROMPTS").ok().map(|v| v.trim().to_ascii_lowercase());
    let force_keys = matches!(force.as_deref(), Some("keys" | "keyboard" | "1"));
    if matches!(force.as_deref(), Some("gamepad" | "pad" | "xbox" | "0"))
        || (!force_keys && gameinput::controls() == Controls::Pad)
    {
        println!("oldwolf prompts | gamepad pictures");
        return;
    }
    let Some(build) = build else {
        println!("oldwolf prompts | gamepad pictures: unknown build");
        return;
    };
    gameinput::init_bindings();
    if let Some(keys) = gameinput::prompt_keys() {
        victory_game::prompts::use_bound_keys(keys);
    }
    victory_game::prompts::hook::set_enabled_check(gameinput::should_show_key_prompts);
    // SAFETY: the BLAKE3 matched this build, imports are bound and no title
    // thread runs yet.
    match unsafe { victory_game::prompts::hook::install(image, build.key_prompts) } {
        Ok(()) => println!("oldwolf prompts | key caps hook placed"),
        Err(refused) => println!("oldwolf prompts | gamepad pictures: {refused}"),
    }
}

fn title_dll(policy: &HostPolicy, name: &str) -> bool {
    !guest::DLL.eq_ignore_ascii_case(name)
        && !policy.allows(name)
        && !victory_hle::registry()
            .iter()
            .any(|module| module.serves(name))
}

/// `OLDWOLF_TRAP=<rva>,<rva>...`: an `int3` at each image offset, so the
/// first one reached names the path the title took (diagnostics only).
fn place_traps(image: &mut victory_loader::PreparedImage) -> Result<()> {
    let Ok(list) = std::env::var("OLDWOLF_TRAP") else {
        return Ok(());
    };
    for item in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let rva = u32::from_str_radix(item.trim_start_matches("0x"), 16)
            .with_context(|| format!("OLDWOLF_TRAP entry {item}"))?;
        let offset = image.info.rva_to_file_offset(rva)
            .with_context(|| format!("OLDWOLF_TRAP {rva:#x} is outside the image"))? as usize;
        image.bytes[offset] = 0xcc;
        println!("oldwolf trap | rva={rva:#x}");
    }
    Ok(())
}

/// `OLDWOLF_PEEK_LOD=1` (diagnostics): logs the lod_lights effect's program
/// table (+0x8981ef0, read at +0x1dc5c94) twice a second, to see which
/// entry the null read at +0xb5a5f8 takes.
/// `OLDWOLF_PEEK_TTPF=<key hex>`: every second, the title's texture pack
/// registry (module count +0x929cf18, modules +0x929cf20; each: keys +0x10,
/// count +0x20) and which module holds the key (diagnostics only).
fn peek_ttpf(base: usize) {
    let Some(key) = std::env::var("OLDWOLF_PEEK_TTPF")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
    else {
        return;
    };
    std::thread::spawn(move || {
        let rd = |at: usize| unsafe { (at as *const u64).read_volatile() };
        let mut last = String::new();
        for _ in 0..600 {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let n = rd(base + 0x929cf18) as u32 as usize;
            let mut line = format!("oldwolf ttpf | modules={n}");
            let mut hit = None;
            for m in 0..n.min(256) {
                let module = rd(base + 0x929cf20 + m * 8) as usize;
                if module == 0 {
                    line += &format!(" {m}=null");
                    continue;
                }
                let (keys, count) = (rd(module + 0x10) as usize, rd(module + 0x20) as u32 as usize);
                line += &format!(" {m}={count}");
                if keys != 0 && (0..count).any(|i| rd(keys + i * 8) == key) {
                    hit = Some(m);
                }
            }
            line += &format!(" | key in {hit:?}");
            if line != last {
                println!("{line}");
                last = line;
            }
        }
    });
}

fn peek_lod_lights(base: usize) {
    if std::env::var_os("OLDWOLF_PEEK_LOD").is_none_or(|v| v != "1") {
        return;
    }
    std::thread::spawn(move || {
        let rd = |at: usize| unsafe { (at as *const u64).read_volatile() };
        let mut last = String::new();
        for _ in 0..200_000 {
            std::thread::sleep(std::time::Duration::from_micros(500));
            let effect = rd(base + 0x8981ef0) as usize;
            if effect == 0 {
                continue;
            }
            let techs = rd(base + 0x8981ef8) & 0xff_ffff;
            let count = (rd(effect + 0xcf8) >> 16) as usize & 0xffff;
            let (c60, c68, c78) = (rd(effect + 0xc60) as usize, rd(effect + 0xc68) as usize, rd(effect + 0xc78) as usize);
            let mut line = format!("oldwolf lod_lights | effect={effect:#x} techs={techs:06x} programs={count}");
            for t in 0..3 {
                let tech = (techs >> (t * 8)) & 0xff;
                let word = unsafe { ((c68 + tech as usize * 4) as *const u32).read_volatile() };
                line += &format!(" t{t}={tech}:{word:#x}->{}", (word >> 15) & 0x1ff);
            }
            line += " | c78:";
            for i in 0..count.min(48) {
                line += &format!(" {i}={:x}", rd(c78 + i * 8));
            }
            line += &format!(" | c60[0..8]:");
            for i in 0..8 {
                line += &format!(" {:x}", rd(c60 + i * 8));
            }
            if line != last {
                println!("{line}");
                last = line;
            }
        }
    });
}

fn prepare_display_pool(image: &mut victory_loader::PreparedImage) -> Result<bool> {
    if image.original_hash.to_hex().as_str()
        != "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93"
    {
        return Ok(false);
    }
    // Four full-size RGBA8 surfaces (two output, two interface), with each
    // 3840x2160 surface padded to 510 console 64 KiB tiles.
    const CAPACITY: u32 = 128 << 20;
    let capacity = CAPACITY.to_le_bytes();
    let sites: [(u32, &[u8], &[(usize, &[u8])]); 2] = [
        (
            0x247ad45,
            &[0xb8, 0, 0, 0x20, 0x05, 0xb9, 0, 0, 0, 0x04],
            &[(1, &capacity), (6, &capacity)],
        ),
        (
            0x247af25,
            &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0, 0x76, 1, 0xcc],
            &[(2, &capacity)],
        ),
    ];
    for (rva, expected, writes) in sites {
        let offset = image.info.rva_to_file_offset(rva)
            .with_context(|| format!("missing Oldwolf display pool site {rva:#x}"))? as usize;
        let code = image.bytes.get_mut(offset..offset + expected.len())
            .with_context(|| format!("truncated Oldwolf display pool site {rva:#x}"))?;
        ensure!(code == expected, "unexpected Oldwolf display pool bytes at {rva:#x}");
        for &(at, bytes) in writes {
            code[at..at + bytes.len()].copy_from_slice(bytes);
        }
    }
    println!("oldwolf display pool | capacity={CAPACITY} output-and-interface-surfaces=4");
    Ok(true)
}

fn show_bindings(name: &str, report: BindReport) {
    println!(
        "oldwolf bind {name} | hle={} host={} title={} unresolved={}",
        report.hle,
        report.host,
        report.title,
        report.missing.len(),
    );
    for missing in report.missing {
        println!(
            "oldwolf unimplemented import {}!{}",
            missing.dll, missing.symbol
        );
    }
}

struct LateDlls {
    host: HostPolicy,
    title_dir: PathBuf,
    images: PathBuf,
    mapped: Mutex<Vec<(String, LoadedImage)>>,
    attach: AttachLock,
}

impl LateDlls {
    fn load(&self, name: &str) -> Result<Option<usize>> {
        let _attached = self.attach.enter();
        if let Some(base) = runtime::image_named(name) {
            return Ok(Some(base));
        }
        let new = {
            let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
            let wanted =
                |dll: &str| title_dll(&self.host, dll) && runtime::image_named(dll).is_none();
            let new = victory_loader::load_title_dll(name, &self.title_dir, &self.images, &wanted)?;
            let hle = window_wait::Resolver(HleResolver::new(self.host.clone()));
            let old = WithTitleDlls {
                inner: &hle,
                dlls: &mapped,
            };
            let resolver = WithTitleDlls {
                inner: &old,
                dlls: &new,
            };
            for (name, dll) in &new {
                show_bindings(
                    name,
                    dll.bind_imports(&resolver, UnimplementedPolicy::Trap)?,
                );
            }
            for (name, dll) in &new {
                runtime::set_image_path(dll.base(), &self.title_dir.join(name));
                // SAFETY: newly mapped and bound DLL; DllMain has not run yet.
                unsafe { victory_loader::ivy_bridge::install_image(name, dll)? };
            }
            mapped.extend(new.iter().cloned());
            new
        };
        for (index, (name, dll)) in new.iter().enumerate() {
            // SAFETY: bound above and dependencies are attached first.
            if let Err(error) = unsafe { dll.attach() } {
                let bases: Vec<_> = new.iter().map(|(_, module)| module.base()).collect();
                self.mapped
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retain(|(_, module)| !bases.contains(&module.base()));
                for (_, module) in new[..=index].iter().rev() {
                    // SAFETY: these modules were attached, or failed to attach,
                    // on the thread that holds the attach lock.
                    unsafe { module.detach() };
                }
                for (_, module) in &new {
                    runtime::forget_image(module.base());
                    // SAFETY: none of the rejected batch escapes to the caller.
                    unsafe { module.clone().unload() };
                }
                anyhow::bail!("title DLL {name} failed at position {index}: {error:#}");
            }
        }
        Ok(new.last().map(|(_, image)| image.base()))
    }
}

/// Serializes side effects of DLL attachment. DllMain can load a DLL on the
/// calling thread, so the lock must permit that thread to enter again.
#[derive(Default)]
struct AttachLock {
    owner: Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: Condvar,
}

impl AttachLock {
    fn enter(&self) -> AttachGuard<'_> {
        let current = std::thread::current().id();
        let owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
        let mut owner = self
            .free
            .wait_while(owner, |owner| owner.0.is_some_and(|id| id != current))
            .unwrap_or_else(|e| e.into_inner());
        *owner = (Some(current), owner.1 + 1);
        AttachGuard(self)
    }
}

struct AttachGuard<'a>(&'a AttachLock);

impl Drop for AttachGuard<'_> {
    fn drop(&mut self) {
        let mut owner = self.0.owner.lock().unwrap_or_else(|e| e.into_inner());
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.0.free.notify_one();
        }
    }
}
