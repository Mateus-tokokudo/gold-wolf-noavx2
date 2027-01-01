#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

/// A line in one write, see [`log`].
#[cfg(not(test))]
macro_rules! eprintln {
    ($($text:tt)*) => { $crate::log::line(format_args!($($text)*)) };
}

#[cfg(test)]
mod barrier_bench;
#[cfg(windows)]
mod binding;
#[cfg(windows)]
mod buffer_views;
mod by_number;
#[cfg(windows)]
mod carry_mask;
#[cfg(windows)]
mod com;
#[cfg(windows)]
mod copy_backing;
#[cfg(windows)]
mod direct;
#[cfg(windows)]
mod programs;
#[cfg(windows)]
mod ray_light;
#[cfg(windows)]
mod warm;
#[cfg(windows)]
mod picture;
#[cfg(windows)]
mod tile;
#[cfg(windows)]
mod fence;
#[cfg(windows)]
mod frame;
#[cfg(windows)]
mod frame_gen;
#[cfg(windows)]
mod fsr3;
#[cfg(windows)]
mod fault;
#[cfg(windows)]
mod depth_write;
mod gpu;
#[cfg(windows)]
mod guest;
#[cfg(windows)]
mod heap;
#[cfg(windows)]
mod hud;
#[cfg(windows)]
mod image;
#[cfg(windows)]
mod image_memory;
#[cfg(windows)]
mod live;
mod look;
#[cfg(windows)]
mod loading;
mod log;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod memory_census;
#[cfg(windows)]
mod long_frames;
mod metrics;
#[cfg(windows)]
mod pages;
#[cfg(windows)]
mod pipeline_cache;
#[cfg(windows)]
mod pipeline_journal;
#[cfg(windows)]
mod present_probe;
#[cfg(windows)]
mod probe;
#[cfg(windows)]
mod query;
#[cfg(windows)]
mod record;
mod safe_read;
#[cfg(windows)]
mod shader_layout;
mod shot;
#[cfg(windows)]
mod signature;
#[cfg(windows)]
mod spirv;
#[cfg(windows)]
mod status;
#[cfg(windows)]
mod memory_trace;
mod title;
#[cfg(windows)]
mod title_fast;
#[cfg(windows)]
mod title_look;
#[cfg(windows)]
mod title_memory;
#[cfg(windows)]
mod trainer;
#[cfg(windows)]
mod wsi;

/// Training build only (`-Cprofile-generate --cfg ow_pgo`): the game is stopped from outside, so the
/// counts are written every half minute, each time added to the file.
#[cfg(ow_pgo)]
fn write_profile() {
    unsafe extern "C" {
        fn __llvm_profile_write_file() -> std::ffi::c_int;
        fn __llvm_profile_reset_counters();
    }
    std::thread::spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(30));
        // A write adds the file to the counts in memory first: start again from zero, or they double.
        let result = unsafe { __llvm_profile_write_file() };
        unsafe { __llvm_profile_reset_counters() };
        eprintln!("oldwolf profile written | result={result}");
    });
}

#[cfg(windows)]
fn main() -> std::process::ExitCode {
    use windows_sys::Win32::System::Console::{
        AllocConsole, AttachConsole, ATTACH_PARENT_PROCESS, GetStdHandle, STD_OUTPUT_HANDLE,
    };
    unsafe {
        let stdout = GetStdHandle(STD_OUTPUT_HANDLE);
        if (stdout.is_null() || stdout == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE)
            && AttachConsole(ATTACH_PARENT_PROCESS) == 0
            && std::env::var_os("OLDWOLF_NO_EXTRA_CONSOLE").is_some_and(|value| value == "0")
        {
            AllocConsole();
        }
    }
    log::reopen();
    // HLE and loader report through `tracing`; without a subscriber their
    // warnings (failed allocations, missing exports) are lost.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .try_init();
    pipeline_journal::install_exception_handler();
    live::init();
    #[cfg(ow_pgo)]
    write_profile();
    // A pipeline build on the title's window thread must not swap the game
    // window for Windows' frozen "not responding" ghost.
    if std::env::var_os("OLDWOLF_NO_GHOSTING").is_none_or(|v| v != "0") {
        unsafe { windows_sys::Win32::UI::WindowsAndMessaging::DisableProcessWindowsGhosting() };
    }
    let mut args = std::env::args_os().skip(1);
    let command = args.next();
    let result = match command.as_deref().and_then(std::ffi::OsStr::to_str) {
        Some("probe-memory") if args.len() == 0 => probe::run(),
        Some("probe-cache") if args.len() == 0 => probe::run_cache(),
        Some("probe-present") if args.len() == 0 => present_probe::run(None),
        Some("probe-present") if args.len() == 2 => {
            let vertex = args.next().unwrap();
            let fragment = args.next().unwrap();
            present_probe::run(Some((
                std::path::Path::new(&vertex),
                std::path::Path::new(&fragment),
            )))
        }
        Some("prepare-shader") if args.len() == 2 => {
            let input = args.next().unwrap();
            let output = args.next().unwrap();
            shader_layout::run(std::path::Path::new(&input), std::path::Path::new(&output))
        }
        Some("probe-compile" | "probe-lut") if args.len() == 1 => shader_layout::probe_compute(
            std::path::Path::new(&args.next().unwrap()),
            command.as_deref().is_some_and(|arg| arg == "probe-lut"),
        ),
        Some("probe-pipeline") if (1..=2).contains(&args.len()) => {
            let shader = args.next().unwrap();
            match args.next().as_deref() {
                None => direct::pipeline::verify(std::path::Path::new(&shader), false),
                Some(flag) if flag == "--title-shape" => {
                    direct::pipeline::verify(std::path::Path::new(&shader), true)
                }
                _ => Err(anyhow::anyhow!(
                    "Unknown pipeline probe flag. Use --title-shape."
                )),
            }
        }
        Some("spirv-compile") if args.len() == 2 => {
            let input = args.next().unwrap();
            let output = args.next().unwrap();
            let hash = blake3::hash(&std::fs::read(&input).unwrap_or_default()).to_hex();
            direct::bindless::as_listed(&hash, || {
                spirv::run(std::path::Path::new(&input), std::path::Path::new(&output))
            })
        }
        // `rect-gs <out.spv> <row>...`: the rectangle-list geometry program
        // for vertex outputs at those rows (for spirv-val).
        Some("rect-gs") if args.len() > 0 => {
            let output = args.next().unwrap();
            let rows: Vec<u32> = args.filter_map(|a| a.to_str().and_then(|s| s.parse().ok())).collect();
            let words = spirv::rect::rect_list_gs(&rows);
            std::fs::write(&output, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).map_err(Into::into)
        }
        Some("probe-native-lut") if args.len() == 1 => {
            spirv::probe::run(std::path::Path::new(&args.next().unwrap()))
        }
        Some("wave-census") if args.len() == 2 => {
            let archive = args.next().unwrap();
            let out = args.next().unwrap();
            spirv::wave_census(std::path::Path::new(&archive), std::path::Path::new(&out))
        }
        Some("spirv-census") if (1..=2).contains(&args.len()) => {
            let input = args.next().unwrap();
            let filter = args.next().map(|f| f.to_string_lossy().into_owned());
            spirv::census(std::path::Path::new(&input), filter.as_deref())
        }
        Some("replay-native-misses") if (1..=2).contains(&args.len()) => {
            let capture = std::path::PathBuf::from(args.next().unwrap());
            let archive = args.next().map(std::path::PathBuf::from);
            direct::pipeline::native::replay::run(&capture, archive.as_deref())
        }
        Some("replay-native-graphics") if args.len() == 2 => {
            let capture = args.next().unwrap();
            let archive = args.next().unwrap();
            direct::pipeline::native::replay_native_graphics(std::path::Path::new(&capture), std::path::Path::new(&archive))
        }
        Some("precompile") if args.len() == 2 => {
            let flag = args.next().unwrap();
            let key = args.next().unwrap();
            if flag == "--used-only" || key == "--used-only" {
                warm::run(std::path::Path::new(if key == "--used-only" { &flag } else { &key }), true)
            } else if flag == "--warm-used" || flag == "--warm-rest" {
                direct::compute_files::run(std::path::Path::new(&key)).and_then(|()| {
                    if flag == "--warm-used" { direct::graphics::precompile::run() } else { Ok(()) }
                })
            } else if flag == "--check-graphics-key" {
                direct::graphics::precompile::check_key(&key.to_string_lossy())
            } else if flag == "--compute-files" {
                direct::compute_files::run(std::path::Path::new(&key))
            } else if flag == "--compute-only" {
                spirv::precompile(std::path::Path::new(&key))
            } else {
                Err(anyhow::anyhow!("Use precompile --check-graphics-key <key>, --compute-only <input> or --compute-files <list>"))
            }
        }
        Some("precompile") if args.len() == 0 => direct::graphics::precompile::run(),
        Some("precompile") if args.len() == 1 => {
            let input = args.next().unwrap();
            if input == "--graphics-only" {
                direct::graphics::precompile::run()
            } else if programs::enabled() && (std::path::Path::new(&input).join("shaders.rpf").is_file()
                || std::path::Path::new(&input).extension().is_some_and(|e| e == "rpf"))
                && std::env::var_os("OLDWOLF_PRECOMPILE_DRIVER_ONLY").is_none_or(|v| v!="1") {
                warm::run(std::path::Path::new(&input), false)
            } else {
                spirv::precompile(std::path::Path::new(&input))
                    .and_then(|()| direct::graphics::precompile::run())
            }
        }
        Some("mesh-census") if (1..=2).contains(&args.len()) => {
            let input = args.next().unwrap();
            let filter = args.next().map(|f| f.to_string_lossy().into_owned());
            spirv::mesh::census(std::path::Path::new(&input), filter.as_deref())
        }
        Some("mesh-paths") if (1..=2).contains(&args.len()) => {
            let input = args.next().unwrap();
            let table = args.next();
            spirv::mesh::vertex::census::run(std::path::Path::new(&input), table.as_deref().map(std::path::Path::new))
        }
        Some("mesh-inspect") if args.len() == 1 => {
            spirv::mesh::inspect(std::path::Path::new(&args.next().unwrap()))
        }
        Some("probe-mesh") if args.len() == 0 => spirv::mesh::probe(),
        Some("mesh-compare") if (1..=2).contains(&args.len()) => {
            let cli_args: Vec<String> = args
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            direct::mesh::harness::run_cli(&cli_args)
        }
        Some("probe-owmesh") if (1..=3).contains(&args.len()) => {
            let input = std::path::PathBuf::from(args.next().unwrap());
            let mut out_bmp: Option<std::path::PathBuf> = None;
            let mut present = false;
            for arg in args {
                if arg == "--present" {
                    present = true;
                } else {
                    out_bmp = Some(std::path::PathBuf::from(arg));
                }
            }
            direct::mesh::replay::owmesh_runner::run(&input, out_bmp.as_deref(), present).map(|_| ())
        }
        Some("probe-graphics") if args.len() == 0 => direct::graphics::probe::run(None, false),
        Some("probe-graphics" | "probe-graphics-present") if args.len() == 1 => {
            let archive = std::path::PathBuf::from(args.next().unwrap());
            let present = command.as_deref() == Some(std::ffi::OsStr::new("probe-graphics-present"));
            direct::graphics::probe::run(Some(archive), present)
        }
        Some("probe-hle") if args.len() == 0 => guest::verify(),
        Some("bind-title" | "run-title") if args.len() == 1 => title::run(
            std::path::Path::new(&args.next().unwrap()),
            command.as_deref().is_some_and(|arg| arg == "run-title"),
        ),
        Some("inspect-title") if args.len() == 1 => {
            guest::inspect_title(std::path::Path::new(&args.next().unwrap()))
        }
        _ if command.is_none()
            || (matches!(
                command.as_deref().and_then(std::ffi::OsStr::to_str),
                Some("--help" | "-h")
            ) && args.len() == 0) =>
        {
            println!(
                "Oldwolf Special\n\n  probe-memory          Verify Vulkan memory on the RX 580\n  probe-hle             Verify graphics import binding and XMem aliasing\n  probe-present [vs ps] Verify a Vulkan window draw and pixel readback\n  probe-cache           Verify persistence and cache-only pipeline creation\n  precompile [--used-only] <dir|rpf>  Prepare used shaders and pipelines first\n  precompile [--graphics-only]  Resume graphics precompile, optionally preparing shaders first\n  precompile --check-graphics-key <key>  Validate a single recorded graphics recipe\n  prepare-shader <in> <out> Assign typed bindings to offline bindless SPIR-V\n  probe-compile <spv>  Compile an offline compute shader with typed bindings\n  probe-lut <spv>      Dispatch the converted menu LUT with fixture inputs\n  probe-pipeline <dxbc> [--title-shape] Replay the original menu LUT via the retail graphics ABI\n  inspect-title <exe>   Report title graphics imports without running it\n  bind-title <exe>      Map and bind the executable without running it\n  run-title <exe>       Enter the title for lead-run diagnostics"
            );
            Ok(())
        }
        _ => Err(anyhow::anyhow!("Unknown command. Use oldwolf --help.")),
    };
    direct::binding_validate::write_summary(true);
    if !live::trail().is_empty() {
        eprint!("oldwolf exit {}", live::trail_text());
    }
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("oldwolf failed {error:#}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("Oldwolf Special targets Windows x64.");
    std::process::exit(1);
}
