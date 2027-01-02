<p align="center"><img src="docs/logo.png" alt="Gold Wolf" width="160"></p>

<h1 align="center">Gold Wolf</h1>

<p align="center"><b>Runs the Xbox Series build of GTA VI on an AMD RX 580, on native Vulkan.</b><br>
No DirectX 12 layer, no DXIL, and no mesh shader support needed.</p>



<p align="center">
<a href="#download">Download</a> ·
<a > ## ⚠️ This is a modified fork — Gold Wolf without AVX2
>
> This fork of [bymsec/gold-wolf](https://github.com/bymsec/gold-wolf) adds a static
> Ivy Bridge translator (AVX2 → AVX1) so Gold Wolf runs on CPUs **without AVX2**
> (Ivy Bridge, Xeon E5 v2 and similar) with an AMD RX 580. It also adds frame
> generation from 2x to 6x with a choice of FSR or MVFG.
>
> - **Download:** see [Releases](https://github.com/Mateus-tokokudo/gold-wolf-noavx2/releases).
>   The current build is a **pre-release** based on Gold Wolf 0.1.6; the 0.1.6 base
>   and MVFG are not hardware-tested yet.
> - **Tested on:** Xeon E5-2650 v2 (no AVX2) + RX 580 2048SP 8 GB — 33 minutes
>   without a crash, ~399k instructions translated (previous base).
> - **Issues:** please report problems with this fork here, not in the official
>   Gold Wolf repository. If you have a CPU with AVX2, use the
>   [official Gold Wolf](https://github.com/bymsec/gold-wolf) instead.
>
> Everything below is the upstream Gold Wolf README.href="#requirements">Requirements</a> ·
<a href="#what-works">What works</a> ·
<a href="#known-issues">Known issues</a> ·
<a href="#build">Build</a> ·
<a href="#contributing">Contributing</a> ·
<a href="https://discord.gg/YWc5pZ2jN">Discord</a>
</p>

> [!WARNING]
> **First alpha.** You can walk, drive and play missions, but expect picture faults, stutter and crashes. If you want the steadier version today, use [Old Wolf](https://github.com/bymsec/victory-rx580).

<p align="center"><img src="docs/progress.svg" alt="Gold Wolf progress" width="880"></p>

## Speed

Measured on 2026-12-29 on an RX 580 8 GB with an i5-9600K and 32 GB RAM. Series S settings, ray tracing off, drawn at 1280x720 and scaled up to 1080p.

| Scene | Frame time | FPS |
|---|---|---|
| Crowded city, standing still | 55 to 57 ms | about 18 |
| Quiet street | 49 ms | about 20 |
| Driving fast through the city | 79 ms | about 13 |

Standing still, the graphics card is the limit. Driving fast, the card waits about 20 ms of each frame for the processor. The goal is a locked 30 fps (33 ms).

## Download

1. Get `GoldWolf-win-x64.zip` from [Releases](../../releases) and unpack it into an empty folder on an SSD.
2. Start `GoldWolf.exe` and pick your game folder.
3. Press **Prepare shaders** and let it finish. It is done once for each card, driver and engine version. It took 14 minutes on our PC (RX 580, i5-9600K).
4. Press **Play**. Keep the launcher open while you play: closing it closes the game. It tells you when a new version is out.

## Requirements

| | |
|---|---|
| Graphics card | **AMD RX 580 8 GB**, the only card it has been tested on. **Nvidia cards do not work.** 4 GB cards are not supported yet: the launcher lets you try, but expect crashes and missing textures |
| Memory | 32 GB recommended. 16 GB works, but it is tight: two testers got a complete picture at 12 to 18 fps |
| Disk | SSD |
| System | Windows 10 or 11, a driver with Vulkan 1.3 |
| Game | your own Xbox Series game files. None are included, and please do not ask for them |

## What works

- Boot, menus, saves, world loading, sound, player control
- City, water and diving, trees, vehicles, faces and lip movement
- A settings menu and a stats overlay inside the game
- A launcher that prepares everything from your own game files, and a trainer (F4)
- All but 210 of the game's 25,889 shader programs translate to native SPIR-V

## Known issues

- ScooterBros can not deliver your vehicle. We see it on our PC too and are looking for the cause
- Low fps when driving fast through crowded places, and stutter in new places the first time
- Crashes: two testers lost the game while many textures loaded at once, one of them in a cutscene. This build has a repair for it that has not been proven on their PCs yet. In rare cases the game closes a few seconds after the start
- On one PC the whole system froze for about a second every few seconds. The cause is not proven. On that PC it stopped after the Radeon programs were restarted: end them in the Task Manager and tell us if it helps
- Some trees appear late
- Rooms look flatter than on the console, because ray tracing is off
- Drops on a wet windscreen look hollow, and islands are missing in the sea's mirror
- A new resolution or upscaler only counts from the next start of the game
- 4 GB cards and PCs with 16 GB of RAM or less could freeze when the memory is full, often in a cutscene. 0.1.4 has a repair for it that has not been proven on such a PC yet. If it still freezes: render resolution 50 % and quality Potato in the launcher, and please send a report
- Frame generation is in the menu, but it is not smooth yet, above all in full screen
- Shadows can look grainy, mostly indoors and from a flat angle

Found something else? Press **Make a report** in the launcher (Settings > Launcher) and attach the zip to an [issue](../../issues), with what you were doing.

## Why a new engine

Old Wolf and Gold Wolf both run the game on cards without mesh shaders. They differ in how they talk to the card.

| | Old Wolf (DirectX 12) | Gold Wolf (Vulkan) |
|---|---|---|
| Game shaders | converted to DirectX, then compiled again by the driver | converted once, straight to Vulkan |
| Shader cache | the driver's 4 GB cache, rebuilt when it overflows | its own cache on disk, built once for each card and driver |
| Mesh shaders | an extra pass on every frame | 98 % run as normal vertex shaders, without the pass |
| GPU code | reshaped for DirectX | 64 lanes at a time, the way these cards run it |
| Textures | loaded up front | loaded when needed, removed when video memory is full |

## Build

You need Windows, [Rust](https://rustup.rs) (the version comes from `rust-toolchain.toml`), and `dxc.exe` 1.9 from the [DirectX shader compiler](https://github.com/microsoft/DirectXShaderCompiler/releases).

```powershell
$env:OLDWOLF_DXC = "C:\path\to\dxc.exe"
cargo build --release -p oldwolf
```

Build the shaders first, then start the game:

```powershell
.\target\release\oldwolf.exe precompile "<game folder>"
.\target\release\oldwolf.exe run-title "<game folder>\game_scarlett_master.exe"
```

The program, its folders and its switches still carry the working name `oldwolf`.

## Contributing

What helps most right now:

1. **Processor time while driving:** recording draws and loading textures.
2. **Heavy shaders:** at a standstill nearly the whole frame is the card's own work.
3. **Testing:** other AMD cards and PCs with 16 GB of RAM.

Say in #dev-chat what you are taking so that work does not collide, then use a branch of your own and open a pull request. The rules:

- **Fast by design.** Every millisecond and every byte counts. No emulation layers and no wrappers.
- **Measure, then claim.** Bring numbers from before and after. A new shader instruction needs a test against its exact behaviour, and `spirv-val`.
- **Keep the old path behind a switch** (`OLDWOLF_*`), so that one build can compare both.

| Read | For |
|---|---|
| [docs/DEVELOPER.md](docs/DEVELOPER.md) | code layout, tools, switches |
| [DESIGN.md](DESIGN.md) | how the runtime is built, and why |
| [PROGRESS.md](PROGRESS.md) | everything that was tried and measured |

## Credits

- **bymsec** and the Old Wolf dev-chat: the Gold Wolf runtime.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors, and its community forks: the loader, the system layer and the shader front end it builds on.
- **[Mandy](https://github.com/MandyFR/mandy)**: the texture streaming hooks and what belongs to them.

The full list is in [CREDITS](CREDITS).

## License

GPL-3.0-or-later, see [LICENSE](LICENSE). Not connected to Rockstar Games, Take-Two or Microsoft.
