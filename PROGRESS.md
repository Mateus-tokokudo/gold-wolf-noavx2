# Oldwolf Special progress

## 29 December 2026

### Built and tested without the GPU, not run in the game yet

- **Frozen and broken faces, a likely cause:** the translation of one multiplication read the lower half of a number where the title asks for the upper one, so each point of a face took the movement of another point. Four programs are affected (faces, foam, shallow water, projected decals); corrected files are loaded in place of the old ones.
- **Light that stays when the camera turns (`AMBIENT_MEMORY`):** the light we add in shadows was gathered only from what is in the picture, so with the sun or moon alone everything turned grey as soon as the camera looked at the ground. It now also remembers the light of 256 directions in the world. In a small scene computed on the processor the grey goes away and stays away for a minute.
- **More room for the title's textures (`OLDWOLF_TITLE_POOL_MB`):** in the city most of the loads are pieces the title had loaded before, about half of them within 10 seconds. On a Series S it keeps `3977 MiB` for them, on a Series X `6236 MiB`. The room can now be chosen in between, and the log says how full it is. Whether the room is what causes the repeats is open.
- **Hot functions of the title in our own versions (`OLDWOLF_TITLE_FAST`):** its lock and job queue, two look-ups and the frame's allocator. The places were compared with the title's file.
- **Draws taken from the title's engine (`NATIVE_DRAWS`):** off, with a mode that compares both ways and draws the old one.
- **FSR row of the menu:** an old start setting overrode it. It should now change the title's upscaler.

### Crowded city, generated frames, less work on the title's threads (`f5e70929d`..`0c3aa89b6`)

- **Crowded city at Series S settings, ray tracing off (run `core2-1811`):** standing still at about 10k draws `61 to 65 ms`. Fast drive at 9 to 11.5k draws `81 ms`, against `90 ms` in run `core2-1810`. The memory of the PC ran at a higher clock in the second run, so the difference does not belong to the code alone.
- **Generated frames on a second GPU:** the frame in between is made on the graphics unit of the Intel processor. 12 to 23 fps are doubled, at 30 fps only 34 are shown. The pace was uneven; a thread of its own now shows the frames at more even distances: `25` and `31 ms` between two frames at 18 fps in run `core2-1815`, no real frame left out. Not judged by eye yet.
- **Draws finished by the recorders (`CORE2_DEFER_DRAWS`):** the title's thread writes a small record of a draw and the recorders do the rest. About 80 % of the draws take the new way and none is lost. No gain seen yet (run `core2-1815`): standing still `66 -> 69 ms`, where the GPU is the limit; on a drive the GPU waits as long as before, but that drive had fog and new shaders. Off by default.
- **Internal resolution and FSR:** the crash after a change of the resolution is fixed (one title branch): run `core2-1815` went down to 20 % and back several times. The FSR row of the menu does nothing yet, an older start setting overrides it. The frame time stays high for 30 to 40 s after a change, open.
- **Rooms and light, open:** the ray programs find the trees since the fix of 27 December, but no picture shows their light yet. The title has no switch for its voxel light, so the trees stay the plan.
- **Test PC:** the processor was found at 100 C and below its normal clock on 29 December. Since when is not known, so the numbers of the last runs may be too low.

## 25 December 2026

### Textures right after a camera turn, diving without a hang (`ea7687f6e`..`a5f31b1bd`)

- **Wrong and black textures, cured (run `core2-161`):** a descriptor slot was filled with its new texture before the contents were on the card. `SLOTS_HOLD=1` keeps the old picture in the slot until the new one is there. Judged by eye while turning the camera and driving; small black spots are left, rarely, when a new area loads. `MISSING_SOFT=1` shows dark grey instead of black where a colour texture has nothing to show yet. Both off by default, on in all our runs.
- **Diving, cured (run `core2-164`):** four programs that light the water volume were translated without whole wave sections, so a stale register reached a wave maximum and a loop never ended: the card hung on every dive. They now run from the translation with wave sections. First dive without a hang, about 20 fps under water.
- **Work reaches the card earlier:** `CARD_FED=1` + `ORDER_LIGHT=1`, city drive in run `core2-163`: `104.4 -> 99.4 ms`. Off by default, on in our runs.
- **City drive, open:** the frame time follows the number of textures copied again. At about 109, 180, 310 and 410 of them a frame: `65`, `93`, `119` and `136 ms`, while the GPU needs about `67 ms` in all four. About 95 % of them are used by no shader at that time.
- **Copies in one lot (`COPIES_TOGETHER` + `TABLES_KEPT`, run `core2-164`):** `107.3 -> 103.3 ms` on a drive, about the size of the noise. Off.
- **Rooms, open:** with ray tracing off every probe ray misses. Rooms take the light of the sky outside and their fog glows. The plan is to give the game's own ray programs trees built on the CPU. Speed on the card is not known yet.
- **Tools:** `OLDWOLF_TRAINER=1` starts a local test trainer with the title; `HANG_MARKS` names the program that hangs the card and can be switched while the title runs.

## 24 December 2026

### The black road, black textures (`88d70895f`..`2e869841c`)

- **Black road, cured (run `core2-158`):** on this AMD driver, the second of two similar graphics pipelines can lose its colour writes. The guard put a break between draws, but the first draw of a pass had none. `PIPE_BREAK=5` adds a neutral draw at the end of each pass. A card test shows the fault with the old guard (all 6 targets empty) and none with the new one; switched live in the game, the road came back. Cost at a quiet coast spot, 4 pairs: `58.1 -> 58.5 ms`, inside the noise. On by default.
- **Black textures while driving (run `core2-155`):** `RAMPS_FIRST`, `WATCH_BY_LENGTH` and `PAGES_AFTER_USE` together `11.0 -> 6.7` a frame (the two drives were not the same, so only a rough comparison).
- **Wrong textures after a camera turn, open:** a texture shows what its memory held before, until its new contents are copied. `TEXTURE_WRITTEN` alone does not cure it (5 of 122 pictures wrong without it, 4 of 120 with it).
- **White screen:** `OLDWOLF_PLAIN_TEXELS=1` gives the driver constant texel coordinates as plain constants. No white screen in runs `core2-157` and `core2-158`, but it comes at random, so this is not proven. Off by default.
- **Speed, quiet coast, 4.5k draws, standing still (`core2-158`):** `53 ms`, GPU `51 ms`. With the lowest distances, crowd and traffic of our menu (2.1k draws): `44 ms`, GPU `41 ms`. The compute work stays the same (`28 ms` in a frame dump), so it is the next speed target.

### Xbox Series S profile, less CPU work per frame (`461211978`..`88d70895f`)

- **Profile:** the title runs as an Xbox Series S (`OLDWOLF_SERIES_S=1`): 1080p output, 1280x720 inside, ray tracing off. Numbers of 12-23 are from another profile and do not compare one to one.
- **Speed, city street, about 7k draws, standing still:** run `core2-138` `64 to 65 ms`, `core2-140` `64 to 65 ms` (GPU `59 to 60`). The GPU is the limit there, so the CPU gains do not show in the frame time yet.
- **CPU work per frame, summed over the threads:** `core2-138` `337 to 343 ms`, `core2-140` about `310 ms`. Recording the draws in run `core2-139`: `114 -> 97 ms` with its switches on.
- **Switches that stay on:** `RANGE_LISTS`, `MESH_PREP_SHORT`, `CORE2_SLOT_MASKS`, `CORE2_BUFFER_LANE`, `HOT_VRAM_SAMPLE`, `SETTLE_TOGETHER`, `CORE2_SPAN_TABLE` (they are off by default).
- **Resolution is not the main cost:** at 640x360 inside the GPU still needs `47 ms` (run `core2-137`, more draws than the others).
- **Compute queue beside the draws (`SIDE_QUEUE`, run `core2-142`):** runs without errors, but `68 -> 87 ms` (mode 1) and `82 ms` (mode 2). The main queue is not longer; it stands about `28 ms` a frame while the side work (`24 ms`, four times slower than on the main queue) runs. It stays off.
- **Fewer allocations per draw (`core2-142`):** the runtime's share on the title's own threads `85 -> 58 %` of a core, recording `88 -> 83 ms`. The HUD shows the GPU usage in per cent.
- **New game:** reaches its first 3D scenes; the opening tour over the city crashes when video memory is full. Faces do not move yet.

## 23 December 2026

### Trees and plants are back, console settings (`3be37d5ed`..`6ea010e68`)

- **Plants:** `CS_InitDepthPyramidWithCpuOcclusion3x3` wrote `1.0` (nearest) everywhere, so the culling dropped every plant except those right in front of the camera. A replay of the culling with 600 real instances keeps `0` with that pyramid, `43` with the real depth and `44` with nothing hidden. The pyramid now comes from the depth of the card alone (a prepared program file, so not part of this source). Seen in the game in run `core2-91`. Open: why the CPU part of it goes wrong.
- **Settings:** everything at console level, only ray tracing off, 1080p. Numbers before 12-23 are from low settings, so they do not compare one to one.
- **Speed, run `core2-91`, medians:** 10-12k draws `120 ms` (GPU `83`, GPU idle `35`), 4-6k draws `85 ms` (GPU `80`), 2-4k draws `68 ms` (GPU `63`).
- **Core 2:** faster slot lookups, buffer and image views written straight from their words, textures met when their descriptor is written, root tables worked out once per signature, a build for AVX2 processors. Each has its own switch.
- **Second set of buffer views (`OLDWOLF_SPIRV_V4`):** listed programs read buffers through descriptors, so the driver makes scalar loads.
- **Night light:** the constant stand-in light drowned the lamps of the game. It is off outdoors now; indoors is not judged yet.
- **Lane masks (`c7507a9b7`)** are taken out of the tree again: an experiment that was off, and it changes the stamp of all translated shaders. It stays in the history.
- **Open:** the screen can turn white without a known cause; the card resets at one shop door (the glass prepass has a shadow cascade loop without an end when its count is `0`; a bound is built, not yet run in the game); reflections; black surfaces at times; swimming.

## 22 December 2026

### New core: one order for all title queues (`a26ec1645`..`ddd3ad98f`, `OLDWOLF_CORE2=1`)

- **Speed, same scene on the RX 580:** crowded load (9-14k draws) `698 -> 128 ms` median per frame, lighter load (4-9k draws) `551 -> 116 ms`. Compared: run `barrier-01` (old core) and run `core2-12` (new core + second shader translation for world graphics and `1,128` compute programs).
- **What changed:** title memory is written by the GPU, the GPU waits only where the title asks, descriptors are written without a lock and brought up to date by the recorders side by side. GPU idle time fell from about `115 ms` (first builds of the new core) to about `1 ms`: the frame is now limited by the graphics card.
- **Trails:** with `CORE2_STORES_MODE=1` `0` of `45` test frames fall back to an old picture (was `45` of `45`).
- **Where the GPU time goes** (one profiled frame, run `core2-17`): `90 ms` = compute `43`, meshes `37`, other draws `8`, barriers `3`.
- **Spikes:** `CS_ShadowTileBalanceRTCost` (`7b2c3c1db2298f44`) took `0.05`, `15.7`, `118` and `1,370 ms` in different profiled frames: a loop runs far too long on bad list headers. A bound for it is built, not yet run in the game.
- **Lane masks (`c7507a9b7`, `OLDWOLF_SPIRV_V2_MASKS`, off):** driver compile time of 20 large programs `480 -> 418 s` in total, but two of them got slower. Off until that is understood.
- **Open:** sun light and sun shadows missing in the latest builds; opening the phone hung the card in two runs; the AMD driver crashes while compiling two pixel shaders of one family (seen in run `core2-18`, reproduced offline).

## 16 December 2026

### Waterfall loop guard, submit lock fix, first player control (`6f81a6413`..`4eb8e454d`)

- **G-buffer hang (`5389d659a`, `4eb8e454d`):** run `ow3d-fps18-01` died with 11 unfinished G-buffer draws, every pixel shader holding unflattened `v_readfirstlane` loops. Each such loop now has its own turn counter and leaves after 1,024 turns (`OLDWOLF_PS_WATERFALL_GUARD=0` = off). 1,460 shaders re-translated, 1,476 / 1,476 pipelines built offline. The older helper-lane select is off while the guard is on: AMD's compiler crashed on it in heavy shaders.
- **Submit lock (`e6810d1ec`):** the submit thread no longer holds the descriptor gate for a whole batch; world median `1.77 -> 1.43 s/frame` (`ow3d-fps13-01`).
- **Live run `ow3d-fps19-01` (RX 580, Jason save):** world median `1.44 s/frame`, GPU `~420 ms` (109 frames); player control at `0.5–0.6 s/frame`, GPU `~150 ms`. It then hung after ~190 world frames in a mesh draw whose shaders have no loops. World entry took `70 s`, `53 s` of it compiling 10 compute pipelines missing from the driver cache. Two batches in frame 1600 took `43 s` of GPU time; cause open.
- **Found, fix in test:** a submission that failed on remapped title memory dropped its command, and left mesh draw counts marked as computed although the GPU never ran that work. The split, re-recorded draws then read unwritten counts. The frames with such splits are the slow ones and the hang.

## 15 December 2026

### Wave64 split-mask fix, shadow sampler state, TDR traced to one mesh pass (`6e8867bcc`..`d39a1e878`)

- **Wave64 lanes 32-63 (`622f75fe1`, `dc9d02907`):** split 64-bit exec/compare masks lost their high half, so lanes 32-63 of wave64 programs dropped work. Fixed in the translator (plus a structurizer join fix); 380 / 380 affected shaders re-translated, 342 compute pipelines prebuilt into the live cache, 13 / 13 RX 580 SPIR-V GPU tests pass with `0` validation errors. The indirect `ThreadGroupCountX` writer (`7466c50d`) and the shadow pyramid (`45421d27`) now keep lanes 32-63.
- **Shadow sampler state (`6e8867bcc`):** comparison filter on constant shadow samplers, `DepthClipEnable` honored. Sun shadows are still missing in the live world (sun mask `0 %` non-zero); next on the list.
- **World TDR traced (`ow3d-shadow2-01`, `ow3d-shadow2-02`, `OLDWOLF_GPU_CHECKPOINTS=1`):** both runs hang in the same mesh G-buffer pass (`vs=0a2ea81ca59d6510`, `1280x720`) before character control. Its time grows `4 ms -> 10.7 s -> >20 s` (Windows 4101 reset at `TdrDelay=20 s`); capping indirect mesh groups at `2048` did not help (per-draw `max_groups` is `1024`), so the cause is inside that program, not the draw count.
- **Submit / sync stats (`56fc4ac91`, `d39a1e878`):** mesh batch cap 64 cut submits from ~700 to `265–283` per frame. Lane stats: 1 graphics lane + 4 compute-only lanes; in the world, `queued_other_lane` waits are `9.1 s` vs `17.8 s` `not_submitted`, so about one third of label waits can go away with timeline semaphores on the compute queues.

## 14 December 2026

### Zero-copy `E5B9G9R9` lighting aliasing, RX 580 1080p profile, pipeline coverage jump, async ring & live HUD (`9aebbb4f3`..`063c8e692`)

- **Zero-copy placed SRV aliasing (`063c8e692`, live run `ow3d-char2-02`):**
  - Full-frame I/O dumps proved that all `E5B9G9R9_UFLOAT_PACK32` (`dxgi=67`) lighting, sky, cloud, and screen-probe inputs were never written by copies — the title packs 9E5 light into writable slot-133 `R32_UINT` (`dxgi=42`, `flags=0x300004`/`0x300005`) UAVs and samples the exact same guest VA via `CreatePlacedShaderResourceView` (`flags=0x300000`). Previously `placed.rs` created separate standalone `VkImage`s filled with zeros from unwritten CPU RAM.
  - Enabled `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` on writable non-depth UAV and integer images (preserving AMD DCC on sRGB-twin RTVs) and wired `Device::find_writable_address_alias` + `placed::Texture::resolve_alias` (`OLDWOLF_PLACED_ALIAS=0` toggle) so placed SRVs view the writer's `VkImage` zero-copy in both creation orders, verified on RX 580 with `VK_LAYER_KHRONOS_validation` (`0` errors).
  - Live RX 580 run `ow3d-char2-02`: **`61 / 61`** `E5B9G9R9` placed SRVs aliased zero-copy over `R32_UINT` (`alias=true: 61, alias=false: 0`, `0` skipped, `0` standalone `E5B9G9R9` images created across all 21 shapes including `1280x720`, `192x108`, `128x128x8`, `128x128x6`, `40x23x64`, `2048x512`, `2304x576`, `1280x320`, `768x192`, `2048x120` mips=4). The 3D world now renders full lit sky, clouds, sunlight, road, vehicles/boats, flowers, and signs instead of a black screen.
- **RX 580 1080p profile, pipeline coverage, async ring & HUD (`9aebbb4f3`..`8ca544547`):**
  - Ported `1920x1080` + `2/3` (`1280x720`) internal scale, RX 580 skip lists, and hash-matched ambient stand-in (`9aebbb4f3`, `3d02d4b64`), bringing world GPU time down from `1,500–2,000 ms` to `600–795 ms/frame`, eliminating VRAM spill completely (`targets=2.35 GB VRAM / 0 host`, `sampled=1.03 GB VRAM / 0 host`, `5.1 GB / 8.0 GB` VRAM, `15.7–16.9 GB` process RAM).
  - Extended GFX10 graphics state decoding, `RectList` topology, two-term address tracking, `MTBUF made_raw`, compressed color exports, and extra scalar ops (`52e0570c0`, `a70047e07`, `6119a9be6`), cutting `not native` pipelines from `26,837` down to `1,553` (`831` ready in world).
  - Added the native Vulkan Gold Wolf performance HUD (`F3`/`F4`, live frame breakdown, 120-frame graph, VRAM/CPU/pipeline telemetry, `e8c826031`, `d65b409c6`) and a 6-slot async submit ring with in-flight labels and 2-frame async present (`01dcd38e0`..`cf5f3d64a`).
  - Open next: reducing CPU/GPU sync waits to push world FPS above `0.5–1 fps`, capping post-TDR fence/query waits (`frame=2164` `amdwddmg` 4101 TDR after pause-menu return), and investigating the fine sky/scene stipple pattern.

### Wave 1–6.2: zero-wait demand startup, 129x copy-upload reduction, and 3D GPU profiler (`c6940813d`..`2141c6c04`)

Following the Polaris 8x8 checkerboard fix (`bb3bf8e8a`), optimization and stability passes across `copy_backing`, `direct`, `image`, `pipeline`, and `wsi` were verified on the RX 580 (live run `ow3d-fps-wave6-06`, Jason save, `OLDWOLF_INDIRECT_SYNC=1`, `OLDWOLF_DEMAND_COMPUTE_PSO=1`, validation off):

- **Startup & stability (`2141c6c04`):** Honoring `OLDWOLF_DEMAND_COMPUTE_PSO=1` in the parallel pipeline path eliminated the 132-second upfront compilation of 2,734 compute shaders at boot (`0 s` startup wait; only the 741–929 active compute shaders compile on demand; locked `30 fps` in menus/loading). Adding `VK_QUERY_RESULT_WAIT_BIT` to timestamp query readbacks in `direct.rs` and `wsi.rs` resolved the 3D-entry `VK_NOT_READY` -> `DXGI_ERROR_DEVICE_REMOVED` (`0x887a0005`) crash. Default scaled present blit switched to `LINEAR` (`NEAREST` preserved at 1:1 4K).
- **Copy-backing, batching & VRAM priority (`c6940813d`, `92030ca3c`, `a98a651ba`, `ea733af9e`, `9a25059fb`, `e8ce16d1b`):**
  - `upload_bytes/frame`: `5,890 MB` -> `45.6 MB` (**129x** reduction).
  - `cpu_copy_ms p50`: `1,696 ms` -> `639 ms` (`discovery=233 ms`, `upload=217 ms`, `root_resolution=63 ms`, `publish=40 ms`, `resolve=29 ms`).
  - `batches/frame`: `981` -> `234–240` (4x fewer submissions per world frame; read-only graphics/mesh passes skip global `ALL_COMMANDS` barriers and batch indirect draws).
  - Render target VRAM spill: `1.46 GB` host spill -> `0 B` (`targets_bytes = 4,774 MB VRAM, 0 B HOST`).
  - Process private memory in world: `~27–28 GB` -> `~20.0 GB` (`private_mib=20036`).
- **Live 3D GPU shader profiler & target probe (`0c5d651fe`, `ow3d-fps-wave6-06`):**
  - World frame time at default `2560x1440` internal resolution is `2.7–4.0 s` (`0–1 fps`), with `render_gpu_ms = 1,501–1,995 ms` (`compute=1,111 ms`, `draw=588 ms`, `mesh=274 ms`) and `render_record_ms = 318–405 ms`.
  - Top 4 GPU passes account for `1,151 ms` (58% of GPU time): `#1` `433.4 ms` (`vs=25ebc92075b62822 ps=1cd9bc634417a981`, 180 draws at `2560x1440`), `#2` `329.6 ms` (`cs=6b354d4843907db8`), `#3` `240.4 ms` (`cs=39f0e9aeb156a61c`, 1.06M words, screen-probe rays), `#4` `147.6 ms` (`cs=a3d1a26ad0c8c2cd`, cloudbake/fogvol).
  - With `4.77 GB` consumed by `2560x1440`/`3840x2160` render targets, `657 MB` of sampled textures (`6,062` images) still spill to host RAM (`sampled_bytes = 4 KB VRAM, 657 MB HOST`).
  - World target probe (`frame=2340`) isolated `#18` (`ef05293f6107fc99` cloudbake `768x768`, `nz=0.0%`), `#40` (`f0c91b4d2578f5bf`, `449` NaN pixels in the `43.8%` sky region), and `#45` (`2560x1440` HDR scene, `nz=43.5%`, `avg=0, max=0`).
  - At transition to character control (`frame=2470`, `batch=41114`), a heavy GPU submission exceeded 5 s and triggered Windows TDR (`DEVICE_LOST`, `vkGetDeviceFaultInfoEXT: No fault detected`).
  - Open next: bringing resolution scaling (`1080p` / `2/3` scale), RT-off pass skips and ambient stand-in, further CPU copy/record cuts, fixing the cloudbake/sky NaN/lighting path, resolving the semi-transparent UI 2x2 blend pattern, and reaching the 16 GB commit target.

### Polaris 8x8 world and desktop checkerboard fix (`bb3bf8e8a`)

The RX 580 8x8 world and desktop checkerboard corruption is resolved (`bb3bf8e8a`).

Offline 4K VRAM saturation on the RX 580 produced `0 / 8,294,400` corrupted pixels, ruling out pure VRAM fullness. An 8x8 block phase-matrix audit of prior captures (`frame 3637`, `3638`, `3567`) proved that `present_source` (`3840x2160`) and `swapchain` (`1832x1001`, non-integer `2.096x` scale) failed on the exact same Polaris 20 Render Backend subset (`2/8` RBs on `3637`, `5/8` RBs on `3638`) while `offscreen` (`1832x1001`, drawn `0.2 ms` later after `vkCmdClearColorImage`) succeeded on all `8/8` RBs. Running `VK_LAYER_KHRONOS_validation` on a live 3D world frame (`ow3d-world-val-writers-01`, `OLDWOLF_EAGER_GRAPHICS_PSO=0`) then isolated the exact three Polaris Color Blender violations firing at world entry:
1. `VUID-VkColorBlendEquationEXT-dualSrcBlend-07358` / `07360`: `SRC1_COLOR` / `SRC1_ALPHA` used while `dualSrcBlend` was disabled on the Vulkan device.
2. `VUID-vkCmdDrawIndexed{,Indirect,IndirectCount}-maxFragmentDualSrcAttachments-09239`: dual-source fragment shaders emitted `SV_Target1` as `Location 1` instead of `Location 0, Index 1`.
3. `VUID-vkCmdDrawIndexedIndirect-blendEnable-04727`: `blendEnable=VK_TRUE` set on non-blendable integer attachment `VK_FORMAT_R8_UINT`.

Commit `bb3bf8e8a` enables `dualSrcBlend` and `independentBlend` in `gpu.rs`, adds `format_supports_blend()` to force `blendEnable=false` on non-blendable formats, rewrites dual-source fragment `SV_Target1` to `Location 0, Index 1` (SPIR-V Decoration `32`) with static blend pipelines in `direct/graphics/native.rs`, and resets cached dynamic state on pipeline switches. Verified by 3/3 RX 580 unit tests under `VK_LAYER_KHRONOS_validation` (`0` errors/warnings) and live RX 580 test `ow3d-cb-blend-fix-01` (exe `0B1FD980...`, Jason save): the 3D night sky, stars, clouds, headlight/streetlight bloom, pause-menu blurred world background, in-world tip UI, and Windows desktop all rendered cleanly with zero 8x8 checkerboard corruption (`frame=5332/5333` `pixels=[ed000000...]/[d5000000...]`, `726` ready graphics pipelines, `13 fps` pause menu, `0.5-1 fps` in-world).

The primary remaining FPS bottleneck is now isolated in `ow3d-cb-blend-fix-01.err.log`: during live 3D world frames, `copy_backing` spends `cpu_copy_ms p50 = 1,696 ms/frame` (`upload = 1,023 ms`, `discovery = 374 ms`, `root_resolution = 93 ms`) re-uploading `5.89 GB/frame` with `fallback_group_uses = 90,000/frame` (`no_group = 67,600/frame`, `arm = 22,550/frame`, `fallback_dedup_saved_bytes = 0`), compared to `2.3 MB/frame` (`4.15 ms`) in the pause menu. Fixing this copy-backing upload bottleneck, UI overlay artifacts, world lighting completeness, and the 16 GB process commit target remain open.

## 13 December 2026

The Jason save loaded on the RX 580 and the first visible 3D world image was photographed before the pause menu opened. Palm and other environment silhouettes were recognizable through heavy checker-like corruption. The development test used build `4a5a3c600` with Vulkan validation disabled and a warm pipeline cache. A logged world frame contained 10,654 native draws with mesh work. The run reached 19,744 ready graphics pipelines and about 28 GB peak process commit.

World audio played and the in-game pause menu accepted input. World and desktop corruption were observed, and the rendering queue later stopped making progress while waiting for a title fence signal.

Follow-up work on `ow-gpt-present-private-combined` (now merged into `main`) resolved the label-stall private-import failure, added demand graphics pipeline loading (`OLDWOLF_EAGER_GRAPHICS_PSO=0`), an opt-in fullscreen shader present path (`OLDWOLF_PRESENT_PATH=draw`), VRAM headroom enforcement, GPU-side selection for non-empty terrain mesh export capture (`2d5841a58`), the confirmed root cause fix for `0x33800000` indirect compute dispatch corruption (`19ec0f38f`: descriptor record word 5 carries `float`/`uint`/`sint` numeric kind for branchless `d16` buffer/image I/O with selective warm-cache invalidation), and an offline `OWMESH1` indirect raster runner (`547dd3f2a`, `oldwolf probe-owmesh`).

Live RX 580 test `ow3d-d16-int-fix-01` (exe `D1AF83A1...`, Jason save) confirmed two results: (1) zero `0x33800000` / `indirect_guard` rejections across 3+ full 3D world frames (`frame=36991-36993`, 10,904-11,170 native draws/frame; previously 11 dispatches failed per world frame), and (2) real terrain mesh export capture `terrain-00650-d16fix-01.owmesh` (487,900 bytes, 27/27 active workgroups, 860 triangles, 2,580/2,580 valid in-frustum vertex references). Replaying that captured mesh offline on the RX 580 through the production `Replay::vertex_shader` and `vkCmdDrawIndexedIndirect` path (`1920x1080 R8G8B8A8_UNORM` + reverse-Z `D32_SFLOAT`) rendered all 2,856 terrain foliage pixels cleanly (`zero_alpha=0`, zero 8x8 tile artifacts). This rules out both `0x33800000` compute rejections and mesh/vertex replay as the cause of the remaining live world/desktop checker corruption. Isolating that remaining corruption, stable frame pacing, and the 16 GB process commit target remain open.

## 10 December 2026

Oldwolf runs the title's x86-64 image through the existing loader and non-graphics HLE. Its executable uses the native AMD Vulkan ICD and builds without the legacy graphics feature. Commits b6d839f80, 86bea9273 and 2c085473b cover the design, Windows private and section imports, and real XMem with native recording. Commit 46a34037a adds the launcher, initial retail graphics ABI, Vulkan copies, shader fixtures and presentation. Commit ea964f426 adds root parameters and the standalone Vulkan LUT probe. The latest lead run reached graphics initialization. The first title frame remains pending. All Oldwolf binaries, fixtures and title state live in the dedicated target.

### Lead runs

| Logs in the target | Last observed result | Static diagnosis |
| --- | --- | --- |
| oldwolf-title-first.log / .err.log | Native retail 2.4 device, process exit 3 at guest return RVA 0x2478713 | Device slot 26 (0xd0), GetCustomHeapProperties. The 20-byte struct uses a hidden first return pointer. The three heap kinds used at boot map to device-local and coherent upload/readback memory. |
| oldwolf-title-second.log / .err.log | Heap query passed, guest breakpoint at RVA 0x2478912 | Helper at 0x5a86180 returns false when the returned fence is null. Its callee uses device slot 36 (0x120), initial value 0, flags 1 and the base fence IID. Oldwolf rejected the shared bit. The in-process fence preserves flags and implements completion values and Win32 events. Cross-process handle import/export remains open. |
| oldwolf-title-third.log / .err.log | Shared fence created, process exit 3 at list slot 132 (0x420), guest return RVA 0x2478ba4 | Pipeline sync with arguments 0x700000, 0, 0, 0xffffffffff00. Startup immediately calls cache sync slot 131 (0x418) and closes the list. Compute setup repeats the pair. Vulkan recording now emits a memory dependency for both. No lead run has presented yet. |
| oldwolf-title-fourth.log / .err.log | Shared fence passed. Address buffer at 0xcad0000 failed import, then guest exception 0x80000003 at RVA 0x19f4f58. | Device slot 133 was trying to import the whole declared range from the first XMem view before returning a resource. The original call deliberately crosses multiple views. |
| oldwolf-title-fifth.log / .err.log | Slot 133 registered a deferred 182,452,224-byte buffer at 0x4040000. Guest breakpoint at RVA 0x1cf336c, through 0x5cabb41, 0x2478eba and 0x19f4f54. | The shader-visible descriptor heap was created, but its CPU handle was 0x2aff6150040. The title asserted because it requested a heap at 0x3540000. |
| oldwolf-title-sixth.log / .err.log | Slot 133 buffer and slot 14 heap passed with matching CPU/GPU handles. Exit 3 at guest RVA 0x344188 after two descriptor errors. | Slot 70 had a single-format gate, slot 19 rejected buffer UAVs, and device slot 25 lacked the Win64 aggregate-return entry. The sixth log did not include the first two descriptor records. |

The lead's separate repeat of `probe-lut` exited 0 with a 25,180-byte application cache hit, compilation disallowed, 0.311 ms pipeline creation and 0.017 ms kernel time. The 64 texels matched both endpoint vectors below.

The lead's `probe-pipeline --title-shape` exited 0 with all 35,937 texels. Warm pipeline creation took 0.328 ms and the submission GPU span took 0.144 ms. The 117.153 ms elapsed interval and 0.80/6 process-core average are from the full fixture, starting before Vulkan device creation and ending after CPU validation of the mapped readback. The running title opens the device once. It uses the shared pipeline and dispatch path without the fixture allocations, free-standing readback or CPU texel validation. The executable now reports device, setup and validation timings individually.

The current lead request is one combined graphics ABI port followed by one title run. Existing captures and static analysis drive the port. The lead owns live launches. Tests used package hash b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93. Offline bind resolved 98 HLE, 417 host and 72 title imports with zero unresolved. The same check covered xboxbvhbuilder.dll, amd_fidelityfx_loader_xbox.dll, libhttpclient.gdk.dll and bink2scarlett.dll.

### Retail graphics method inventory

The following census covers the retail vtable entries in victory-gpu plus extra entries identified from the title. Device and resource slots are direct. List reference slots from 59 and queue reference slots from 14 shift up by two in this title. Captures prove activity in several subsystems and do not enumerate all methods or argument combinations. Slots whose purpose is unknown remain identified separately.

| Interface | Slot | Reference entry | Oldwolf |
| --- | ---: | --- | --- |
| Device | 7 | node_count | node_count |
| Device | 8 | queue::create | create_queue |
| Device | 9 | list::create_allocator | create_allocator |
| Device | 10 | pipeline::create_graphics | Pending |
| Device | 11 | pipeline::create_compute | Vulkan pipeline for the qualified menu LUT container. |
| Device | 12 | list::create_list | create_list |
| Device | 13 | check_feature_support | Pending |
| Device | 14 | descriptor::create_heap | Retail placement and owned view, sampler, RTV and DSV heaps. Authored slots use the original title handles. |
| Device | 15 | descriptor::increment_size | view_increment |
| Device | 16 | root::create | root::create. DXBC RTS0 layout parsing and root lifetime. |
| Device | 17 | descriptor::create_cbv | descriptors::constant. Retains CBV guest address and size. |
| Device | 18 | descriptor::create_srv | Native 1D, 2D, array, MSAA, 3D and cube image views, including depth and stencil views. Typed, raw and structured buffer ranges. |
| Device | 19 | descriptor::create_uav | Native 1D, 2D, array and full-mip 3D storage views. Buffer ranges with optional validated counter range. |
| Device | 20 | descriptor::create_rtv | Native 1D and 2D color views with explicit mip, array and MSAA selection. 3D color slices use a 2D array view. |
| Device | 21 | descriptor::create_dsv | Native 1D and 2D depth/stencil views with explicit mip, array and MSAA selection. |
| Device | 22 | descriptor::create_sampler | descriptors::create_sampler. Native sampler cache for supported filter and address modes. |
| Device | 23 | descriptor::copy | descriptors::copy_ranges. Copies authored descriptors among owned heaps. |
| Device | 24 | descriptor::copy_simple | descriptors::copy_simple. Copies authored descriptors among owned heaps. |
| Device | 25 | resource::allocation_info | Win64 return-buffer ABI and checked console placement size/alignment for a resource sequence. |
| Device | 26 | resource::custom_heap_properties | custom_heap_properties |
| Device | 27 | resource::create_committed | create_committed. Committed buffers, local single-sample 2D arrays and 3D images. |
| Device | 28 | resource::create_heap | create_resource_heap. Buffer-capable heaps |
| Device | 29 | resource::create_placed | create_placed_buffer. Placed buffers only |
| Device | 36 | fence::create | fence::create. In-process fences, flags 0 and 1 |
| Device | 37 | removed_reason | removed |
| Device | 38 | resource::copyable_footprints | transfer::footprints. Selected linear upload and readback formats |
| Device | 39 | query::create | Pending |
| Device | 41 | signature::create | Pending |
| Device | 48 | queue::create_x | create_queue_x |
| Device | 57 | native graphics pipeline | Creates three qualified menu shader pairs with normalized vertex attributes, triangle topology, color mask, supported blend and depth state. Reports unavailable recipes explicitly. |
| Device | 61 | descriptor::create_sampler_x | Authors the supported console filters, LODs and address modes in the native sampler cache. |
| Device | 62 | pipeline::create_compute_x | Vulkan LUT pipeline for the empty-extension compute description. |
| Device | 67 | native compute pipeline | Validates the original LUT packet, GFX10 code and resources; shares the Vulkan program with slot 11. |
| Device | 69 | object::ignore | Pending. Debug error filter |
| Device | 70 | descriptor::create_placed_srv | Guest-address buffer ranges and native image views. Linear or addressable console swizzles materialize on the GPU on first use and after a tracked publication. |
| Device | 71 | descriptor::create_placed_uav | Guest-address buffer ranges and native storage images. Equivalent views share the backing so native producers and consumers can use the same image. |
| Device | 73 | list::create_list_x | create_list_x |
| Device | 74 | resource::register_page_pool | Pending |
| Device | 75 | resource::unregister_page_pool | Pending |
| Device | 76 | resource::create_committed | create_committed. Same subset as slot 27. |
| Device | 78 | frame::set_interval | set_frame_interval. Requested title interval |
| Device | 79 | frame::schedule | schedule_frame_event. Null schedule-list path |
| Device | 80 | frame::wait | wait_frame_event. Tick waits and origin tokens |
| Device | 81 | frame::statistics | frame_statistics. Empty statistics until WSI timing feedback |
| Device | 86 | pipeline::create_stream | Validates compute stream subobject bounds; creates the qualified LUT pipeline. |
| Device | 108 | resource::allocation_info2 | Pending |
| Device | 127 | resource::create_committed3 | create_committed3. Committed subset without protected or castable formats |
| Device | 133 | resource::create_at_address | create_buffer_at. Deferred guest address and bounds; actual access imports the relevant XMem ranges. Map and GetGPUVirtualAddress preserve the guest address. |
| List | 7 | object::parent_device | list_parent |
| List | 8 | list_type | list_kind |
| List | 9 | close | close_list |
| List | 10 | reset | reset_list |
| List | 12 | state::draw | Records native instanced triangle-list draws for the qualified menu recipes. |
| List | 13 | state::draw_indexed | Records native 16-bit and 32-bit indexed instances with signed base vertex and start index. |
| List | 14 | state::dispatch | Records the real LUT shader and binds its four typed resources. |
| List | 15 | copy_buffer_region | copy_buffer |
| List | 16 | copy_texture_region | transfer::copy. Color subresources and 3D volume footprint transfers. |
| List | 17 | copy_resource | copy_resource. Equal-sized buffers and matching whole color images |
| List | 19 | resolve | Pending |
| List | 20 | state::topology | Records input topology. Graphics replay currently accepts triangle lists. |
| List | 21 | state::viewports | One viewport with D3D Y mapping. |
| List | 22 | state::scissors | One scissor intersected with the color attachment extent. |
| List | 23 | state::blend_factor | Pending |
| List | 24 | state::stencil_ref | Pending |
| List | 25 | set_pipeline | Retains an Oldwolf pipeline on the list. |
| List | 26 | barrier | Validates the legacy barrier header and orders prior backing access before the next GENERAL-layout use. |
| List | 28 | query_mark | Pending. Begin query |
| List | 29 | query_mark | Pending. End query |
| List | 30 | resolve_queries | Pending |
| List | 32 | state::heaps | root::set_heaps. Retains view and sampler heaps. Invalidates tables when heaps change. |
| List | 33 | ignored_state | root::set_signature::&lt;false&gt;. Compute root signature. |
| List | 34 | ignored_state | root::set_signature::&lt;true&gt;. Graphics root signature. |
| List | 35 | state::compute_table | root::set_table::&lt;false&gt;. Tracks compute table bindings by slot and heap. |
| List | 36 | state::graphics_table | root::set_table::&lt;true&gt;. Tracks graphics table bindings by slot and heap. |
| List | 37 | state::compute_constant | root::set_constant::&lt;false&gt; |
| List | 38 | state::graphics_constant | root::set_constant::&lt;true&gt; |
| List | 39 | state::compute_constants | root::set_constants::&lt;false&gt; |
| List | 40 | state::graphics_constants | root::set_constants::&lt;true&gt; |
| List | 41 | state::compute_view | root::set_address::&lt;false, 0&gt; |
| List | 42 | state::graphics_view | root::set_address::&lt;true, 0&gt; |
| List | 43 | state::compute_view | root::set_address::&lt;false, 1&gt; |
| List | 44 | state::graphics_view | root::set_address::&lt;true, 1&gt; |
| List | 45 | state::compute_view | root::set_address::&lt;false, 2&gt; |
| List | 46 | state::graphics_view | root::set_address::&lt;true, 2&gt; |
| List | 47 | state::index_buffer | Retains an address-backed index view through sealed draws. |
| List | 48 | state::vertex_buffers | Retains address-backed vertex views and commands dynamic strides. |
| List | 50 | state::targets | One color target and one optional depth/stencil attachment. |
| List | 51 | clear_dsv | clear_dsv. Whole depth, stencil or combined clear. |
| List | 52 | clear_rtv | clear_rtv. Whole RTV clear |
| List | 61 | execute_indirect | Pending |
| List | 62 | copy_memory | Pending |
| List | 70 | state::depth_bounds | Records dynamic bounds and applies them to pipelines using the depth-bounds test. |
| List | 71 | write32 | Pending |
| List | 72 | write64 | Pending |
| List | 73 | wait_value | Pending |
| List | 74 | wait_value64 | Pending |
| List | 75 | ignored_state | Pending. Pixel shader depth ordering |
| List | 80 | dispatch_x | Dispatches the qualified compute pipeline when the console extension flags are zero. |
| List | 85 | copy_texture_region_x | transfer::copy_x. Same subset as slot 16. |
| List | 86 | copy_resource_x | copy_resource_x. Same subset as slot 17 |
| List | 100 | state::dispatch_mesh_x | Pending |
| List | 101 | driver_hint | Pending |
| List | 126 | ignored_state | Pending. Shading rate |
| List | 129 | state::dispatch_mesh | Pending |
| List | 131 | sync | pipeline_sync. Vulkan whole-memory ordering |
| List | 132 | sync | pipeline_sync. Vulkan whole-memory ordering |
| List | 139 | reset_x | reset_list_x |
| List | 142 | ignored_state | Pending. Unknown console state flush argument |
| List | 146 | barrier_groups | Pending |
| List | 148 | allocate_upload | Pending |
| Queue | 7 | object::parent_device | queue_parent |
| Queue | 10 | execute | execute |
| Queue | 11 | marker | Pending. Set marker |
| Queue | 12 | marker | Pending. Begin marker event |
| Queue | 13 | marker | Pending. End marker event |
| Queue | 16 | signal | queue_signal |
| Queue | 17 | wait | In-order deferred wait. A producer on another logical queue or the CPU can satisfy a forward wait. |
| Queue | 18 | timestamp_frequency | timestamp_frequency |
| Queue | 23 | suspend (title, provisional) | Pending |
| Queue | 24 | resume (title, provisional) | Pending |
| Queue | 28 | desc | queue_desc |
| Queue | 31 | copy_page_mappings | Pending |
| Queue | 32 | present | PresentX with one initialized source plane enters the same FIFO as execution and fence work. |
| Queue | 34 | signal2_x | queue_signal_x. In-process fence signal |
| Queue | 35 | execute_x | Owns sealed command lists until ready. Native retirement is synchronous and the frame token is unused. |
| Resource | 7 | object::parent_device | resource_parent |
| Resource | 8 | map | map. Mapped/coherent buffers |
| Resource | 9 | unmap | unmap. Persistent coherent mapping |
| Resource | 10 | resource_desc | resource_desc |
| Resource | 11 | gpu_address | gpu_address. Guest address for imported buffers, Vulkan address for other buffers |
| Resource | 14 | heap_properties | resource_heap_properties |

95 of 131 inventoried slots have an Oldwolf entry point. Coverage limitations appear in the table. IUnknown and shared object methods are outside this count.

### Menu capture and compiler fixture

The existing boot/capture_queues/before-world-ops.txt sample contains 222 sampled frame markers, 2,807 draw or indexed rows and 488 dispatch rows. It also records copies, depth and stencil clears, writes, waits, emulated mesh, indirect work, aliasing and submissions.

| Stage pair or dispatch | Shader hashes | Rows |
| --- | --- | ---: |
| VTexTGDither / FTexTGEAlpha | bbc8a9d9207f6dcf / 82ba5eae46a856a4 | 2,070 |
| VBatchVertexEAlpha / FVertexEAlpha | 5b78f46254d0a0f7 / 013b71326830b11b | 460 |
| VS_Blit / PS_BlitColour | 58d926085fca4999 / edc1cad8ffb79bc9 | 230 |
| LUT compute | 052a2316a03b9ba1 | 228 |

The three pairs cover 98.3% of sampled draw rows. The texture pair references BC7 format 98 and placed views with layout 0x105. Sampled draw rows also bind format 19 depth/stencil and a format 28 color target. The current smoke pipeline runs the real blit shaders with synthetic vertex and constant-buffer inputs. The expected hidden-window pixel is [64, 128, 191, 255]. A real menu frame requires actual title pipeline streams, shader bytecode, bound resources and draws. No Oldwolf title PresentX has been observed in any of the three lead runs.

The native graphics recipe looks up the package hash and the GFX10 stage digest recognized by slot 57. Native descriptor metadata puts the draw table in root slot 0. Textured vertex constants occupy byte offset 32 and its pixel SRV occupies byte offset 0. The Batch and Blit CBVs occupy byte offset 0. The textured fragment indexes the sampler heap using the low 28 bits of graphics root slot 1 word 0, clamped to 2047. The verified capture uses index 5. Oldwolf resolves the actual guest slots and specializes the SPIR-V descriptor array reads to element 0 of each compact binding. Images and samplers receive distinct bindings. Vulkan push descriptors publish the consumed bindings and reuse underlying memory and views. Consecutive draws sharing attachments enter one dynamic rendering instance in their original order. The persistent pipeline cache keys driver blobs by shader pair and reuses identical normalized recipes inside each device.

For BC7, Oldwolf uses the shared address layout to populate per-mip row and column offset tables. A native compute dispatch reads the compressed 16-byte blocks from the Vulkan import and writes a temporary linear GPU buffer. The transfer copies the selected compressed mips to an optimal BC7 texture without decoding or recompressing them. The cached native image remains resident across draws. XMem alias remaps and observed host-write publications invalidate the relevant 64 KiB source pages. Direct guest writes outside those publication callbacks and GPU-authored aliases still require coverage. This implementation covers layout 0x105 and the observed 0x00300000 description flags.

The seven DXIL files in shader-oracle came from the existing offline translator. Use its translate subcommand on the package shaders.rpf with --list --jobs 2, VICTORY_TRANSLATE_ONLY set to the seven comma-separated graphics and LUT hashes, VICTORY_HOST_WAVE=64 and VICTORY_EMIT_DUMP set to shader-oracle. The separate dxil-spirv.exe is at tools/dxil-spirv-build/Release, built at 7ce4a2d2aae92fd4a078c10a59178bafa0668af0. For each DXIL file use --bindless --validate --output <file.spv>. All seven validated. The raw standalone bindless conversion uses binding 0 for different descriptor classes. Oldwolf classifies the SPIR-V descriptor variable types and assigns distinct bindings without changing shader instructions or indices. The tool and title-derived binaries reside outside the worktree. Oldwolf links neither the legacy renderer nor its shader translator.

Oldwolf parses RTS0 root signatures and resolves table offsets, inline constants and root-buffer addresses independently for graphics and compute. The root ABI probe serializes a version 1.1 table and updates it through the retail vtables. LUT dispatch resolves only the four participating descriptors and keeps the resources alive through native completion. Static descriptors are captured while recording; volatile ranges are resolved after queue waits clear. The queue fixture deliberately replaces the last CBV after Execute and confirms the queued GPU dispatch observes the replacement. Direct CPU/GPU writes to placed heaps and the graphics binder remain open. [RTS0 layout](https://llvm.org/docs/DirectX/DXContainer.html#root-signature-rts0-part).

### Hardware observations

The AMD 25.8.1 ICD exposes fixed wave64 and coherent host imports. XMem remapping keeps the Vulkan import live across addresses. A 1 MiB read plus a 1 MiB write took 0.100–0.194 ms in shared memory and 0.014–0.025 ms in VRAM across initial samples. Zero staging copies occur in the shared probe. The 1,432-byte Vulkan application cache is restored in a fresh process with a cache-only hit.

| Offline sample on RX 580 / i5-9600K | Wall time | GPU queue span / busy estimate | Oldwolf cores / system busy | Largest wall component |
| --- | ---: | ---: | ---: | ---: |
| 512 graphics ABI copy submissions, early sample | 50.787 ms | 9.286 ms / 18.28% | CPU process counter below tick resolution / 16.67% | 43.935 ms submitting and waiting |
| 64 color clears and blits through ABI WSI, early sample | 1,078.691 ms | 3.227 ms / 0.30% | 0.06 of 6 / 3.38% | 1,008.119 ms FIFO acquisition |
| 512 ABI copy submissions after shared immutable lists and root support | 58.846 ms | 11.272 ms / 19.15% | 0.27 of 6 / 13.64% | 51.183 ms submitting and waiting |
| 64 ABI blits after volume and root support | 1,097.649 ms | 3.263 ms / 0.30% | 0.06 of 6 / 6.67% | 1,014.235 ms FIFO acquisition |
| One menu LUT workgroup with fixture inputs | 3.313 ms | 0.017 ms / 0.50% | Below CPU accounting resolution | 0.768 ms recording and 0.606 ms submission and wait, plus fixture setup |
| 64 synthetic draws using actual boot blit shaders | 759.298 ms | 2.428 ms / 0.32% | 0.06 of 6 / 12.15% | 735.144 ms FIFO acquisition |
| Retail LUT through split PSO, mixed static and volatile table, dispatch and fence | 1.805 ms submission window | 0.050 ms / 2.77% | Below CPU accounting resolution | 1.389 ms recording and descriptor setup, 0.377 ms submitting and waiting |
| Retail LUT at captured 5×5×33 dispatch dimensions, 35,937 texels | 2.413 ms submission window | 0.139 ms / 5.76% | Below CPU accounting resolution in the submission window | 1.747 ms recording and descriptor setup, 0.598 ms submitting and waiting |
| 512 ABI copies with logical queue scheduler | 55.216 ms | 11.286 ms / 20.44% | 0.28 of 6 / 16.67% | 48.382 ms submitting and waiting |

The copy run spent 94.5 µs per submission in the host submit/wait interval. Removing synchronous retirements allows the production path to overlap recording and GPU work. The difference between GPU span and wall time is 43.930 ms across this microbenchmark. That interval bounds the room for improvement under this particular submission pattern and includes host recording and driver latency. A cold retail LUT compile took 142.577 ms. The mixed static and volatile run took 0.397 ms with compilation disallowed and the existing 25,180-byte cache hit. Device setup and the warm workload together took 111.727 ms and averaged 0.84 of six process cores.

The captured-size LUT run used the original validated code with fixture inputs restored only after a CPU fence releases the queued list. The allocated volume matches the observed 33×33×33 shape; rounding the X and Y group counts exercises edge workgroups. The check read every pitched texel and verified alpha, finite RGB, the one-group reference point and two corners. The application cache hit took 0.483 ms. The full process window averaged 0.98 of six CPU cores over 111.963 ms and includes Vulkan device startup. The 0.139 ms GPU span includes dispatch and readback. Logs record these as shader and queue fixture intervals.

The graphics build passed `probe-graphics` under Khronos validation with no validation errors, then passed four more normal processes. All three shader pairs produced their expected pixels through slot 57 and native list replay. The test applies a nonzero start index, a nonzero base vertex, a streamed BC7 mip that starts above mip 0 and console sampler heap index 5. Expected scan points were [255, 1, 1, 255], [1, 255, 1, 255], [255, 255, 0, 255] and [64, 128, 191, 255]. The same image was reused for 64 submissions. A subsequent host write swapped the two BC7 colors with exactly one renewed upload. The test's color/depth resources, index buffers and inputs are synthetic. The game shaders are the qualified package stages.

In the three fastest normal 64-submit samples, total wall time was 14.437–17.441 ms, the GPU timestamp fraction was 20.62–28.96%, and the host submit/wait interval was 10.995–14.764 ms. One sample registered 1.08 of six process cores, and two were below accounting resolution. Fixture timings include three graphics draws, attachment clears and readback per batch. Do not extrapolate these as title frame times. Warm Vulkan cache hits for all three graphics variants were 0.092–0.351 ms in the final repeat, except for a 2.113 ms hit on one textured variant sample. The BC7 detile compute compiled cold at 9.471 ms during PSO setup, then hit the cache with compilation disallowed at 0.077–0.438 ms.

The latest warm LUT measured 124.975 ms end to end, split into 117.074 ms device creation, 4.631 ms fixture setup, 3.147 ms queue submission and fence work, and 0.082 ms CPU texel checking. GPU timestamps span 0.145 ms of that work, including readback. Pipeline creation within the fixture setup was 0.395 ms cache-only. Enabling Vulkan robust buffer access produced one fresh driver cache variant, and the repeat confirmed the new variant is persisted. See oldwolf-offline-lut-warm-phases.log, oldwolf-offline-graphics-validation.log and oldwolf-offline-graphics-repeat.log.

The converted menu LUT pipeline compiled on the Radeon driver in 165.296 ms cold and 0.319 ms warm in separate processes. The 25,180-byte persisted cache reported an application hit with compilation disabled. These are pipeline creation measurements. The dispatch probe uses that pipeline and verifies all 64 output texels in an 8x8x1 format 10 volume with synthetic inputs. Endpoints in half-float bits were [0037, 0037, 0037, 3c00] and [3300, 3300, 0037, 3c00]. The game capture at frame 31985 dispatched 5x5x33, with a 2x2 format 2 image, a 33x33x33 format 10 volume and constant buffers of 128 and 2704 bytes. For the translated SPIR-V, root push word 5 chooses the selector CBV in set 5. Its word 5 gives a heap base byte address from which the sampled descriptor, storage image and constants are at byte offsets 0, 32, 64 and 96. Unknown color-grading values cannot be taken from the first four floats in the trace. The fixture uses a zero heap base, zero optional-branch controls and a scale of 1/32. The 3D image ABI also checks a separate raw upload/readback cycle including all three depth slices and a native storage view.

Queue timestamps measure work spans and exclude presentation waits. These probes establish hardware correctness and identify synchronous harness overhead. There is no Oldwolf title frame, frame-time gain or hardware-limit estimate. The legacy minimum-settings measurements of 52.31–58.11 GPU ms and 316.53–352.05 CPU-ms per frame remain the live baseline. After the first genuine frame, record active intervals, Oldwolf CPU core use, queue gaps, shader/pipeline compilation, streaming, present backpressure and frame times. The largest repeatable cost drives the next change.

### Reproduce offline

~~~powershell
$dir = "$env:LOCALAPPDATA\RpfViewer\devtools\ext\oldwolf-special-target"
$title = 'D:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\game_scarlett_master.exe'
$env:CARGO_TARGET_DIR = $dir
$env:OLDWOLF_DXC = "$env:LOCALAPPDATA\RpfViewer\devtools\dxc-1.9.2609\bin\x64\dxc.exe"
cargo build --release -p oldwolf
& "$dir\release\oldwolf.exe" probe-hle
& "$dir\release\oldwolf.exe" probe-memory
& "$dir\release\oldwolf.exe" probe-cache
& "$dir\release\oldwolf.exe" probe-cache
& "$dir\release\oldwolf.exe" bind-title $title
$vs = (Get-ChildItem "$dir\shader-oracle\*58d926085fca4999*.verified.spv").FullName
$ps = (Get-ChildItem "$dir\shader-oracle\*edc1cad8ffb79bc9*.verified.spv").FullName
& "$dir\release\oldwolf.exe" probe-present $vs $ps
$lut = (Get-ChildItem "$dir\shader-oracle\*052a2316a03b9ba1*.verified.spv").FullName
& "$dir\release\oldwolf.exe" probe-compile $lut
& "$dir\release\oldwolf.exe" probe-lut $lut
& "$dir\release\oldwolf.exe" probe-pipeline "$dir\shader-oracle\052a2316a03b9ba1.xbox-dxbc"
& "$dir\release\oldwolf.exe" probe-pipeline "$dir\shader-oracle\052a2316a03b9ba1.xbox-dxbc" --title-shape
& "$dir\release\oldwolf.exe" probe-graphics
~~~

Check oldwolf root bindings verified, oldwolf image ABI verified, oldwolf fence ABI verified, oldwolf HLE bridge passed, unresolved=0, the center pixel, and oldwolf title LUT dispatch verified with texels=64. A warm LUT run must show cache-only=true and app-hit=true. bind-title maps and binds code without invoking entry or TLS. run-title is reserved for the lead. Title state lives in release/oldwolf-title beside the binary. Unsupported entries log object, decimal slot, hex vtable offset and stack to stderr and the isolated crash log.

Check `oldwolf retail LUT verified` in oldwolf-offline-pipeline.log and oldwolf-offline-pipeline-title-shape.log, and `oldwolf forward queue waits verified` in oldwolf-offline-forward-waits.log. In the captured-size log, expect `groups=5x5x33 texels=35937` and the last texel `[3c00, 3c00, 3c00, 3c00]`. The pipeline probe requires the adjacent `052a2316a03b9ba1.gfx10` original instruction artifact and the qualified `052a2316a03b9ba1.spv` under shader-oracle. Set `OLDWOLF_SHADER_DIR` only to use a different artifact directory.

For the graphics probe and live runtime, copy each of the six menu graphics `*.verified.spv` files in shader-oracle to `<16-character shader hash>.spv` in the same folder. The probe additionally uses each shader's `<hash>.gfx10` extracted from the original stage listed below. Captured-size fixture inputs are synthetic. Check `oldwolf retail graphics verified` for the rendered pixels and `warm-uploads=0 refresh-uploads=1` for BC7 publication behavior. The lead launcher adds first-PresentX logging and reports GPU timestamps, CPU cores, WSI time and p95 frame interval every 120 completed presents.

### Pipeline ABI evidence

The old runtime reports at least 8,192 uses of device slot 57 (0x1c8) and 128 of slot 67 (0x218) in historical logs. In the mapped image, disassemble guest RVA 0x2477578 for slot 57 and 0x24800d5 for slot 67. Both call as (device, record, IID, out pointer), load the IID from preferred VA 0x1461e06b8 and test the HRESULT. Slot 57 passes a per-record address at R12+0x40 and writes the first pointer immediately before call. Slot 67 passes offset 0x18 of a matching record found through a keyed table. Legacy diagnostics dump 16 initial words for each record and its first referenced address. Preserve both formats separately from the slot 86 pipeline stream until their shader, state and lifetime contracts are known. Record locations are relative to PE base 0x140000000 in the saved DLL.

The split record layout is corroborated by local xmem commit 37bb30f96a376d146e3dc5e4cc5c0d8e4c2eee4e and Leonida-enx commit 1812e0bd1ee1bfc54006edcc1e400e91d5cdd57f. Slot 67 takes a 0x48-byte structure containing the root pointer and four pointer/length spans for packet, shader hash, instructions and resource records. The LUT is 8×8×1, wave64 and has a 12,928-byte GFX10 stage. The split fixture accepts only the matching original stage hash, native instructions, packet and four resource records. Slot 57 takes a 0x108-byte structure with a root pointer, register and input state spans and seven pairs of instruction/resource spans. The parser reads attachments, topology, sample mask and packed input semantic records. It identifies the six sampled menu stages by both the package HASH record and the native instruction digest on the code span declared by metadata. The three qualified pairs enter the native graphics cache with decoded state and drive list replay. Unknown pairs and unsupported state combinations emit a recipe error.

To recover the raw LUT container, open the package shaders.rpf at 0xcd4cfa7. Read four little-endian words for record size, magic 0xddce7, repeated size and decompressed size. Inflate record size minus 12 bytes from the current position with raw DEFLATE. To recover the instruction artifact, find the DXIL part and its XDAT table at part-data offset 0x18. Entries begin at 0x24. Find direct FSSM kind 12 or inflate the zlib stream of kind 13 XBCH after its 24-byte header using the packed length at byte 8. Skip the 16-byte FSSM header, read the stage-record offset at payload byte 0x60 for compute, 0x28 for vertex or 0x30 for pixel. Read the two little-endian 64-bit instruction offset and length values at that record. Keep the raw outputs under shader-oracle. Direct dxil-spirv conversion of all seven wrapped Xbox containers failed to parse. The offline unwrap and validation path above produced the SPIR-V files.

### Implementation order for the combined run

1. Complete lifetime and memory plumbing for address-based resources, native image views, heap and page maps, and stage-correct synchronization. Keep guest VA and Vulkan addresses separate so alias remaps can reuse a physical import.
2. Build device descriptors, root layouts and pipeline-stream parsing. Integrate real menu shader pairs and LUT with the original bound constants and textures. Exercise upload, sampled draws, depth, compute and color presentation together offline.
3. Complete replay and queue ordering across observed direct, compute and copy operations. Carry cross-queue fence and memory dependencies to timeline submissions, retire resources on completion, and test forward waits. The current probe submits synchronously. Continue coverage for indirect, mesh, the remaining reference operations and world rendering.
4. The lead owns the first combined run with the Vulkan menu pipelines, BC7 placement, indexed draws and compute LUT. Capture the first real PresentX and GPU/CPU timings. An unsupported graphics call reports the decimal slot and guest stack, with exit code 3 on the fatal diagnostic path. After the first visible frame, use the measured CPU and queue gaps to guide async retirement and wider pipeline coverage.

### Address buffer crossing XMem partitions

The title calls slot 133 at RVA 0x1e8684c through startup helpers 0x5c5ff00 and 0x1e86440. It builds one CPU-virtual arena with five adjacent partitions. It maps the physical page list beginning at the fourth virtual partition, then assigns the page runs to virtual partitions in order four, five, one, two, three. The slot 133 buffer starts at partition three and spans three, four and five. The boundary from partition three to four wraps the physical section's offsets. Partition four and five may be coalesced. The old renderer's `resource::create_at_address` stores `Backing::Address` and the declared length. It registers later copy tracking for buffers rather than requiring a single view at object creation. The caller converts the failed HRESULT to false and asserts at 0x19f4f58. The fourth log lacked the declared byte length. The new slot 133 line records it.

Oldwolf now has a guest-address resource with no eager allocation. The CPU map and guest GPU-address call return the original virtual address. A native copy or texture footprint resolves and pins only its byte span when recording the Vulkan submission. The XMem resolver validates coverage, merges physically consecutive runs from the same section and aliases the remaining runs into independent adjacent Windows placeholders. AMD imports that assembled virtual window as one Vulkan buffer. The cache identifies it by ordered physical section generations and offsets, so an existing import can survive relocation of the title alias. Testing Radeon external-buffer capabilities showed `HOST_ALLOCATION_EXT` importable for ordinary buffers and unavailable when queried with sparse binding flags. The stitched import preserves the original pages without an upload or copy-back.

The reproduction is `oldwolf.exe probe-hle` in the dedicated target. It maps three adjacent 64 KiB-granularity sections from a reordered physical allocation in both two-run and three-run arrangements. The shader reads and writes across the boundaries, and the retail ABI fixture creates a larger declared range, obtains the original CPU and GPU address and verifies a Vulkan buffer copy reaches the original mappings. Relevant log markers are `oldwolf stitched XMem import`, `oldwolf slot 133 verified` and `oldwolf XMem partitions verified`.

The RX 580 passed both cases with Khronos validation enabled and implicit layers disabled, then passed with the normal loader configuration. The probe registered a 4 MiB description over 2 MiB of mapped title pages, imported both 2 MiB arrangements with zero data copies and checked a 1 MiB retail Vulkan copy plus warm replay. Normal cold import took 0.931 ms for the two-run layout and 1.013 ms for three runs. The GPU kernel measured 0.379 and 0.392 ms, and the ordinary contiguous import measured 0.387 ms. Warm replay reused both imports. Shader, BC7, queue and captured-size LUT probes also passed. The fifth title run reached the following descriptor heap creation.

### Title-placed descriptor heap

The title helper at RVA 0x5cabb00 divides the 0x2600000-byte span by the 32-byte CBV/SRV/UAV increment from device slot 15. Its callee at 0x1cf3280 calls device slot 14 with a 0x20-byte retail 2.4 record. The four standard words at offsets 0x00 through 0x0c carry type, count, flags and node mask. At 0x1cf32d0 and 0x1cf32d5 the caller writes the guest base at offset 0x10 and byte count at offset 0x18. The heap's slot 9 returns the CPU handle at 0x1cf3358. The branch at 0x1cf336a compares that result with the supplied guest base. The fifth run fell through to the breakpoint at 0x1cf336c. The success path calls heap slot 10 for shader-visible heaps and stores the GPU minus CPU handle delta. The legacy descriptor code in `crates/victory-gpu/src/descriptor.rs` corroborates the placement record and matching handles.

Oldwolf now validates the descriptor count and placement interval. It registers the supplied guest base, preserves the caller's ownership and returns that base in both heap handle getters when shader-visible. CPU-only heaps return a zero GPU handle. A zero placement address requests ordinary owned storage. Registration rejects overlapping live heap intervals so they cannot replace each other's slot metadata. Placed registration avoids allocating and zero-filling a second 38 MiB even though the heap declares 1,245,184 slots. Vulkan metadata still comes from slot authoring and descriptor copy calls. Direct guest writes to console descriptor records remain pending.

`oldwolf.exe probe-hle` reproduces the retail call through vtable slot 14 using a 38 MiB caller-owned span. It verifies the description and both handle getters, writes a CBV at the first slot, copies it to the last slot and checks that release removes native metadata while leaving the backing intact. The same record with address zero verifies ordinary owned storage. The normal loader measured 0.011 ms for placed creation and 4.883 ms for owned creation. The Khronos validation run measured 0.017 ms and 4.814 ms respectively, with no validation errors and implicit layers disabled. These are one-time heap creation measurements, outside frame pacing. The logs are `oldwolf-offline-placed-heap.log` and `oldwolf-offline-placed-heap-validation.log`. The indexed BC7 graphics and captured-size LUT regressions passed, with a 0.140 ms LUT GPU span and a 0.257 ms application cache hit. See the matching `-graphics.log` and `-lut.log` in the target. Release Clippy and all four unit tests passed.

### Boot view formats and allocation query

Inspected the legacy `boot/victory_simo_*/run.log` set and extracted bound records from `boot/capture_queues/before-world-ops.txt`. The capture is a sampled menu and preroll trace. The logs include later frames and synthesized null descriptors. The inventory below covers varieties visible in those menu samples. The seventh run enables `OLDWOLF_DESCRIPTOR_CENSUS=1` to report each unique incoming slot, format, dimension, layout, flags and sample count, including null records.

| View | Menu evidence |
| --- | --- |
| Placed buffer SRV | 29 sampled records. Structured format 0, stride 2, and raw format 39, flag 1. The raw example spans 45,613,056 dwords in the 182,452,224-byte slot 133 arena. |
| Placed image SRV | 4,283 sampled records. 2D 4 KiB formats 28, 41, 56, 87, 95, 98 and 99. 2D linear format 10 and 3D 4 KiB format 10. Layout field 0x100 denotes explicit linear and 0x105 denotes the standard 4 KiB swizzle. |
| Resource SRV | Bound 2D formats 2, 10, 16, 28, 34, 41, 42, 54 and 3D format 10. Legacy depth views use format 21 or 22 on resource 19 and 119 or 120 on resource 44. Null format 42 is seen in buffer, 1D, 2D, 3D and cube slots. |
| UAV | Menu allocation census shows 2D formats 2 and 42 and 3D format 10. The sixth run confirms an additional resource-backed buffer UAV. The trace also contains synthesized format 42 null UAVs in buffer, 1D, 2D, array and 3D slots. |
| RTV and DSV | Captured RTV formats 10, 26, 28, 34 and 35, with 2,800 draw records referencing format 28. Depth resources use 19 and 53, with 20 and 55 as their typed DSV formats. |

The slot 25 call at title RVA 0x344182 passes a hidden 16-byte return buffer in RCX, device in RDX, one visible node in R8D, one description in R9D and the description pointer on the stack. It reads the structure at 0x344188 and checks that the size fits in 32 bits at 0x344190. A second call site in the helper requests 4 KiB alignment at 0x34413f and retries with default alignment when the returned alignment differs. Oldwolf computes the guest size with the shared console texture layout and aligns each resource before packing the next. The query allocates no Vulkan resources. The legacy layout library models color, depth and stencil planes and omits hardware compression metadata.

The view decoder reads active ABI union fields. Buffer descriptors retain the resource, validated byte range, format or stride, access and optional counter range. The range resolves against the current XMem mapping when used. This build verifies buffer creation and range resolution. General shader binding for these buffer descriptors still depends on qualifying shader pipelines that consume them. Attachment descriptors carry the native view and exact mip and layer range into clears and draws. The placed image path detiles linear and non-XOR console modes in Vulkan from a per-axis address table. It handles compressed blocks and packed 1- and 2-byte elements without CPU pixel copies. Known equivalent placed image views share the native image. For example, a 256x256 R32 placed mip selects 262,144 source bytes. CPU builds 513 address words, or 2,052 bytes of metadata. Publication reuses the uploaded image on unchanged frames. [D3D12 buffer UAV fields](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_buffer_uav). [Vulkan rendering attachments](https://docs.vulkan.org/refpages/latest/refpages/source/VkRenderingAttachmentInfo.html).

Texture aliasing across different interpretations remains open. The legacy logs show native R32_UINT writes later read as R9G9B9E5. A differently interpreted view requires alias tracking and an appropriate Vulkan view or GPU conversion. Reading CPU backing from an XOR-tiled image and exporting GPU-written contents back to guest pages also remain open, as do packed formats seen only in the broader legacy frame census, including 65 and 115. Oldwolf creates and uses native storage views for qualified producers and keeps the observed pixels at full resolution.

On the RX 580, `probe-hle`, `probe-graphics` and `probe-pipeline --title-shape` passed with Vulkan validation and with the ordinary AMD loader. The allocation result was 4,096 bytes aligned to 4,096, and 196,608 bytes aligned to 65,536 for a texture and buffer sequence. The view probe resolved the raw, typed and structured buffer ranges, including a counter, and verified separate native depth and stencil views. Indexed BC7 preserved the four reference pixels, with zero uploads on 64 warm replays and one after a tracked write. The odd 33x31 R16 case verified both sides of a texture on the GPU. The LUT fixture used slot 70 for its sampled input and slot 71 for its storage output. It validated 35,937 texels and a 0.160 ms native GPU span. Graphics warm replay measured 4.641 GPU ms over 64 batches, compared with 4.625 ms in the previous BC7-only build. The native graphics fixture spent 14.559 ms in submit and wait and had 27.86% queue span occupancy in that measurement window. Test CPU usage was below accounting resolution in that short window. The full LUT test averaged 0.58 of six cores including device creation and readback. Log files are `oldwolf-offline-boot-views-probe-{hle,graphics,pipeline}-{native,validation}.log`. The first live frame and live performance gain remain pending.

### Combined lead run

~~~powershell
$dir = "$env:LOCALAPPDATA\RpfViewer\devtools\ext\oldwolf-special-target"
$env:OLDWOLF_SHADER_DIR = "$dir\shader-oracle"
$env:OLDWOLF_DESCRIPTOR_CENSUS = '1'
& "$dir\release\oldwolf.exe" run-title 'D:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\game_scarlett_master.exe' `
    1> "$dir\oldwolf-title-seventh.log" 2> "$dir\oldwolf-title-seventh.err.log"
$LASTEXITCODE
~~~

Start with the currently played title instance closed. Look for `oldwolf boot descriptor` records at slots 70 and 19 and the `oldwolf allocation info | slot=25` result. Check stderr for the first rejected call. Look for `oldwolf first title PresentX`, verify the visible frame and keep both logs. Once 120 presents complete after the first, `oldwolf metrics title-render-window` reports process core use and native queue span, and `oldwolf title frame timing` reports frame pacing, render and present GPU time, and WSI waits. For an earlier exit, retain the first unsupported or rejected method with the full stack and the crash log under release/oldwolf-title/crashes.log. The lead owns this live test.
