# For developers

Code layout, tools and switches. What the project is and how to build it: [README](../README.md).

## Layout

| Path | What |
|---|---|
| `crates/oldwolf` | the runtime: Vulkan device, memory, command lists, presentation |
| `crates/oldwolf/src/spirv` | console ISA → SPIR-V translator (`cfg.rs` structurizer, `lower/` per instruction family, `tests.rs` GPU tests) |
| `crates/oldwolf/src/direct` | D3D12-style title API on Vulkan: descriptors, bindless set, pipelines, transfers, uploads |
| `crates/oldwolf/src/image*.rs` | images, 64 MiB block pool, spill |
| `crates/victory-*` | loader, HLE, formats and the shader front end shared with the older runtime |

## Tools

| Command | Use |
|---|---|
| `oldwolf.exe precompile <game folder\|dump dir>` | translate every program and build its pipelines into the disk cache on all cores, before the game starts (`OLDWOLF_SHADER_DIR` = cache) |
| `oldwolf.exe replay-native-misses <native-misses> [shaders.rpf]` | replay refused recipes into a fresh translation cache. See the offline workflow below. |
| `oldwolf.exe spirv-census <dir\|file> [stage:cs\|vs\|ps] [filter]` | translate many programs, list **every** gap per program, ranked by how many programs it blocks |
| `oldwolf.exe spirv-compile <in> <out.spv>` | translate one program (check with `spirv-val --target-env vulkan1.3`) |
| `oldwolf.exe probe-native-lut <container>` | run the menu LUT shader natively and hash the output against the reference path |
| `cargo test --release -p oldwolf -- --test-threads=1` | GPU tests on the real device |

Useful switches: `OLDWOLF_DUMP_PROGRAMS=<dir>` (save every program a run loads, input for the census), `OLDWOLF_STUB=0` / `OLDWOLF_NATIVE=0` / `OLDWOLF_MESH=0` (turn off stubbing what is not native yet / native programs / native mesh draws; all on by default), `VICTORY_FRAME_INTERVAL_MS=<ms>` (frame lock in place of the title's 30 fps, 0 = no limit), `OLDWOLF_IMAGE_POOL=0`, `OLDWOLF_IMAGE_SPILL=0`, `OLDWOLF_IMAGE_COMPAT=0` (old image paths), `OLDWOLF_SPIRV_TIME=1` (translation timing).

### Offline replay of refused pipelines

Set `OLDWOLF_NATIVE_MISS_DIR` to a new capture directory and
`OLDWOLF_CAPTURE_NATIVE_MISSES=1` for the capture run. The usual
`OLDWOLF_DUMP_PROGRAMS\\native-misses` destination remains available.
An explicit `0` disables both. OWM1 deduplicates identical recipes and
logs omissions at 80,000 entries or 1 GiB. The creation call exposes the
serialized RTS0 layout, stage records and packet. Dynamic bindings set
later at dispatch are outside the pipeline recipe.

Use the matching translation options and key lists. Each cold run requires
a fresh `native` directory and no `OLDWOLF_TRANSLATION_CACHE_OVERLAY`.
Run the command with redirected output on Windows.

```powershell
$env:OLDWOLF_SHADER_DIR = "$work\\cold"
$env:OLDWOLF_TRANSLATION_CACHE_OVERLAY = '0'
$env:OLDWOLF_COMPUTE_ARCHIVE_VARIANT = '0'
$env:OLDWOLF_REPLAY_SAMPLERS = "$primary\\native\\samplers.txt"
$env:OLDWOLF_REPLAY_SPIRV_VAL = '1'
Start-Process -FilePath $exe -WindowStyle Hidden -Wait -ArgumentList @(
  'replay-native-misses', ('"{0}"' -f $capture), ('"{0}"' -f $archive)
) -RedirectStandardOutput "$work\\cold.log" -RedirectStandardError "$work\\cold.err"
```

`OLDWOLF_COMPUTE_ARCHIVE_VARIANT=layout` tries the captured code with
the original root layout. Value `1` additionally allows another native
compilation of the same compute shader when the reflected live program
fails. Both require the matching archive. The lookup checks the shader
hash, native identity prefix, stage, group size, wave width, user SGPR
count and resource bindings. An unmatched program uses the captured
compiler input. Legacy one-field captures contain only a reconstructed
FSPX container and are counted separately. Graphics recipes require the
archive and use the graphics replay path.

Both variant modes validate new modules automatically. On Windows the
validator is launched with CREATE_NO_WINDOW. For an incremental check,
set `OLDWOLF_REPLAY_INCREMENTAL=1`, choose a fresh output directory and
point `OLDWOLF_TRANSLATION_CACHE_OVERLAY` at the verified native directory.
Ready entries appear as `cached` and are excluded from the validation
count. Cached refusals and misses are translated again.

Inspect `replay.tsv` beside `native` for the compute key, identity,
reason, capture file and selected program. `OLDWOLF_REPLAY_SPIRV_VAL=1`
checks successful compute translations with `spirv-val --target-env vulkan1.3`.
The existing `samplers.txt` must be an exact prefix of the new list.
Constant sampler slots are baked into shaders. A run that adds samplers
needs the complete list in the writable cache before loading any program.
Use a separate writable cache with a copy of that list and the existing
driver cache. Put the verified replay's `native` directory first in
`OLDWOLF_TRANSLATION_CACHE_OVERLAY`, retain the other overlays and append
the old writable `native` directory last. Restore the old cache directory
and overlay list to roll back. A translation cache contains SPIR-V
and binding metadata. The Vulkan driver maintains its own pipeline cache.
