# Replaying a single indexed draw

The ignored test `direct::mesh::harness::tiny::tiny_triangles_real_draw` needs a trusted, complete snapshot of **one** indexed job from the 1280×720 pipeline with VS `0a2ea81ca59d6510` and PS `19acd330dacc8f32`. Dump 489, batch 765890, row 66 contains 247 draws. Pick one large, nonempty job that changes both colour and depth. The TSV cannot identify its precise input bytes.

Capture after the frame's producers and expansion, just before that job draws. Save the inputs at the same point in execution, including the attachment contents left by preceding draws. The existing replay-only OWMC writer misses indexed jobs and caps copies. A terrain OWMESH export, the shader cache and the TSV cannot replace this snapshot.

## One-shot live capture

On a build with this recorder, arm `TINY_CAPTURE=1` in the diagnostics menu or through the live switch file. Default 0. Leave the destination `C:\gold-wolf\.ow-shrink-stage\tiny-0a2ea81c` absent. Look for `oldwolf tiny capture` in the log. The switch resets at a frame boundary after success, an existing destination, an I/O failure, 12 attempts or a 600-frame search. It can stall rendering while armed.

A probe with private usage marks learns dynamic slots. On a later occurrence of the same topology, the recorder snapshots the inputs anew and repeats the probe. Only the latter job supplies file contents. A new slot requires another attempt. The job must have at least 1,024 triangles and change both colour and depth. An unresolved fallback, unsupported view, oversized buffer or inconsistent descriptor stops publication. The cap is 512 MiB including the manifest. The NTFS transaction requires at least another 1 GiB free and never replaces an existing directory.

`manifest.txt` lists the pipeline, source paths, vertex usage flags, VS atomic-OR count, bounds and depth settings, guard size and BLAKE3 hashes. `driver-vs.spv` and `driver-ps.spv` are the exact module inputs to Vulkan after table bounds processing. The two test modules preserve the real patches before that processing. If the VS writes usage marks, this is a diagnostic capture. The offline test still rejects it. Do not substitute an unpatched VS.

## Input directory

Use little-endian u32 words unless specified. Slots use the actual Vulkan array indices. Include every descriptor read by either shader, including fallback descriptors. Use the real modules after any stage-specific patches and before the runtime table bounds pass. The runner repeats that pass. Use the same V4 bounds setting as the capture.

| File | Contents |
|---|---|
| `0a2ea81ca59d6510.owmc` | `MeshInputCapture::encode` with the 16-character VS hash, final 32 push words, actual group count and all set 1 binding 0 storage buffer ranges, including root windows, as BindlessSlot entries. Each entry starts at its descriptor offset and contains its entire word-aligned range. No stale addresses are dereferenced by this shader pair. |
| `vs.spv`, `19acd330dacc8f32.spv` | Raw vertex and fragment SPIR-V with main entry points. Use the buffer-only VS, without subgroup operations, stores to external memory or residency writes. |
| `draws.bin`, `indices.bin` | Actual 20-byte expanded commands with the count already resolved, and the referenced uint8 index buffer in 384-byte slots. Preserve firstIndex or rebase it when extracting slots. Keep vertexOffset = 128 × group, one instance and firstInstance zero. |
| `state.bin` | 23 words. Vulkan cull mode, front face, negative viewport height flag. Then front and back stencil state, each in the order failOp, passOp, depthFailOp, compareOp, compareMask, writeMask, reference. Then six Vulkan colour write masks. |
| `before.bin`, optional `after.bin` | Tight raw planes in copy order. Six 4-byte colour planes (Vulkan 43, 37, 37, 37, 83, 37), D32 float bits, then S8 bytes. Each file is 26,726,400 bytes. An after-image also checks the baseline against the capture. |
| `records.bin` | Entire set 0 binding 0 buffer including the guard used by the capture. |
| `texels.bin` | Pairs of slot and Vulkan format for binding 4. Each `texel-<slot>.bin` contains the exact word-aligned view range. Use an empty table if unused. |
| `images.bin` | Each binding 1 view has seven words. Slot, typed DXGI format, width, height, levels, layers, array flag. Each `image-<slot>.bin` has all layers tightly packed per mip in increasing mip order, each complete mip padded to four bytes. Only 2D and 2D array identity views. |
| `samplers.bin` | Each binding 3 sampler has twelve words. Slot, Vulkan magFilter, minFilter, mipmapMode, U/V/W addressMode, raw float bits of mipLodBias, minLod, maxLod, maxAnisotropy (zero disables), then borderColor. Normalized coordinates, no comparison, standard weighted reduction. |

Only use opaque, single-sample triangle lists, standard sample centres, full viewport and scissor, depth range 0–1, clipping enabled, no bias, no blending, no observable primitive ID, depth test and write with GREATER_OR_EQUAL and stencil enabled. The capture must have in_order false. Inputs outside this contract need another fixture.

## Running

Use the repository build lock and close the game before running this command. The Python launcher and Vulkan SDK tools glslc, spirv-dis, spirv-as, spirv-opt and spirv-val must be on PATH. Set OLDWOLF_TINY_DRAW to the directory above and OLDWOLF_DEPTH_HIZ to the captured setting. Use OLDWOLF_SPIRV_V2=1 for a records table with a 4096-byte guard. Do not run this test with incomplete descriptor snapshots.

```powershell
cargo test --offline --locked -p oldwolf --bin oldwolf -- direct::mesh::harness::tiny::tiny_triangles_real_draw --exact --ignored --nocapture --test-threads=1
```

A uses the captured list. B uses an independent device-local copy of the filter output made before timing. C regenerates the filtered commands and indices in a separate region on every run. The kernel reads only vertices referenced by the input, keeps triangle order and uses the original push constants. Binding 6 reserves the first MiB for usage marks. Only the test owns the following scratch bytes.

Counter and readback passes precede timing. A byte difference in any colour, depth, stencil or usage plane stops the test. After six warm-ups per mode, report medians of 30 rotating runs per mode. C minus B estimates the incremental filter cost including synchronization. A timing pass on one snapshot cannot establish bit identity for arbitrary frames.
