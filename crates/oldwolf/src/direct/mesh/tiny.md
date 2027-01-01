# Replaying one indexed G-buffer draw

The ignored tests use a complete snapshot of **one** 1280×720 job. A row in a frame dump can cover many jobs. Its total time cannot serve as a single draw's baseline.

## One-shot capture

Arm one row at a time with **Capture one G-buffer job** in Diagnostics or the live switch file. Default `TINY_CAPTURE=0` disables the recorder. Each destination below is relative to `C:\gold-wolf\.ow-shrink-stage`. Leave it absent.

| Switch | Destination |
|---|---|
| `TINY_CAPTURE=1` | `tiny-0a2ea81ca59d6510-19acd330dacc8f32` |
| `TINY_CAPTURE=2` | `tiny-adc5c689b0552cc2-64ea0f3428db6a24` |
| `TINY_CAPTURE=3` | `tiny-321d411b20a35ef9-4e1ca5001eccbd27` |
| `TINY_CAPTURE=4` | `tiny-b7a81f5b96f4ca93-43e24028d4a1faef` |
| `TINY_CAPTURE=5` | `tiny-adb3ace598f95ee2-84fa3f0e36ec63f4` |

Watch for `oldwolf tiny capture` and `saved` in the log. Capture can stall rendering. It disarms at a frame boundary after success, an existing destination, an I/O failure, 80 attempts or 600 frames. Wait for disarm before selecting another row.

A private probe learns dynamically indexed descriptors. It redirects usage marks, disables attachment writes and suppresses the probe's storage image write. On a later occurrence of the topology the recorder snapshots the inputs anew and repeats the probe. Only that job supplies package data. Publication requires at least 1,024 triangles, changes to both colour and depth, stable pipeline selection and complete resources. An unresolved fallback, unsupported view, new slot or oversized input prevents publication. The package including manifest is capped at 512 MiB. The NTFS transaction requires another 1 GiB free and never replaces an existing directory.

## Input directory

Use only trusted captures. The manifest identifies the selected pair, pipeline, usage settings, guard bytes and BLAKE3 hashes. All words are little-endian u32 unless specified. Slots are actual Vulkan array indices.

| File | Contents |
|---|---|
| `<vs>.owmc` | MeshInputCapture with 16-digit VS hash, final 32 push words, group count and all used set 1 binding 0 buffer ranges, including root windows. |
| `vs.spv`, `<ps>.spv` | Diagnostic copies before final variant and bounds processing. |
| `driver-vs.spv`, `driver-ps.spv` | Exact installed modules. All three graphics draws use them unchanged. |
| `draws.bin`, `indices.bin` | 20-byte indexed commands and 384-byte slots of uint8 indices. One instance, firstInstance zero, vertexOffset = 128 × group. |
| `positions.bin` | Probe clip xyzw float bits and presence word per vertex, 128 entries per group. Used only for CPU counting. |
| `state.bin` | Cull mode, front face, negative viewport height flag. Then front and back stencil state (failOp, passOp, depthFailOp, compareOp, compareMask, writeMask, reference) and six colour write masks. |
| `before.bin`, `after.bin` | Six 4-byte colour planes (Vulkan 43, 37, 37, 37, 83, 37), D32 bits and S8. Each file is 26,726,400 bytes. |
| `records.bin` | Entire set 0 binding 0 buffer with its guard. |
| `texels.bin` | Slot and Vulkan format for binding 4. Each `texel-<slot>.bin` contains the view range. |
| `images.bin` | Slot, typed DXGI format, width, height, levels, layers, kind (0 sampled 2D, 1 sampled 2D array, 2 sampled 1D, 4 storage 2D). Each `image-<slot>.bin` has all layers packed per mip with four-byte padding. Storage images also have `after-image-<slot>.bin`. |
| `samplers.bin` | Slot, magFilter, minFilter, mipmapMode, U/V/W addressMode, raw float bits of mipLodBias, minLod, maxLod, maxAnisotropy (zero disables), then borderColor. Normalized coordinates, no comparison, standard weighted reduction. |

Opaque unordered single-sample triangle lists only. Standard sample centres, full viewport and scissor, depth range 0–1, clipping enabled, no bias or blending, depth test and write with GREATER_OR_EQUAL and stencil enabled.

## Tests

Close the game and take the repository build lock. Set `OLDWOLF_TINY_DRAW` to one package. For GPU replay set `OLDWOLF_DEPTH_HIZ` to the recorded value and use `OLDWOLF_SPIRV_V2=1` for a 4096-byte guard. GPU replay needs the Python 3 launcher and Vulkan SDK tools glslc, spirv-dis, spirv-as, spirv-opt and spirv-val on PATH.

```powershell
cargo test --offline --locked -p oldwolf --bin oldwolf -j 3 -- direct::mesh::harness::tiny::count::tiny_triangles_counts --exact --ignored --nocapture --test-threads=1
cargo test --offline --locked -p oldwolf --bin oldwolf -j 3 -- direct::mesh::harness::tiny::tiny_triangles_real_draw --exact --ignored --nocapture --test-threads=1
```

The first command counts triangles on the CPU. The second recomputes positions on the GPU from the driver's VS. CPU counts are diagnostic because rounding may differ. Reasons are exclusive in this order: common outside plane, no sample centre in the padded box, rejected winding. The face count follows the draw's cull mode (0 none, 1 front, 2 back). Near clipping or numerical uncertainty keeps a triangle.

A draws the original list. B draws an independent copy prepared by a counted dispatch. C regenerates the list each time with an uninstrumented kernel. Both kernels use only the position slice. They never pre-set usage marks. The first MiB of binding 6 starts at zero for each draw and collects the union of VS and PS marks. The remaining scratch space belongs to the test.

Compare A with recorded outputs and compare B and C with A. Report every plane, lost and added usage bits and pipeline statistics before timing. After six warm-ups per mode, report median and min–max of 30 rotating runs. Any mismatch disqualifies the result, even if timings look favourable. Stop if A−B < 25% of A or C−B > half of A−B. A negative C−B is inconclusive. A pass applies only to that recording.
