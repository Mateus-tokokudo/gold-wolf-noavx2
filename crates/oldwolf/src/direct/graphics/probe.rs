use std::{path::PathBuf, ptr, sync::Arc, time::Instant};

use anyhow::{Context, Result, ensure};

use super::{BufferBinding, Pair, Scissor, Viewport};
use crate::{
    com::{self, HResult, Ref, This},
    direct::*,
    metrics::Sample,
};

fn raw<T: com::Object>(value: &Ref<T>) -> This {
    ptr::from_ref(&**value).cast_mut().cast()
}

fn make<T: com::Object>(call: impl FnOnce(*mut This) -> Result<HResult>) -> Result<Ref<T>> {
    let mut value = ptr::null_mut();
    let hr = call(&mut value)?;
    ensure!(hr == com::OK, "graphics fixture ABI returned {hr:#x}");
    let reference =
        unsafe { Ref::borrow_raw(value) }.context("graphics fixture returned a foreign object")?;
    unsafe { com::release::<T>(value) };
    Ok(reference)
}

fn solid_bc7(rgba: [u8; 4]) -> [u8; 16] {
    // Mode 6 uses two seven-bit endpoints and one shared p-bit per
    // endpoint. Both endpoints are identical, so every selector is zero.
    assert!(rgba.iter().all(|value| value & 1 == rgba[0] & 1));
    let mut bits = 1u128 << 6;
    let mut position = 7;
    for value in rgba {
        let endpoint = u128::from(value >> 1);
        bits |= endpoint << position;
        bits |= endpoint << (position + 7);
        position += 14;
    }
    bits |= u128::from(rgba[0] & 1) << position;
    bits |= u128::from(rgba[0] & 1) << (position + 1);
    bits.to_le_bytes()
}

pub(crate) fn run(archive: Option<PathBuf>, present: bool) -> Result<()> {
    super::native::late::turn_off();
    if let Some(archive) = archive {
        ensure!(archive.is_file(), "missing shader archive {}", archive.display());
        shader_archive::start(archive);
    }
    let artifacts = pipeline::shader_directory()?;
    let tex_root_blob = crate::binding::graphics_root_fixture(0, true)?;
    let blit_root_blob = crate::binding::graphics_root_fixture(27, false)?;
    let batch_root_blob = crate::binding::graphics_root_fixture(3, false)?;
    let startup = Instant::now();
    unsafe {
        let device = make::<Device>(|out| Ok(create(ptr::null(), &VERSION, &DEVICE11, out)))?;
        println!(
            "oldwolf graphics probe device | wall-ms={:.3}",
            startup.elapsed().as_secs_f64() * 1000.0
        );
        let dev = raw(&device);
        let signature = |blob: &[u8]| {
            make::<root::Signature>(|out| {
                Ok(root::create(
                    dev,
                    0,
                    blob.as_ptr(),
                    blob.len(),
                    &root::IID,
                    out,
                ))
            })
        };
        let tex_root = signature(&tex_root_blob)?;
        let blit_root = signature(&blit_root_blob)?;
        let batch_root = signature(&batch_root_blob)?;
        let queue = make::<Queue>(|out| {
            Ok(create_queue(
                dev,
                &QueueDesc {
                    kind: 0,
                    priority: 0,
                    flags: 0,
                    nodes: 1,
                },
                &QUEUE,
                out,
            ))
        })?;
        let allocator = make::<Allocator>(|out| Ok(create_allocator(dev, 0, &ALLOCATOR, out)))?;
        let list = make::<List>(|out| {
            Ok(create_list(
                dev,
                0,
                0,
                raw(&allocator),
                ptr::null_mut(),
                &LIST,
                out,
            ))
        })?;
        let item = raw(&list);
        let heap = |kind, count, flags| {
            make::<ViewHeap>(|out| {
                Ok(create_view_heap(
                    dev,
                    &ViewHeapDesc {
                        kind,
                        count,
                        flags,
                        nodes: 1,
                    },
                    &HEAP,
                    out,
                ))
            })
        };
        let views = heap(0, 4, 1)?;
        let sampler = heap(1, 6, 1)?;
        let rtv = heap(2, 1, 0)?;
        let dsv = heap(3, 1, 0)?;
        // The first shader-visible view heap creates the native pipeline layout.
        let create_pso = |pair, root| {
            make::<pipeline::Pipeline>(|out| {
                pipeline::native::graphics_fixture(dev, root, pair, &artifacts, out)
            })
        };
        let blit = create_pso(Pair::Blit, raw(&blit_root))?;
        let textured = create_pso(Pair::Textured, raw(&tex_root))?;
        let batch = create_pso(Pair::Batch, raw(&batch_root))?;
        let duplicate = create_pso(Pair::Textured, raw(&tex_root))?;
        ensure!(
            Arc::ptr_eq(
                textured.native_graphics().context("fixture did not create a native graphics pipeline")?,
                duplicate.native_graphics().context("duplicate fixture pipeline is not native")?,
            ),
            "identical graphics recipe missed the in-process cache"
        );
        let color = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 320,
            height: 180,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 1,
        };
        let resource = |kind, desc| {
            make::<Resource>(|out| {
                let heap = HeapProperties {
                    kind,
                    cpu_pages: 0,
                    pool: 0,
                    creation_nodes: 1,
                    visible_nodes: 1,
                };
                Ok(create_committed(
                    dev,
                    &heap,
                    0,
                    &desc,
                    0,
                    ptr::null(),
                    &RESOURCE,
                    out,
                ))
            })
        };
        let target = resource(1, color)?;
        // Keep the window alive through all presents and destroy the swapchain first.
        let mut presentation = if present {
            let window = crate::present_probe::Window::new_visible()?;
            let presenter = crate::wsi::Presenter::new(device.gpu.clone(), window.0)?;
            Some((presenter, window))
        } else {
            None
        };
        let mut present_target = || -> Result<()> {
            if let Some((presenter, _)) = &mut presentation {
                let image = target.color().context("graphics fixture lost its color target")?;
                presenter.blit(&image, true)?;
                crate::copy_backing::frame(false);
            }
            Ok(())
        };
        let depth = resource(
            1,
            ResourceDesc {
                format: 19,
                flags: 2,
                ..color
            },
        )?;
        let buffer = |kind, width| {
            resource(
                kind,
                ResourceDesc {
                    dimension: 1,
                    width,
                    height: 1,
                    format: 0,
                    layout: 1,
                    flags: 0,
                    ..color
                },
            )
        };
        let mapped = |resource: &Resource| {
            resource
                .buffer()
                .and_then(BufferView::mapping)
                .map(|p| p.as_ptr().cast::<u8>())
                .context("graphics fixture buffer is not mapped")
        };
        let output = buffer(3, 1280 * 180)?;
        let vertices = buffer(2, 96)?;
        let blit_vertices = buffer(2, 108)?;
        let batch_vertices = buffer(2, 160)?;
        let indices = buffer(2, 8)?;
        let tex_cbv = buffer(2, 256)?;
        let blit_cbv = buffer(2, 256)?;
        let batch_cbv = buffer(2, 768)?;
        mapped(&vertices)?.cast::<[f32; 24]>().write([
            0., 0., 0., 0., 0., 0., 1., 1., 1., 1., -1., -1., 1., 1., 1., 1., 3., -1., 1., 1., 1.,
            1., -1., 3.,
        ]);
        mapped(&blit_vertices)?.cast::<[f32; 27]>().write([
            -1., -1., 0., 0.25, 0.5, 0.75, 1., 0., 0., 3., -1., 0., 0.25, 0.5, 0.75, 1., 0., 0.,
            -1., 3., 0., 0.25, 0.5, 0.75, 1., 0., 0.,
        ]);
        mapped(&batch_vertices)?.cast::<[f32; 40]>().write([
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 0., 1., 0., 0., 0., 1., -1., -1., 1.,
            1., 0., 1., 0., 0., 0., 1., 3., -1., 1., 1., 0., 1., 0., 0., 0., 1., -1., 3.,
        ]);
        mapped(&indices)?.cast::<[u16; 4]>().write([99, 0, 1, 2]);
        mapped(&tex_cbv)?.cast::<[f32; 16]>().write([
            1., 0., 0., 0., 0., 1., 0., 0., 0.5, 0., 0., 0.5, 0., 0., 0., 0.5,
        ]);
        mapped(&blit_cbv)?
            .add(32)
            .cast::<[f32; 4]>()
            .write([1., 1., 1., 1.]);
        mapped(&batch_cbv)?.write_bytes(0, 768);
        mapped(&batch_cbv)?
            .cast::<[f32; 8]>()
            .write([1., 0., 0., 0., 0., 1., 0., 0.]);
        let texture = ResourceDesc {
            width: 64,
            height: 64,
            mip_levels: 3,
            layout: 0x105,
            flags: 0x0030_0000,
            format: 98,
            ..color
        };
        use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
        let tiled = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth_or_array: 1,
            mips: 3,
            format: 98,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .map_err(|error| anyhow::anyhow!("fixture Xbox BC7 layout: {error:?}"))?;
        let layout = &tiled.planes[0].layout;
        let storage = buffer(2, layout.bytes_from(1))?;
        let mut level = Vec::new();
        for _ in 0..8 {
            for x in 0..8 {
                level.extend_from_slice(&solid_bc7(if x < 4 {
                    [255, 1, 1, 255]
                } else {
                    [1, 255, 1, 255]
                }));
            }
        }
        let source =
            std::slice::from_raw_parts_mut(mapped(&storage)?, layout.bytes_from(1) as usize);
        let mut encoded = vec![0; layout.size as usize];
        layout
            .tile(&mut encoded, 1, 0, &level, 128, 1024)
            .map_err(|error| anyhow::anyhow!("tile fixture BC7 mip: {error:?}"))?;
        source.copy_from_slice(&encoded[..source.len()]);
        // Placed texture descriptors carry the title-visible source address.
        // The shader receives a Vulkan device address after the runtime resolves it.
        let address = if crate::copy_backing::enabled() {
            source.as_ptr() as u64
        } else {
            gpu_address(raw(&storage))
        };
        let view = [
            98u32,
            4,
            5768,
            0,
            1,
            1,
            0,
            0,
            0,
            0,
            address as u32,
            (address >> 32) as u32,
            0,
            0,
            0,
            0,
        ];
        type PlacedSrv = unsafe extern "system" fn(This, *const ResourceDesc, *const u32, u64);
        let place: PlacedSrv = abi_method(dev, 70);
        place(dev, &texture, view.as_ptr(), views.start);
        let placed_view = match device
            .views
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .view(views.start)
        {
            Some(descriptors::Slot::Image(view)) => view,
            _ => anyhow::bail!("probe placed BC7 descriptor was not authored"),
        };
        let placed = placed_view
            .placed
            .as_ref()
            .context("probe BC7 placement is missing")?;
        type Cbv = unsafe extern "system" fn(This, *const u32, u64);
        let cbv: Cbv = abi_method(dev, 17);
        for (index, buffer) in [&tex_cbv, &blit_cbv, &batch_cbv].into_iter().enumerate() {
            let address = gpu_address(raw(buffer));
            cbv(
                dev,
                [
                    address as u32,
                    (address >> 32) as u32,
                    buffer.desc.width as u32,
                ]
                .as_ptr(),
                views.start + 32 * (index as u64 + 1),
            );
        }
        let mut sample_desc = [0u32; 27];
        sample_desc[6..9].fill(3);
        sample_desc[16] = 1;
        type SamplerX = unsafe extern "system" fn(This, *const u32, u64);
        let make_sampler: SamplerX = abi_method(dev, 61);
        make_sampler(dev, sample_desc.as_ptr(), sampler.start + 5 * 16);
        create_rtv(dev, raw(&target), ptr::null(), rtv.start);
        create_dsv(dev, raw(&depth), ptr::null(), dsv.start);
        clear_rtv(item, rtv.start, &[0.0, 0.0, 0.0, 1.0], 0, ptr::null());
        clear_dsv(item, dsv.start, 3, 1.0, 0, 0, ptr::null());
        type Set = unsafe extern "system" fn(This, This);
        type SetHeaps = unsafe extern "system" fn(This, u32, *const This);
        type SetTable = unsafe extern "system" fn(This, u32, u64);
        type SetWord = unsafe extern "system" fn(This, u32, u32, u32);
        type ViewportFn = unsafe extern "system" fn(This, u32, *const Viewport);
        type ScissorFn = unsafe extern "system" fn(This, u32, *const Scissor);
        type TopoFn = unsafe extern "system" fn(This, u32);
        type BufferFn = unsafe extern "system" fn(This, u32, u32, *const BufferBinding);
        type IndexFn = unsafe extern "system" fn(This, *const BufferBinding);
        type TargetsFn = unsafe extern "system" fn(This, u32, *const u64, i32, *const u64);
        type DrawIndexed = unsafe extern "system" fn(This, u32, u32, u32, i32, u32);
        type Draw = unsafe extern "system" fn(This, u32, u32, u32, u32);
        let set_pso: Set = abi_method(item, 25);
        let set_root: Set = abi_method(item, 34);
        let set_heaps: SetHeaps = abi_method(item, 32);
        let set_table: SetTable = abi_method(item, 36);
        let set_word: SetWord = abi_method(item, 38);
        let viewport: ViewportFn = abi_method(item, 21);
        let scissor: ScissorFn = abi_method(item, 22);
        let topology: TopoFn = abi_method(item, 20);
        let vertex: BufferFn = abi_method(item, 48);
        let index: IndexFn = abi_method(item, 47);
        let targets: TargetsFn = abi_method(item, 50);
        let indexed: DrawIndexed = abi_method(item, 13);
        let draw: Draw = abi_method(item, 12);
        set_root(item, raw(&tex_root));
        set_heaps(item, 2, [raw(&views), raw(&sampler)].as_ptr());
        set_table(item, 0, views.start);
        set_word(item, 1, 5, 0);
        viewport(
            item,
            1,
            &Viewport {
                x: 0.,
                y: 0.,
                width: 320.,
                height: 180.,
                min: 0.,
                max: 1.,
            },
        );
        scissor(
            item,
            1,
            &Scissor {
                left: 0,
                right: 200,
                top: 0,
                bottom: 180,
            },
        );
        topology(item, 4);
        targets(item, 1, &rtv.start, 0, &dsv.start);
        set_pso(item, raw(&textured));
        vertex(
            item,
            0,
            1,
            &BufferBinding {
                address: gpu_address(raw(&vertices)),
                size: 96,
                stride_or_format: 24,
            },
        );
        index(
            item,
            &BufferBinding {
                address: gpu_address(raw(&indices)),
                size: 8,
                stride_or_format: 57,
            },
        );
        indexed(item, 3, 1, 1, 1, 0);
        set_root(item, raw(&batch_root));
        set_table(item, 0, views.start + 96);
        set_pso(item, raw(&batch));
        vertex(
            item,
            0,
            1,
            &BufferBinding {
                address: gpu_address(raw(&batch_vertices)),
                size: 160,
                stride_or_format: 40,
            },
        );
        scissor(
            item,
            1,
            &Scissor {
                left: 200,
                right: 240,
                top: 0,
                bottom: 180,
            },
        );
        indexed(item, 3, 1, 1, 1, 0);
        set_root(item, raw(&blit_root));
        set_table(item, 0, views.start + 64);
        set_pso(item, raw(&blit));
        vertex(
            item,
            0,
            1,
            &BufferBinding {
                address: gpu_address(raw(&blit_vertices)),
                size: 108,
                stride_or_format: 36,
            },
        );
        scissor(
            item,
            1,
            &Scissor {
                left: 240,
                right: 320,
                top: 0,
                bottom: 180,
            },
        );
        draw(item, 3, 1, 0, 0);
        transfer::probe_readback(dev, item, &target, &output)?;
        ensure!(
            close_list(item) == com::OK,
            "graphics fixture failed to record the list"
        );
        let sample = Sample::begin();
        execute(raw(&queue), 1, &item);
        ensure!(
            removed(dev) == com::OK,
            "graphics fixture GPU submission failed"
        );
        let totals = device
            .native_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .totals;
        sample.print(
            "retail-menu-graphics-first",
            totals.batches,
            totals.gpu,
            totals.record,
            totals.submit_wait,
        );
        let pixels = mapped(&output)?;
        let pixel = |x: usize, y: usize| pixels.add((y * 320 + x) * 4).cast::<[u8; 4]>().read();
        let read = || {
            [
                pixel(40, 90),
                pixel(180, 90),
                pixel(220, 90),
                pixel(270, 90),
            ]
        };
        let seen = read();
        let expected = [
            [255, 1, 1, 255],
            [1, 255, 1, 255],
            [255, 255, 0, 255],
            [64, 128, 191, 255],
        ];
        ensure!(
            seen == expected,
            "graphics fixture expected {expected:?}, received {seen:?}"
        );
        present_target()?;
        let sample = Sample::begin();
        for _ in 0..64 {
            execute(raw(&queue), 1, &item);
        }
        ensure!(
            removed(dev) == com::OK && read() == expected,
            "warm graphics replay differs"
        );
        ensure!(
            placed.uploads() == 1,
            "warm BC7 publication uploaded more than once"
        );
        let warm = device
            .native_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .totals;
        sample.print(
            "retail-menu-graphics-warm",
            warm.batches - totals.batches,
            warm.gpu - totals.gpu,
            warm.record - totals.record,
            warm.submit_wait - totals.submit_wait,
        );
        for row in level.chunks_exact_mut(128) {
            let (left, right) = row.split_at_mut(64);
            left.swap_with_slice(right);
        }
        layout
            .tile(&mut encoded, 1, 0, &level, 128, 1024)
            .map_err(|error| anyhow::anyhow!("update fixture BC7 mip: {error:?}"))?;
        source.copy_from_slice(&encoded[..source.len()]);
        crate::guest::host_write_observed(address as usize, source.len());
        execute(raw(&queue), 1, &item);
        ensure!(
            removed(dev) == com::OK
                && read() == [expected[1], expected[0], expected[2], expected[3]]
                && placed.uploads() == 2,
            "BC7 publication did not refresh after a host write"
        );
        present_target()?;
        println!(
            "oldwolf retail graphics verified | native PSOs, placed BC7 mip, indexed draw and color blit | pixels={seen:?} warm-uploads=0 refresh-uploads=1"
        );
        let unorm = ResourceDesc {
            width: 33,
            height: 31,
            mip_levels: 1,
            format: 56,
            ..texture
        };
        let tiled = super::super::placed::console_texture(&unorm)?;
        let layout = &tiled.planes[0].layout;
        let storage = buffer(2, tiled.size)?;
        let destination = std::slice::from_raw_parts_mut(mapped(&storage)?, tiled.size as usize);
        let linear: Vec<_> = (0..31)
            .flat_map(|_| (0..33).flat_map(|x| if x < 16 { [255, 255] } else { [0, 0] }))
            .collect();
        layout
            .tile(destination, 0, 0, &linear, 66, 66 * 31)
            .map_err(|error| anyhow::anyhow!("tile fixture R16 mip: {error:?}"))?;
        let address = if crate::copy_backing::enabled() {
            destination.as_ptr() as u64
        } else {
            gpu_address(raw(&storage))
        };
        let mut view = view;
        view[0] = 56;
        view[4] = 0;
        view[10] = address as u32;
        view[11] = (address >> 32) as u32;
        place(dev, &unorm, view.as_ptr(), views.start);
        execute(raw(&queue), 1, &item);
        let pixels = read();
        ensure!(
            removed(dev) == com::OK && pixels[..2] == [[255, 0, 0, 255], [0, 0, 0, 255]],
            "R16 placed texture bytes did not survive GPU detiling: {pixels:?}"
        );
        present_target()?;
        println!("oldwolf placed R16 verified | odd 33x31 mip | red and black samples");
        if let Some((presenter, window)) = &mut presentation {
            println!("oldwolf graphics fixture complete | close the test window to exit");
            let image = target.color().context("graphics fixture lost its color target")?;
            window.show_until_closed(|| presenter.blit(&image, false))?;
        }
    }
    Ok(())
}
