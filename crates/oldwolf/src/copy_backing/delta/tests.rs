use super::*;

#[test]
fn gather_region_budget_uses_gpu_time_and_only_grows_when_full() {
    let mut budget = GatherBudget::default();
    budget.last_regions = 64;
    budget.observe(1.0);
    assert_eq!(budget.regions, 128);
    budget.last_regions = 128;
    budget.observe(1.0);
    assert_eq!(budget.regions, 160);
    budget.observe(8.0);
    assert_eq!(budget.regions, 160);
    for _ in 0..12 {
        budget.observe(24.0);
    }
    assert_eq!(budget.regions, 16);
    for _ in 0..40 {
        budget.last_regions = budget.regions;
        budget.observe(1.0);
    }
    assert_eq!(budget.regions, 1024);
}
use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

#[test]
#[ignore = "offline Vulkan benchmark, requires OLDWOLF_COPY_BACKING=1"]
fn delta_roundtrip() -> Result<()> {
    assert!(crate::image_memory::shared_budget());
    let gpu = Gpu::open()?;
    let runtime = Runtime::new(&gpu)?;
    let d = &gpu.device;
    let pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?
    };
    let cmd = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1),
        )?[0]
    };
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
    for (len, host) in [
        (4096 + 4, true),
        (4096 + 28, true),
        (11010048, true),
        (58221568, true),
        (11010048, false),
        (8396800, false),
    ] {
        let src = Buffer::new(
            &gpu,
            len + 4,
            if host {
                Placement::CopyHost
            } else {
                Placement::CopyLocal
            },
        )?;
        let bitmap = Buffer::new(&gpu, len.div_ceil(GROUP) * 4, Placement::Mapped)?;
        if src.cached_system_mapping {
            let data = unsafe {
                std::slice::from_raw_parts_mut(
                    src.mapping().unwrap().as_ptr().cast::<u8>().add(4),
                    len as usize,
                )
            };
            data.fill(0);
            let mut guest = vec![0u8; len as usize];
            let base = guest.as_mut_ptr() as u64;
            let mut host_pool = HostPool::default();
            let mut samples = Vec::new();
            for i in 0..24 {
                host_pool.used = 0;
                let start = std::time::Instant::now();
                let copies = data
                    .chunks(STAGE_BLOCK as usize)
                    .map(|chunk| host_pool.snapshot(chunk).unwrap())
                    .collect::<Vec<_>>();
                data[0] ^= 1;
                data[len as usize - 1] ^= 1;
                let mut publication = dirty::Publication::default();
                for (index, (old, new)) in copies
                    .iter()
                    .zip(data.chunks(STAGE_BLOCK as usize))
                    .enumerate()
                {
                    publication.write(base + index as u64 * STAGE_BLOCK, new, old);
                }
                publication.flush();
                assert_eq!(guest[0], data[0]);
                assert_eq!(guest.last(), data.last());
                if i >= 3 {
                    samples.push(start.elapsed());
                }
            }
            samples.sort_unstable();
            println!(
                "bytes={len} cpu_snapshot_publish p50={:?} p90={:?}",
                samples[10], samples[18]
            );
        }
        // Force both placements independently of current VRAM headroom.
        for local in [false, true] {
            let before = Buffer::new(
                &gpu,
                len,
                if local {
                    Placement::Scratch
                } else {
                    Placement::ScratchHost
                },
            )?;
            let mut expected = vec![0u32; len.div_ceil(GROUP) as usize];
            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                d.cmd_fill_buffer(cmd, src.handle, 4, len, 0);
                d.end_command_buffer(cmd)?;
                let init = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(
                    gpu.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&init)],
                    fence,
                )?;
                d.wait_for_fences(&[fence], true, u64::MAX)?;
                d.reset_fences(&[fence])?;
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                for offset in [0, 28, 32, 1020, 1024, 2076, len - 4] {
                    d.cmd_fill_buffer(cmd, src.handle, offset + 4, 4, 0);
                }
                d.cmd_fill_buffer(cmd, src.handle, 3072 + 4, 1024, 0);
                barrier(
                    d,
                    cmd,
                    S::ALL_TRANSFER,
                    A::TRANSFER_WRITE,
                    S::COPY,
                    A::TRANSFER_READ,
                );
                copy(d, cmd, src.handle, 4, before.handle, 0, len);
                barrier(
                    d,
                    cmd,
                    S::COPY,
                    A::TRANSFER_READ,
                    S::ALL_TRANSFER,
                    A::TRANSFER_WRITE,
                );
                for offset in [0, 28, 32, 1020, 1024, 2076, len - 4] {
                    d.cmd_fill_buffer(cmd, src.handle, offset + 4, 4, 0xabcd);
                    expected[(offset / GROUP) as usize] |= 1 << ((offset % GROUP) / TILE);
                }
                // Contention from all 64 lanes and a full bitmap word.
                d.cmd_fill_buffer(cmd, src.handle, 3072 + 4, 1024, u32::MAX);
                expected[3] = u32::MAX;
                barrier(
                    d,
                    cmd,
                    S::ALL_TRANSFER,
                    A::TRANSFER_WRITE,
                    S::COMPUTE_SHADER,
                    A::SHADER_STORAGE_READ,
                );
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, runtime.pipeline);
                for at in (0..len).step_by(STAGE_BLOCK as usize) {
                    runtime.dispatch(
                        cmd,
                        before.address + at,
                        src.address + 4 + at,
                        bitmap.address + at / GROUP * 4,
                        (len - at).min(STAGE_BLOCK),
                    );
                }
                barrier(
                    d,
                    cmd,
                    S::ALL_COMMANDS,
                    A::MEMORY_WRITE,
                    S::HOST,
                    A::HOST_READ,
                );
                d.end_command_buffer(cmd)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let mut times = Vec::new();
                for iteration in 0..24 {
                    let start = std::time::Instant::now();
                    d.queue_submit2(
                        gpu.queue,
                        &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
                        fence,
                    )?;
                    d.wait_for_fences(&[fence], true, u64::MAX)?;
                    if iteration >= 3 {
                        times.push(start.elapsed());
                    }
                    d.reset_fences(&[fence])?;
                    let actual = std::slice::from_raw_parts(
                        bitmap.mapping().unwrap().as_ptr().cast::<u32>(),
                        expected.len(),
                    );
                    assert_eq!(actual, expected);
                }
                times.sort_unstable();
                println!(
                    "bytes={len} host={host} local_baseline={local} p50={:?} p90={:?}",
                    times[10], times[18]
                );
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
            }
        }
    }
    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
    }
    Ok(())
}

#[test]
#[ignore = "GPU, requires OLDWOLF_COPY_BACKING=1"]
fn baselines_of_a_batch_in_flight_are_not_reused() -> Result<()> {
    let gpu = Gpu::open()?;
    let mut runtime = Runtime::new(&gpu)?;
    let first = runtime.baseline(STAGE_BLOCK)?;
    let second = runtime.baseline(4096)?;
    assert_eq!(runtime.lent_bytes(), 2 * STAGE_BLOCK);
    // The next batch starts while the first one still holds its blocks.
    runtime.reset();
    let next = [runtime.baseline(STAGE_BLOCK)?, runtime.baseline(4096)?];
    for slice in &next {
        assert_ne!(slice.buffer.handle, first.buffer.handle);
        assert_ne!(slice.buffer.handle, second.buffer.handle);
    }
    assert_eq!(runtime.lent_bytes(), 4 * STAGE_BLOCK);
    let kept = first.buffer.handle;
    drop((first, second));
    runtime.reset();
    // Retired blocks come back, the pool does not grow without end.
    assert!(runtime.baselines.iter().any(|block| block.handle == kept));
    drop(next);
    for _ in 0..8 {
        runtime.reset();
        runtime.baseline(4096)?;
    }
    assert_eq!(runtime.lent_bytes(), 0);
    assert!(runtime.lent.is_empty() && runtime.baselines.len() <= HOT_BLOCKS);
    Ok(())
}

#[test]
fn host_pool_is_bounded_and_never_overwrites_pending_data() {
    let mut pool = HostPool::default();
    let mut input = vec![0x12; 4097];
    let snapshot = pool.snapshot(&input[3..4096]).unwrap();
    input.fill(0xfe);
    pool.used = 0;
    assert!(pool.snapshot(&input).is_none());
    assert_eq!(snapshot.as_slice(), &[0x12; 4093]);
    drop(snapshot);
    for _ in 0..HOST_BLOCKS {
        assert_eq!(pool.snapshot(&input).unwrap().as_slice(), input);
    }
    assert!(pool.snapshot(&input).is_none());
    pool.used = 0;
    assert!(pool.snapshot(&vec![0; STAGE_BLOCK as usize + 1]).is_none());
    assert_eq!(pool.snapshot(&[1]).unwrap().as_slice(), &[1]);
}

#[test]
fn mapped_publication_preserves_cpu_edits_and_unwritten_bytes() {
    let mut guest = vec![0u8; 8197];
    let base = guest.as_mut_ptr() as u64;
    let previous = vec![0u8; guest.len()];
    let mut gpu = previous.clone();
    gpu[2] = 1;
    gpu[4096] = 2;
    gpu[8195] = 3;
    guest[4096] = 77;
    guest[4097] = 78;
    let mut publication = dirty::Publication::default();
    publication.write(base + 1, &gpu[1..8196], &previous[1..8196]);
    publication.flush();
    let mut expected = gpu;
    expected[4096] = 77;
    expected[4097] = 78;
    assert_eq!(guest, expected);
}

#[test]
#[ignore = "requires OLDWOLF_COPY_BACKING=1 and coherent cached system memory"]
fn mapped_batch_publishes_only_declared_gpu_changes_after_fence() -> Result<()> {
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let mut runtime = Runtime::new(&gpu)?;
    let bytes = STAGE_BLOCK + 4096;
    let buffer = Arc::new(Buffer::new(&gpu, bytes, Placement::CopyHost)?);
    assert!(buffer.cached_system_mapping && fast_sync());
    let mut guest = vec![1u8; bytes as usize];
    let base = guest.as_mut_ptr() as u64;
    let entry = Arc::new(Entry {
        base,
        bytes,
        lease: AddressLease::capture(base, bytes),
        checked_mapping: AtomicU64::new(u64::MAX),
        host: true,
        sparse: false,
        raw_root: false,
        raw_seeded: AtomicBool::new(false),
        buffer: Arc::downgrade(&buffer),
        hashes: Mutex::default(),
        history: Mutex::default(),
        physical: OnceLock::new(),
        last_used: AtomicU64::new(0),
        consecutive: AtomicU64::new(0),
        writable: AtomicBool::new(true),
        written_tier: false,
        staged: AtomicBool::new(false),
    });
    let mut batch = Batch::default();
    let mut usage = Usage {
        entry: Some(entry),
        backing: Some(buffer.clone()),
        explicit_write: true,
        ..Usage::default()
    };
    usage.read.push(0..bytes);
    usage.write.push(3..bytes - 1);
    batch.0.insert(1, usage);
    let pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?
    };
    let cmds = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(3),
        )?
    };
    let mut reuse = Vec::new();
    let mut prepared =
        batch.prepare(&gpu, cmds[0], cmds[2], &mut reuse, Some(&mut runtime), true)?;
    if host_enabled() {
        assert_eq!(prepared.mapped_compare, bytes - 4);
        assert_eq!((prepared.compared, prepared.readback), (0, 0));
        assert_eq!(prepared.written.len(), 2);
    } else {
        assert_eq!(prepared.mapped_compare, 0);
        assert_eq!(prepared.compared, bytes);
        let packed = 16 * prepared.delta.iter().filter(|job| job.packed.is_some()).count() as u64;
        assert_eq!(prepared.readback, bytes.div_ceil(GROUP) * 4 + packed);
    }
    guest[5] = 77;
    guest[8192] = 78;
    unsafe {
        d.begin_command_buffer(cmds[1], &vk::CommandBufferBeginInfo::default())?;
        for at in [0, STAGE_BLOCK, bytes - 8] {
            d.cmd_fill_buffer(cmds[1], buffer.handle, at, 8, 0x02020202);
        }
        d.end_command_buffer(cmds[1])?;
        let (all, range) = prepared.commands(cmds[0], cmds[1], cmds[2]);
        let submit = all[range]
            .iter()
            .map(|&cmd| vk::CommandBufferSubmitInfo::default().command_buffer(cmd))
            .collect::<Vec<_>>();
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        d.queue_submit2(
            gpu.queue,
            &[vk::SubmitInfo2::default().command_buffer_infos(&submit)],
            fence,
        )?;
        d.wait_for_fences(&[fence], true, u64::MAX)?;
        d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
        let queries = if timed_gather() {
            runtime.gather_budget.regions = 2;
            Some(d.create_query_pool(
                &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                None,
            )?)
        } else {
            None
        };
        while prepared.gather(&gpu, cmds[0], &mut runtime, queries.map(|pool| (pool, 0)))? {
            d.reset_fences(&[fence])?;
            let gather = [vk::CommandBufferSubmitInfo::default().command_buffer(cmds[0])];
            d.queue_submit2(
                gpu.queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&gather)],
                fence,
            )?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            if let Some(pool) = queries {
                runtime.finish_gather_timing((pool, 0))?;
            }
            prepared.publish_gather();
            d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
        }
        // Packed tiles carry before and after: no gather submission at all.
        let folded = !host_enabled() && prepared.delta.iter().all(|job| job.packed.is_some());
        assert_eq!(prepared.gathered, if host_enabled() { 0 } else if folded { 6 * TILE } else { 3 * TILE });
        if let Some(pool) = queries {
            assert_eq!(runtime.gather_budget.samples, if host_enabled() || folded { 0 } else { 2 });
            d.destroy_query_pool(pool, None);
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
    }
    prepared.complete(&mut reuse);
    let mut expected = vec![1; bytes as usize];
    expected[3..8].fill(2);
    expected[5] = 77;
    expected[8192] = 78;
    expected[STAGE_BLOCK as usize..STAGE_BLOCK as usize + 8].fill(2);
    expected[bytes as usize - 8..bytes as usize - 1].fill(2);
    assert!(guest == expected);
    Ok(())
}

/// OLDWOLF_FOLD_DELTA_GATHER: the packing compare writes the same bitmap as
/// the plain compare, and per job exactly the changed tiles with their bytes
/// before and after; a job with too little room reports the true count.
#[test]
#[ignore = "GPU"]
fn packed_tiles_match_the_compare() -> Result<()> {
    let gpu = Gpu::open()?;
    let Some(push) = &gpu.push_descriptors else {
        println!("no push descriptors: fold stays off");
        return Ok(());
    };
    let d = &gpu.device;
    let compact = Compact::new(d)?;
    let len = 2 * STAGE_BLOCK + 20;
    let src = Buffer::new(&gpu, len, Placement::CopyLocal)?;
    let before = Buffer::new(&gpu, len, Placement::Scratch)?;
    let bitmap = Buffer::new(&gpu, len.div_ceil(GROUP) * 4 + 64, Placement::Mapped)?;
    let chunks: Vec<(u64, u64)> = (0..len).step_by(STAGE_BLOCK as usize)
        .map(|at| (at, (len - at).min(STAGE_BLOCK))).collect();
    // Room: first job too small on purpose, the others large enough.
    let rooms: Vec<u64> = chunks.iter().enumerate().map(|(i, _)| if i == 0 { 3 } else { 4096 }).collect();
    let packs = rooms.iter().map(|room| Buffer::new(&gpu, 16 + room * 68, Placement::Mapped))
        .collect::<Result<Vec<_>>>()?;
    let mut model = vec![0u8; len as usize];
    let mut writes = vec![0, 28, 32, 1020, 1024, 2076, 70000, STAGE_BLOCK - 4, STAGE_BLOCK + 64, 2 * STAGE_BLOCK + 16];
    writes.extend((0..40).map(|i| STAGE_BLOCK + 8192 + i * 32));
    for &at in &writes {
        model[at as usize..at as usize + 4].copy_from_slice(&(0xa000_0000u32 + at as u32).to_ne_bytes());
    }
    model[3072..4096].fill(0xff);
    let pool = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)? };
    let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0] };
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
    for pack in &packs {
        unsafe { pack.mapping().unwrap().as_ptr().cast::<u32>().write_volatile(0) };
    }
    unsafe {
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
        d.cmd_fill_buffer(cmd, src.handle, 0, len, 0);
        barrier(d, cmd, S::ALL_TRANSFER, A::TRANSFER_WRITE, S::COPY, A::TRANSFER_READ);
        copy(d, cmd, src.handle, 0, before.handle, 0, len);
        barrier(d, cmd, S::COPY, A::TRANSFER_READ, S::ALL_TRANSFER, A::TRANSFER_WRITE);
        for &at in &writes {
            d.cmd_fill_buffer(cmd, src.handle, at, 4, 0xa000_0000 + at as u32);
        }
        d.cmd_fill_buffer(cmd, src.handle, 3072, 1024, u32::MAX);
        barrier(d, cmd, S::ALL_TRANSFER, A::TRANSFER_WRITE, S::COMPUTE_SHADER, A::SHADER_STORAGE_READ);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, compact.pipeline);
        for (((at, size), room), pack) in chunks.iter().zip(&rooms).zip(&packs) {
            let info = [vk::DescriptorBufferInfo { buffer: pack.handle, offset: 0, range: 16 + room * 68 }];
            let set = [vk::WriteDescriptorSet::default().dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)];
            push.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, compact.layout, 0, &set);
            let mut constants = [0; 32];
            constants[0..8].copy_from_slice(&(before.address + at).to_ne_bytes());
            constants[8..16].copy_from_slice(&(src.address + at).to_ne_bytes());
            constants[16..24].copy_from_slice(&(bitmap.address + at / GROUP * 4).to_ne_bytes());
            constants[24..28].copy_from_slice(&((size / 4) as u32).to_ne_bytes());
            constants[28..32].copy_from_slice(&(*room as u32).to_ne_bytes());
            d.cmd_push_constants(cmd, compact.layout, vk::ShaderStageFlags::COMPUTE, 0, &constants);
            d.cmd_dispatch(cmd, size.div_ceil(GROUP) as u32, 1, 1);
        }
        barrier(d, cmd, S::ALL_COMMANDS, A::MEMORY_WRITE, S::HOST, A::HOST_READ);
        d.end_command_buffer(cmd)?;
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
        d.wait_for_fences(&[fence], true, u64::MAX)?;
    }
    let mut expected_bitmap = vec![0u32; len.div_ceil(GROUP) as usize];
    for (at, size) in &chunks {
        for tile in 0..size.div_ceil(TILE) {
            let start = (at + tile * TILE) as usize;
            let end = (at + ((tile + 1) * TILE).min(*size)) as usize;
            if model[start..end].iter().any(|&b| b != 0) {
                let offset = at + tile * TILE;
                expected_bitmap[(offset / GROUP) as usize] |= 1 << ((offset % GROUP) / TILE);
            }
        }
    }
    let actual_bitmap = unsafe { std::slice::from_raw_parts(bitmap.mapping().unwrap().as_ptr().cast::<u32>(), expected_bitmap.len()) };
    assert_eq!(actual_bitmap, expected_bitmap);
    for (((at, size), room), pack) in chunks.iter().zip(&rooms).zip(&packs) {
        let expected: Vec<u64> = (0..size.div_ceil(TILE)).map(|tile| tile * TILE)
            .filter(|offset| model[(at + offset) as usize..(at + (offset + TILE).min(*size)) as usize].iter().any(|&b| b != 0))
            .collect();
        let base = pack.mapping().unwrap().as_ptr().cast::<u8>();
        let count = unsafe { base.cast::<u32>().read_volatile() } as u64;
        assert_eq!(count, expected.len() as u64, "job at {at}: tile count");
        let stored = count.min(*room) as usize;
        let offsets = unsafe { std::slice::from_raw_parts(base.add(16).cast::<u32>(), stored) };
        let mut seen = Vec::new();
        for (slot, &offset) in offsets.iter().enumerate() {
            let offset = u64::from(offset);
            assert!(expected.contains(&offset), "job at {at}: tile {offset} did not change");
            let keep = (TILE.min(size - offset)) as usize;
            let before_tile = unsafe { std::slice::from_raw_parts(base.add((16 + room * 4) as usize + slot * 32), keep) };
            let after_tile = unsafe { std::slice::from_raw_parts(base.add((16 + room * 36) as usize + slot * 32), keep) };
            assert!(before_tile.iter().all(|&b| b == 0), "job at {at}: tile {offset} before");
            assert_eq!(after_tile, &model[(at + offset) as usize..(at + offset) as usize + keep], "job at {at}: tile {offset} after");
            seen.push(offset);
        }
        if count <= *room {
            seen.sort_unstable();
            assert_eq!(seen, expected, "job at {at}: tiles");
        }
        println!("job at={at} bytes={size} changed_tiles={count} room={room}");
    }
    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(compact.pipeline, None);
        d.destroy_pipeline_layout(compact.layout, None);
        d.destroy_descriptor_set_layout(compact.set_layout, None);
    }
    Ok(())
}
